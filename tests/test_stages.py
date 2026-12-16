"""Protocol and recovery integration tests, entirely offline with tiny models."""
import copy
import csv
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import yaml

from test_prevalence_smoke import tiny_checkpoint
from prevalence_guided_rag.artifacts import HiddenStateStore, validate_artifact
from prevalence_guided_rag.config import load_config
from prevalence_guided_rag.models import load_model, verify_placement, checkpoint_files
from prevalence_guided_rag.prompts import build_prompt
from prevalence_guided_rag.hidden_states import extract_last_prompt_states, tokenize_prompts
from prevalence_guided_rag.sharding import merge_shards
from prevalence_guided_rag.stages.stage0_prepare import prepare
from prevalence_guided_rag.stages.stage1_plan import freeze_plan
from prevalence_guided_rag.stages.stage2_extract import run_extraction, IncompleteExtraction
from prevalence_guided_rag.stages.stage3_accept import check_hidden_states
from prevalence_guided_rag.stages.stage4_probe import run_probes

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def tiny_config(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tiny_checkpoint(checkpoint)
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations"])
        for i in range(30):
            writer.writerow([f"p{i:02}", f"paper{i}", 2000 + i, i * i])
    return {"dataset": {"path": str(source), "expected_count": 30, "limit": None},
            "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
            "model": {"name_or_path": str(checkpoint), "dtype": "float32", "device_map": "cpu",
                      "adapter": "hf_causal", "attention_backend": "eager"},
            "extraction": {"layers": "all", "batch_size": 4, "max_prompt_tokens": 256,
                           "storage_dtype": "float32", "output": str(tmp_path / "states.h5"),
                           "plan": str(tmp_path / "plan.json")},
            "probe": {"alphas": [.1, 1, 10], "output": str(tmp_path / "probes")}}


def test_prepare_reports_weights_and_no_forward(tiny_config, tmp_path):
    result = prepare(tiny_config, tmp_path / "prepare.json")
    assert result["status"] == "ready_offline"
    assert result["config_status"] == result["tokenizer_status"] == "passed"
    assert result["gpu_forward_status"] == "not_run"
    assert len(result["prompts"]["rows"]) == 30
    file = next(Path(tiny_config["model"]["name_or_path"]).glob("*.safetensors"))
    file.write_bytes(file.read_bytes()[:-1])
    assert checkpoint_files(tiny_config["model"])["invalid"]


def test_benchmark_loads_once_and_resumes_shared_extraction(tiny_config, tmp_path, monkeypatch):
    from prevalence_guided_rag.stages import stage2_benchmark
    original = stage2_benchmark.load_model
    loads = []

    def load_once(spec):
        loads.append(spec)
        model, tokenizer, provenance = original(spec)
        model.generate = lambda *a, **kw: pytest.fail("Benchmark must never generate")
        return model, tokenizer, provenance

    monkeypatch.setattr(stage2_benchmark, "load_model", load_once)
    directory = tmp_path / "benchmark"
    result = stage2_benchmark.benchmark(tiny_config, directory, small_count=4, count=12)
    assert result["status"] == "completed" and result["model_loads"] == len(loads) == 1
    assert result["phases"]["interruption"]["counts"] == {"pending": 8, "success": 4, "failed": 0}
    assert result["phases"]["benchmark"]["n_samples"] == 12
    with h5py.File(directory / "benchmark.h5") as h5:
        assert len(json.loads(h5.attrs["manifest_json"])["plan"]["sample_ids"]) == 30
    with pytest.raises(FileExistsError):
        stage2_benchmark.benchmark(tiny_config, directory, small_count=4, count=12)
    assert len(loads) == 1


def budgeted_fixture(tiny_config, tmp_path, monkeypatch, rate, rows=None):
    from prevalence_guided_rag.stages import stage2_budgeted
    if rows is not None:
        tiny_config = copy.deepcopy(tiny_config)
        source = tmp_path / "budget-papers.csv"
        with source.open("w", encoding="utf-8", newline="") as sink:
            writer = csv.writer(sink)
            writer.writerow(["paper_id", "title", "year", "citations"])
            writer.writerows((str(i), "paper" + str(i), 2000, i * i) for i in range(rows))
        tiny_config["dataset"].update(path=str(source), expected_count=rows)
    paths = []
    for name in ("qwen8", "qwen32", "mistral24"):
        config = copy.deepcopy(tiny_config)
        config["extraction"].update(output=str(tmp_path / name / "states.h5"), plan=str(tmp_path / name / "plan.json"))
        path = tmp_path / (name + ".yaml")
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        paths.append(str(path))

    def measured(config, directory, **kwargs):
        artifact = directory / "benchmark.h5"
        runs = directory / "benchmark.runs"
        runs.mkdir(parents=True)
        current_rate = rate(config) if callable(rate) else rate
        (runs / "measured.json").write_text(json.dumps({"status": "completed", "new_success": 199,
            "extraction_seconds": 199 / current_rate, "wall_seconds": 199 / current_rate + 1, "run_id": "measurement"}))
        return {"status": "completed", "load_seconds": 1, "wall_seconds": 250 / current_rate + 2,
                "phases": {"benchmark": {"artifact": str(artifact)}}}

    monkeypatch.setattr(stage2_budgeted, "benchmark", measured)
    return stage2_budgeted, paths


def test_budget_gate_prevents_unaffordable_full_writes(tiny_config, tmp_path, monkeypatch):
    module, paths = budgeted_fixture(tiny_config, tmp_path, monkeypatch, rate=0.000001)
    monkeypatch.setattr(module, "run_extraction", lambda *a, **kw: pytest.fail("Unfunded full extraction started"))
    result = module.run_budgeted(paths, 3600, tmp_path / "budgeted", allow_tuning=False)
    assert result["status"] == "budget_insufficient" and result["full"] == {}
    assert len(result["selected"]) == 2


def test_priority_qwen32_does_not_wait_for_other_models(tiny_config, tmp_path, monkeypatch):
    module, paths = budgeted_fixture(tiny_config, tmp_path, monkeypatch, rate=1000)
    extracted = []
    def full(config, **kwargs):
        path = Path(config["extraction"]["output"])
        extracted.append(path.parent.name)
        return path
    def accepted(artifact, config, **kwargs):
        assert kwargs["require_full"] and kwargs["expected_count"] == 30
        assert config["dataset"]["limit"] is None
        return {"status": "passed", "n_samples": 30}
    monkeypatch.setattr(module, "run_extraction", full)
    monkeypatch.setattr(module, "check_hidden_states", accepted)
    result = module.run_budgeted([paths[1]], 3600, tmp_path / "priority", model_names=("qwen32",))
    assert result["status"] == "completed" and result["requested_models"] == ["qwen32"]
    assert set(result["checks"]) == set(result["selected"]) == set(result["full"]) == {"qwen32"}
    assert extracted == ["qwen32"]


def test_priority_qwen32_requires_matching_config_count(tmp_path):
    from prevalence_guided_rag.stages.stage2_budgeted import run_budgeted
    with pytest.raises(ValueError, match="Config paths must match"):
        run_budgeted([], 3600, tmp_path / "invalid-priority", model_names=("qwen32",))


def test_cli_priority_and_explicit_budget_are_forwarded(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import budgeted_experiment as cli
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setattr(sys, "argv", ["budgeted_experiment.py", "--models", "qwen32", "--max-seconds", "14400"])
    called = []
    def run(paths, maximum, **kwargs):
        called.append((paths, maximum, kwargs["model_names"]))
        return {"status": "completed"}
    monkeypatch.setattr(cli, "run_budgeted", run)
    assert cli.main() == 0
    assert called == [(["configs/qwen32.yaml"], 14400, ("qwen32",))]


def test_budgeted_strict_rejection_cannot_report_completion(tiny_config, tmp_path, monkeypatch):
    module, paths = budgeted_fixture(tiny_config, tmp_path, monkeypatch, rate=1000)
    monkeypatch.setattr(module, "run_extraction", lambda config, **kw: Path(config["extraction"]["output"]))
    accepted = []

    def strict(artifact, config, **kwargs):
        assert kwargs["require_full"] and config["dataset"]["limit"] is None
        accepted.append(artifact)
        if len(accepted) == 2:
            raise ValueError("Incomplete second model")
        return {"status": "passed"}

    monkeypatch.setattr(module, "check_hidden_states", strict)
    directory = tmp_path / "budgeted"
    with pytest.raises(ValueError, match="Incomplete second"):
        module.run_budgeted(paths, 3600, directory, allow_tuning=False)
    report = json.loads((directory / "summary.json").read_text())
    assert report["status"] == "failed" and set(report["full"]) == {"qwen32"}


def test_measured_batch_choice_keeps_original_configs(tiny_config, tmp_path, monkeypatch):
    tiny_config["extraction"]["batch_size"] = 1
    module, paths = budgeted_fixture(tiny_config, tmp_path, monkeypatch,
        rate=lambda config: 10 if config["extraction"]["batch_size"] == 4 else 1, rows=3000)
    monkeypatch.setattr(module, "run_extraction", lambda config, **kw: Path(config["extraction"]["output"]))
    monkeypatch.setattr(module, "check_hidden_states", lambda *a, **kw: {"status": "passed"})
    directory = tmp_path / "budgeted"
    result = module.run_budgeted(paths, 3600, directory)
    assert result["status"] == "completed" and len(result["checks"]) == 5
    for name in ("qwen32", "mistral24"):
        original = load_config(directory / "configs" / (name + "-batch1.yaml"))
        selected = load_config(result["selected"][name]["config"])
        assert original["extraction"]["batch_size"] == 1
        assert selected["extraction"]["batch_size"] == 4
        assert original["extraction"]["output"] != selected["extraction"]["output"]
        assert original["dataset"] == selected["dataset"] and original["split"] == selected["split"]


def test_resume_safe_stop_audit_and_strict_gate(tiny_config):
    result = run_extraction(tiny_config, max_batches=1)
    assert result["status"] == "safe_stopped" and result["new_success"] == 4
    artifact = Path(tiny_config["extraction"]["output"])
    before = validate_artifact(artifact, require_complete=False)
    assert before["counts"] == {"pending": 26, "success": 4, "failed": 0}
    with h5py.File(artifact) as h5:
        original = h5["hidden_states"][:4]
    assert check_hidden_states(artifact, tiny_config, audit=True)["status"] == "audited"
    with pytest.raises(ValueError, match="Incomplete"):
        run_probes(tiny_config)
    run_extraction(tiny_config)
    with h5py.File(artifact) as h5:
        np.testing.assert_array_equal(original, h5["hidden_states"][:4])
    assert check_hidden_states(artifact, tiny_config, require_full=True)["status"] == "passed"
    assert run_probes(tiny_config)["status"] == "completed"


def test_limit_and_shards_inherit_global_splits(tiny_config, tmp_path):
    full_plan = freeze_plan(tiny_config)
    subset = copy.deepcopy(tiny_config)
    subset["dataset"]["limit"] = 3
    subset["extraction"]["output"] = str(tmp_path / "subset.h5")
    run_extraction(subset)
    m = validate_artifact(tmp_path / "subset.h5")["manifest"]
    assert m["plan"]["splits"] == full_plan["splits"]
    with pytest.raises(ValueError, match="Full runs"):
        check_hidden_states(tmp_path / "subset.h5", subset, require_full=True)
    # Independent shards may contain fewer than two rows of a split.
    config = copy.deepcopy(tiny_config)
    config["sharding"] = {"count": 3}
    config["extraction"]["plan"] = str(tmp_path / "sharded-plan.json")
    paths = []
    for i in range(3):
        path = tmp_path / f"shard-{i}.h5"
        config["extraction"]["output"] = str(path)
        run_extraction(config, shard_index=i)
        paths.append(path)
    with pytest.raises(ValueError, match="missing shard"):
        merge_shards(paths[:-1], tmp_path / "bad.h5", config)
    merged = tmp_path / "merged.h5"
    assert merge_shards(list(reversed(paths)), merged, config)["n_samples"] == 30
    assert validate_artifact(merged)["manifest"]["splits"] == full_plan["splits"]
    with h5py.File(merged) as h5:
        for path in paths:
            with h5py.File(path) as shard:
                indices = json.loads(shard.attrs["manifest_json"])["global_indices"]
                np.testing.assert_array_equal(h5["hidden_states"][indices], shard["hidden_states"][:])


def test_changed_protocol_refuses_resume(tiny_config):
    run_extraction(tiny_config, max_batches=1)
    changed = copy.deepcopy(tiny_config)
    changed["model"]["attention_backend"] = "sdpa"
    with pytest.raises(ValueError, match="Frozen plan mismatch"):
        run_extraction(changed)


def test_nonfinite_sample_isolated_and_recoverable(tiny_config, tmp_path):
    model, tokenizer, provenance = load_model(tiny_config["model"])
    original = model.forward
    calls = 0

    def one_bad(**kwargs):
        nonlocal calls
        output = original(**kwargs)
        if calls == 0:
            output.hidden_states[1][0, :, :] = torch.nan
        calls += 1
        return output

    model.forward = one_bad
    with pytest.raises(IncompleteExtraction):
        run_extraction(tiny_config, model, tokenizer, provenance)
    report = validate_artifact(tiny_config["extraction"]["output"], require_complete=False)
    assert report["counts"]["failed"] == 1 and report["counts"]["success"] == 29
    with h5py.File(tiny_config["extraction"]["output"]) as h5:
        error = json.loads(h5["errors"].asstr()[0])
        assert error["sample_id"] == "p00" and error["layers"] == [0]
    model.forward = original
    run_extraction(tiny_config, model, tokenizer, provenance)
    assert validate_artifact(tiny_config["extraction"]["output"])["counts"]["success"] == 30


def test_system_failure_keeps_pending_and_classifies(tiny_config, tmp_path):
    model, tokenizer, provenance = load_model(tiny_config["model"])
    def fail(**kwargs):
        raise RuntimeError("CUDA out of memory")
    model.forward = fail
    with pytest.raises(RuntimeError, match="out of memory"):
        run_extraction(tiny_config, model, tokenizer, provenance)
    report = validate_artifact(tiny_config["extraction"]["output"], require_complete=False)
    assert report["counts"]["pending"] == 30
    run = json.loads(next((tmp_path / "states.runs").glob("*.json")).read_text())
    assert run["system_error"]["category"] == "resource_oom"


def test_native_mistral_ids_never_roundtrip():
    from prevalence_guided_rag.data import Sample
    class Tokenizer:
        pgr_adapter = "mistral3_tekken"
        pad_token_id, eos_token_id = 0, 2
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs == {"tokenize": True}
            assert messages[-1]["role"] == "user"
            return [1, 3, 9, 4]
        def __call__(self, *args, **kwargs):
            raise AssertionError("Native chat IDs must never be retokenized")
    tokenizer = Tokenizer()
    ids = build_prompt(tokenizer, Sample("id", "title", 2020, 999))
    batch, mask = tokenize_prompts(tokenizer, [ids, [1, 4]], "cpu", 8)
    assert batch.tolist() == [[1, 3, 9, 4], [1, 4, 0, 0]]
    assert mask.tolist() == [[1, 1, 1, 1], [1, 1, 0, 0]]


def test_tiny_mistral3_text_only_hidden_tuple():
    from transformers import Mistral3Config, Mistral3ForConditionalGeneration
    cfg = Mistral3Config(text_config={"model_type": "mistral", "hidden_size": 16,
        "intermediate_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 8, "vocab_size": 64},
        vision_config={"model_type": "pixtral", "hidden_size": 16, "intermediate_size": 32,
        "num_hidden_layers": 1, "num_attention_heads": 2, "head_dim": 8, "image_size": 16, "patch_size": 4})
    model = Mistral3ForConditionalGeneration(cfg).eval().requires_grad_(False)
    ids = torch.tensor([[1, 5, 6]])
    mask = torch.ones_like(ids)
    states, positions = extract_last_prompt_states(model, ids, mask, [0, 1])
    with torch.inference_mode():
        output = model(input_ids=ids, attention_mask=mask, output_hidden_states=True, use_cache=False)
    assert len(output.hidden_states) == 3 and states.shape == (1, 2, 16)
    np.testing.assert_array_equal(states[0, -1], output.hidden_states[-1][0, -1].numpy())
    assert output.image_hidden_states is None


def test_no_cpu_offload_accepted_as_single_gpu():
    model = torch.nn.Linear(2, 2)
    model.hf_device_map = {"": "cpu"}
    with pytest.raises(RuntimeError, match="Pure single GPU"):
        verify_placement(model, True)


def test_writer_lock_prevents_competing_writer(tiny_config):
    run_extraction(tiny_config, max_batches=1)
    path = Path(tiny_config["extraction"]["output"])
    manifest = validate_artifact(path, require_complete=False)["manifest"]
    from prevalence_guided_rag.data import load_samples
    samples = load_samples(tiny_config["dataset"]["path"])
    with HiddenStateStore(path, samples, manifest["splits"], manifest):
        with pytest.raises(OSError):
            HiddenStateStore(path, samples, manifest["splits"], manifest)


def test_resource_templates_and_fixed_models():
    subprocess.run([sys.executable, str(ROOT / "scripts/resource_preflight.py"), "templates"], check=True)
    configs = [load_config(ROOT / "configs" / file) for file in ("qwen8.yaml", "qwen32.yaml", "mistral24.yaml")]
    assert len({c["extraction"]["output"] for c in configs}) == 3
    assert all(len(c["model"]["revision"]) == 40 and c["model"]["attention_backend"] == "sdpa" for c in configs)
    assert all(c["split"] == configs[0]["split"] for c in configs)


def test_no_silent_truncation_in_full_preflight(tiny_config):
    tiny_config["extraction"]["max_prompt_tokens"] = 3
    with pytest.raises(ValueError, match="No truncation"):
        freeze_plan(tiny_config)


def test_cli_safe_stop_returns_75_not_success(tiny_config, tmp_path):
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(tiny_config))
    result = subprocess.run([sys.executable, str(ROOT / "scripts/extract_hidden_states.py"),
                             "--config", str(config_file), "--max-batches", "1"],
                            capture_output=True, text=True, timeout=90)
    assert result.returncode == 75, result.stdout + result.stderr
    assert "SAFE STOP" in result.stdout and "Saved pre-generation" not in result.stdout


def test_unexpected_gpu_rejected_before_weight_load(monkeypatch):
    import resource_preflight as resource
    monkeypatch.setattr(sys, "argv", ["resource_preflight.py", "gpu"])
    monkeypatch.setenv("SLURM_JOB_ID", "test")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu-short")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name="T4", total_memory=16 * 2**30))
    monkeypatch.setattr(resource.subprocess, "check_output", lambda *a, **k: "T4, 16384, driver")
    with pytest.raises(RuntimeError, match="Expected A100 80 GB"):
        resource.main()


def test_tokenizer_uses_snapshot_path_to_avoid_network(tiny_config, monkeypatch):
    from transformers import AutoTokenizer
    import prevalence_guided_rag.models as models
    original = AutoTokenizer.from_pretrained
    called = []
    def local_only(path, **kwargs):
        assert Path(path).is_dir() and kwargs["local_files_only"] is True
        called.append(path)
        return original(path, **kwargs)
    monkeypatch.setattr(AutoTokenizer, "from_pretrained", local_only)
    models.load_tokenizer(tiny_config["model"])
    assert called


def test_flexible_gpu_rejects_unverified_node(monkeypatch):
    sys.path.insert(0, str(ROOT / "scripts"))
    import resource_preflight as resource
    monkeypatch.setattr(sys, "argv", ["resource_preflight.py", "gpu", "--profile", "either80"])
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", "gpu-short")
    monkeypatch.setattr(resource.socket, "gethostname", lambda: "d1025")
    with pytest.raises(RuntimeError, match="outside the frozen"):
        resource.main()


@pytest.mark.parametrize("name,memory,valid", [("NVIDIA H200", 140, True), ("NVIDIA A100-SXM4-80GB", 80, True),
                                             ("NVIDIA A100", 40, False)])
@pytest.mark.parametrize("partition", ["gpu-short", "gpu"])
def test_flexible_gpu_checks_actual_type_and_memory(monkeypatch, name, memory, valid, partition):
    from types import SimpleNamespace
    import torch
    sys.path.insert(0, str(ROOT / "scripts"))
    import resource_preflight as resource
    monkeypatch.setattr(sys, "argv", ["resource_preflight.py", "gpu", "--profile", "either80"])
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    monkeypatch.setenv("SLURM_JOB_PARTITION", partition)
    monkeypatch.setattr(resource.socket, "gethostname", lambda: "d4052" if "H200" in name else "d1028")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(name=name, total_memory=memory * 2**30))
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: True)
    monkeypatch.setattr(resource.subprocess, "check_output", lambda *a, **kw: "GPU metadata")
    monkeypatch.setattr(resource.subprocess, "run", lambda *a, **kw: None)
    if valid:
        resource.main()
    else:
        with pytest.raises(RuntimeError, match="A100 80 GB or H200"):
            resource.main()


@pytest.mark.parametrize("gpu_state,gpu_limit,passes", [("UP", "08:00:00", True),
                                                       ("DOWN", "08:00:00", False),
                                                       ("UP", "01:00:00", False)])
def test_batch_candidates_check_every_partition(monkeypatch, gpu_state, gpu_limit, passes):
    import resource_preflight as resource
    resources = json.loads((ROOT / "configs/explorer_resources.json").read_text())
    checked = []
    def partition_info(command, **kwargs):
        partition = command[3]
        checked.append(partition)
        state, limit = (gpu_state, gpu_limit) if partition == "gpu" else ("UP", "2-00:00:00" if partition in {"short", "courses"} else "02:00:00")
        return f"PartitionName={partition} State={state} MaxTime={limit}"
    monkeypatch.setattr(resource.subprocess, "check_output", partition_info)
    if passes:
        resource.validate_scheduler(resources)
        assert set(checked) == {"gpu-short", "gpu", "short", "courses"}
    else:
        with pytest.raises(RuntimeError, match="Partition unavailable or time exceeds"):
            resource.validate_scheduler(resources)
        assert "gpu" in checked


def test_tiny_stage4_cv_dispatch_and_no_formal_test(tiny_config, tmp_path, monkeypatch):
    from prevalence_guided_rag import prevalence
    run_extraction(tiny_config)
    tiny_config["probe"].update({"protocol": "train_only_kfold_v1", "cv": {"random_state": 42}})
    result = run_probes(tiny_config)
    assert result["status"] == "selection_frozen" and result["test_evaluated"] is False
    output = Path(tiny_config["probe"]["output"])
    assert not (output / "summary.json").exists()
    selection = (output / "selection.json").read_bytes()
    monkeypatch.setattr(prevalence.Ridge, "fit", lambda *a, **k: pytest.fail("CV resume refitted tiny model"))
    evaluated = run_probes(tiny_config, resume=True, evaluate_test=True)
    assert evaluated["status"] == "completed"
    assert (output / "selection.json").read_bytes() == selection


def test_injected_model_does_not_claim_new_loading_peak(tiny_config):
    model, tokenizer, provenance = load_model(tiny_config["model"])
    run_extraction(tiny_config, model, tokenizer, provenance)
    path = Path(tiny_config["extraction"]["output"])
    report = json.loads(next(path.with_suffix(".runs").glob("*.json")).read_text())
    assert report["model_loaded_here"] is False and report["load_metrics_owner"] == "caller"
    assert report["load_gpu_peaks"] is None and report["gpu_metrics_status"] == "not_applicable"


def test_memory_error_does_not_mask_original_forward_failure(tiny_config, monkeypatch):
    from prevalence_guided_rag.stages import stage2_extract as engine
    from prevalence_guided_rag import gpu_memory
    original_snapshot = gpu_memory.snapshot
    failed = []
    def forward(*_args, **_kwargs):
        failed.append(True)
        raise RuntimeError("original forward failure")
    def snapshot(devices, phase):
        if failed:
            raise gpu_memory.CudaTelemetryError("memory_stats", phase, 0, "secondary metrics failure")
        return original_snapshot(devices, phase)
    monkeypatch.setattr(engine, "extract_last_prompt_states", forward)
    monkeypatch.setattr(gpu_memory, "snapshot", snapshot)
    with pytest.raises(RuntimeError, match="original forward failure"):
        engine.run_extraction(tiny_config)
    path = Path(tiny_config["extraction"]["output"])
    report = json.loads(next(path.with_suffix(".runs").glob("*.json")).read_text())
    assert report["status"] == "failed" and report["gpu_peaks"] is None
    assert report["system_error"]["reason"] == "original forward failure"
    assert report["telemetry_error"]["category"] == "gpu_telemetry"


def test_memory_failure_alone_saves_failed_report_and_raises(tiny_config, monkeypatch):
    from prevalence_guided_rag.stages import stage2_extract as engine
    from prevalence_guided_rag import gpu_memory
    original_forward = engine.extract_last_prompt_states
    original_snapshot = gpu_memory.snapshot
    processed = []
    def forward(*args, **kwargs):
        result = original_forward(*args, **kwargs)
        processed.append(True)
        return result
    def snapshot(devices, phase):
        if processed:
            raise gpu_memory.CudaTelemetryError("memory_stats", phase, 0, "metrics unavailable")
        return original_snapshot(devices, phase)
    monkeypatch.setattr(engine, "extract_last_prompt_states", forward)
    monkeypatch.setattr(gpu_memory, "snapshot", snapshot)
    with pytest.raises(gpu_memory.CudaTelemetryError, match="metrics unavailable"):
        engine.run_extraction(tiny_config)
    path = Path(tiny_config["extraction"]["output"])
    report = json.loads(next(path.with_suffix(".runs").glob("*.json")).read_text())
    assert report["status"] == "failed" and report["gpu_metrics_status"] == "failed"
    assert report["counts"] == {"success": 30}


def test_benchmark_initialization_failure_never_loads_weights(tiny_config, tmp_path, monkeypatch):
    from prevalence_guided_rag.stages import stage2_benchmark
    from prevalence_guided_rag import gpu_memory
    def fail(_spec):
        raise gpu_memory.CudaTelemetryError("init", "initialization", None, "init failed")
    monkeypatch.setattr(gpu_memory, "prepare", fail)
    monkeypatch.setattr(stage2_benchmark, "load_model", lambda *_a: pytest.fail("Weights must not load"))
    destination = tmp_path / "failed-benchmark"
    with pytest.raises(gpu_memory.CudaTelemetryError):
        stage2_benchmark.benchmark(tiny_config, destination, small_count=4, count=12)
    report = json.loads((destination / "summary.json").read_text())
    assert report["model_loads"] == 0 and report["phase"] == "cuda_initialization"
    assert report["error"]["category"] == "cuda_initialization"
