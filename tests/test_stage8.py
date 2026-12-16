"""Stage 8 generation/scoring and the telemetry sidecar, offline with a tiny model."""
import copy
import csv
import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("nameparser")
from test_prevalence_smoke import tiny_checkpoint
from prevalence_guided_rag import telemetry
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.scoring import SCORED_COLUMNS
from prevalence_guided_rag.stages import stage8_generate
from prevalence_guided_rag.stages.stage2_extract import StopRequest, run_extraction
from prevalence_guided_rag.stages.stage8_generate import run_generation, read_done
from prevalence_guided_rag.stages.stage8_score import score_answers, label_rule


@pytest.fixture
def generated(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tiny_checkpoint(checkpoint)
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations", "authors", "field", "citation_bin"])
        for i in range(20):
            writer.writerow([f"p{i:02}", f"paper{i}", 2000 + i, i * i, json.dumps([f"Ann Lee{i}", "Bo Chen"]),
                             "cs", "0-2" if i < 10 else "3-4"])
    config = {"dataset": {"path": str(source), "expected_count": 20, "limit": None},
              "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
              "model": {"name_or_path": str(checkpoint), "dtype": "float32", "device_map": "cpu",
                        "adapter": "hf_causal", "attention_backend": "eager"},
              "extraction": {"layers": "all", "batch_size": 1, "max_prompt_tokens": 256, "storage_dtype": "float32",
                             "output": str(tmp_path / "states.h5"), "plan": str(tmp_path / "plan.json")},
              "probe": {"alphas": [1.0], "output": str(tmp_path / "probes")},
              "generation": {"protocol": "greedy_author_answers_v1", "max_new_tokens": 5, "batch_size": 1,
                             "check_layers": [0, 2], "max_relative_l2": 0.02, "min_cosine": 0.999,
                             "output": str(tmp_path / "run/generation")}}
    model, tokenizer, provenance = load_model(config["model"])
    run_extraction(config, model, tokenizer, provenance)
    return config, (model, tokenizer, provenance), tmp_path


def test_generation_checks_states_and_resumes(generated):
    config, loaded, tmp_path = generated

    class StopAfterFive(StopRequest):
        calls = 0
        @property
        def requested(self):
            self.calls += 1
            return self.calls > 5
        @requested.setter
        def requested(self, value):
            pass

    stopped = run_generation(config, StopAfterFive(), *loaded)
    assert stopped["status"] == "safe_stopped" and stopped["done"] == 5
    report = run_generation(config, StopRequest(), *loaded)
    assert report["status"] == "completed" and report["done"] == 20 and report["skipped_existing"] == 5
    rows = read_done(tmp_path / "run/generation/answers.jsonl")
    assert len(rows) == 20 and {r["split"] for r in rows.values()} == {"train", "validation", "test"}
    assert all(r["max_relative_l2"] < 1e-5 and r["finish_reason"] in {"eos", "length"} for r in rows.values())
    assert all(1 <= r["n_new_tokens"] <= 5 for r in rows.values())
    again = run_generation(config, StopRequest(), *loaded)
    assert again["new"] == 0 and again["status"] == "completed"


def test_generation_stops_on_state_mismatch(generated, monkeypatch):
    config, loaded, _ = generated
    monkeypatch.setattr(stage8_generate, "state_difference",
                        lambda a, b: {"max_abs": 1.0, "relative_l2": 0.5, "cosine": 0.5})
    with pytest.raises(RuntimeError, match="Prompt state differs"):
        run_generation(config, StopRequest(), *loaded)
    progress = json.loads(Path(config["generation"]["output"], "progress.json").read_text())
    assert progress["status"] == "failed" and progress["phase"] == "state_check"


def test_generation_rejects_bad_settings_and_truncated_rows(generated):
    config, loaded, tmp_path = generated
    bad = copy.deepcopy(config)
    bad["generation"]["batch_size"] = 4
    with pytest.raises(ValueError, match="batch_size"):
        run_generation(bad, StopRequest(), *loaded)
    out = Path(config["generation"]["output"])
    out.mkdir(parents=True)
    (out / "answers.jsonl").write_text('{"sample_id": "p00"')
    with pytest.raises(ValueError, match="Truncated"):
        run_generation(config, StopRequest(), *loaded)


def test_score_answers_writes_labels(generated):
    config, loaded, tmp_path = generated
    run_generation(config, StopRequest(), *loaded)
    config["scoring"] = {"answers": str(tmp_path / "run/generation/answers.jsonl"), "output": str(tmp_path / "scored")}
    summary = score_answers(config)
    assert summary["n_papers"] == 20 and summary["upstream_check"]["status"] in {"no_overlap", "missing"}
    assert sum(b["n"] for b in summary["by_citation_bin"].values()) == 20
    with gzip.open(tmp_path / "scored/scored.tsv.gz", "rt", encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert list(rows[0]) == SCORED_COLUMNS and len(rows) == 20
    assert all(int(r["n_gt"]) == 2 and int(r["n_match"]) + int(r["n_unretr"]) == 2 for r in rows)
    assert summary["label_rule"]["main_label"] == "R_any"
    with gzip.open(tmp_path / "scored/matches.jsonl.gz", "rt", encoding="utf-8") as source:
        assert len(source.read().splitlines()) == 20


def test_label_rule_threshold():
    def split(strict):
        return {"train": {"R_any_positives": 900, "R_strict_positives": strict}}
    assert label_rule(split(99))["main_label"] == "R_any"
    assert label_rule(split(100))["main_label"] == "R_strict"


def test_telemetry_sidecar_writes_rows(tmp_path):
    run = tmp_path / "run"
    (run / "generation").mkdir(parents=True)
    (run / "generation/progress.json").write_text(json.dumps({"status": "running", "done": 3, "total": 9, "extra": 1}))
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(2.5)"])
    telemetry.main(["--run", str(run), "--pid", str(child.pid), "--interval", "1"])
    rows = [json.loads(l) for l in (run / "telemetry.jsonl").read_text().splitlines()]
    assert rows and rows[-1]["progress"]["generation/progress.json"] == {"status": "running", "done": 3, "total": 9}
    assert "rss_gib" in rows[-1] and "gpus" in rows[-1]
