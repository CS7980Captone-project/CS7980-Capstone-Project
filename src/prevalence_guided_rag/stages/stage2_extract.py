"""One forward-only implementation for smoke, benchmark, full runs and shards."""
import contextlib
import json
import signal
import time
import uuid
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..artifacts import HiddenStateStore, build_manifest, output_path, write_json
from ..config import resolve_path
from ..data import data_fingerprint
from ..hidden_states import extract_last_prompt_states, tokenize_prompts
from ..models import load_model
from .. import gpu_memory
from ..prompts import prompt_token_ids, token_fingerprint
from .stage1_plan import freeze_plan, select_samples

SAFE_STOP_EXIT = 75


class IncompleteExtraction(RuntimeError):
    pass


class StopRequest:
    def __init__(self):
        self.requested = False

    def request(self, *args):
        self.requested = True

    @contextlib.contextmanager
    def signals(self):
        previous = {}
        try:
            for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
                sig = getattr(signal, name, None)
                if sig is not None:
                    previous[sig] = signal.signal(sig, self.request)
            yield
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)


def error_category(exc):
    text = str(exc).lower()
    if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in text:
        return "resource_oom"
    if isinstance(exc, gpu_memory.CudaTelemetryError):
        return exc.category
    if "cuda" in text or "device-side" in text:
        return "cuda_system"
    if isinstance(exc, OSError):
        return "io_system"
    return "model_or_protocol_system"


def _run_extraction(config, model=None, tokenizer=None, provenance=None, *, shard_index=None,
                   stop=None, max_batches=None):
    started = time.monotonic()
    stop = stop if stop is not None else StopRequest()
    extraction = config["extraction"]
    path = output_path(resolve_path(extraction["output"]))
    batch_size = extraction["batch_size"]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    if type(extraction["max_prompt_tokens"]) is not int or extraction["max_prompt_tokens"] < 1:
        raise ValueError("max_prompt_tokens must be a positive integer")
    if extraction["storage_dtype"] not in {"float16", "float32"}:
        raise ValueError("Unsupported storage dtype")
    plan_output = extraction.get("plan", str(path.with_suffix(".plan.json")))
    # With real loaders this preflights all token lengths before loading weights.
    plan = freeze_plan(config, tokenizer, provenance, output=plan_output)
    samples, splits = select_samples(config, plan, shard_index)
    devices, telemetry = gpu_memory.prepare(config["model"])
    loaded = time.monotonic()
    loaded_here = model is None
    load_baseline = None
    load_peaks = None
    if model is None:
        load_baseline = gpu_memory.begin(devices, "model_load")
        model, tokenizer, provenance = load_model(config["model"])
        load_peaks = gpu_memory.snapshot(devices, "model_load")
    if tokenizer is None or provenance is None:
        raise ValueError("Extraction requires model, tokenizer and provenance")
    model.eval()
    model.requires_grad_(False)
    if (provenance["n_blocks"], provenance["hidden_dim"]) != (plan["n_blocks"], plan["hidden_dim"]):
        raise ValueError("Loaded model architecture differs from frozen plan")
    load_seconds = time.monotonic() - loaded
    scientific_provenance = {k: v for k, v in provenance.items() if k not in {"hardware", "placement"}}
    manifest = build_manifest(samples, splits, plan["layers"], plan["hidden_dim"], scientific_provenance,
                              plan["extraction"], plan["prompts"]["prompt_sha256"], config["split"])
    global_by_id = {pid: i for i, pid in enumerate(plan["sample_ids"])}
    manifest.update(schema_version=2, plan=plan, plan_sha256=plan["plan_sha256"],
                    global_indices=[global_by_id[s.sample_id] for s in samples], shard_index=shard_index)
    device = model.get_input_embeddings().weight.device
    extraction_baseline = gpu_memory.begin(devices, "extraction")
    run_id = uuid.uuid4().hex
    report_path = path.parent / (path.stem + ".runs") / (run_id + ".json")
    report = {"run_id": run_id, "artifact": str(path), "plan_sha256": plan["plan_sha256"],
              "model": provenance, "load_seconds": load_seconds, "load_gpu_peaks": load_peaks, "errors": [],
              "status": "running", "new_success": 0, "batches": 0}
    report.update(telemetry_schema_version=1, cuda_telemetry=telemetry, model_loaded_here=loaded_here,
                  load_metrics_owner="extraction" if loaded_here else "caller",
                  load_gpu_baseline=load_baseline, extraction_gpu_baseline=extraction_baseline)
    import os
    import subprocess
    import sys
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[3], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    report.update(commit=commit, python=sys.executable, slurm={k: os.environ.get(k) for k in (
        "SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "CUDA_VISIBLE_DEVICES")})
    extraction_start = time.monotonic()
    with HiddenStateStore(path, samples, splits, manifest) as store:
        pending = store.pending_indices
        report["initial_pending"] = len(pending)

        def process(indices):
            prompts = [prompt_token_ids(tokenizer, samples[index]) for index in indices]
            for index, ids in zip(indices, prompts, strict=True):
                frozen = plan["prompts"]["rows"][global_by_id[samples[index].sample_id]]
                if token_fingerprint(ids) != frozen["sha256"] or len(ids) != frozen["length"]:
                    raise RuntimeError(f"Prompt token identity changed: {samples[index].sample_id}")
            ids, mask = tokenize_prompts(tokenizer, prompts, device, extraction["max_prompt_tokens"])
            states, positions = extract_last_prompt_states(model, ids, mask, plan["layers"])
            if states.shape != (len(indices), len(plan["layers"]), plan["hidden_dim"]):
                raise RuntimeError("Model hidden-state shape differs from plan")
            # Numerical errors are sample-local. System/forward errors are never retried here.
            with np.errstate(over="ignore", invalid="ignore"):
                valid = np.isfinite(states).all(axis=(1, 2)) & np.isfinite(states.astype(extraction["storage_dtype"])).all(axis=(1, 2))
            good = np.flatnonzero(valid)
            if len(good):
                store.write_batch([indices[r] for r in good], states[good],
                                  [len(prompts[r]) for r in good], positions[good])
                report["new_success"] += len(good)
            for row, index in enumerate(indices):
                if not valid[row]:
                    bad_layers = [plan["layers"][p] for p in range(len(plan["layers"]))
                                  if not np.isfinite(states[row, p]).all() or
                                  np.any(np.abs(states[row, p]) > np.finfo(extraction["storage_dtype"]).max)]
                    error = {"sample_id": samples[index].sample_id, "layers": bad_layers,
                             "category": "sample_numeric", "reason": "nonfinite values or storage overflow"}
                    store.fail_batch([index], json.dumps(error))
                    report["errors"].append(error)

        try:
            for offset in range(0, len(pending), batch_size):
                if stop.requested or (max_batches is not None and report["batches"] >= max_batches):
                    report["status"] = "safe_stopped"
                    break
                process(pending[offset:offset + batch_size])
                report["batches"] += 1
                print(f"Extracted {report['new_success']}/{len(pending)} pending samples", flush=True)
            else:
                report["status"] = "completed" if not store.pending_indices else "incomplete"
        except Exception as exc:
            report["status"] = "failed"
            report["system_error"] = {"category": error_category(exc), "type": type(exc).__name__, "reason": str(exc)}
            raise
        finally:
            import sys
            primary = sys.exc_info()[1]
            telemetry_error = None
            report["counts"] = dict(Counter(store.h5["status"].asstr()[:]))
            report["extraction_seconds"] = time.monotonic() - extraction_start
            report["wall_seconds"] = time.monotonic() - started
            report["samples_per_second"] = report["new_success"] / max(report["extraction_seconds"], 1e-9)
            try:
                report["gpu_peaks"] = gpu_memory.snapshot(devices, "extraction")
                report["gpu_metrics_status"] = "available" if devices else "not_applicable"
            except (gpu_memory.CudaTelemetryError, torch.cuda.OutOfMemoryError) as exc:
                telemetry_error = exc
                report.update(gpu_peaks=None, gpu_metrics_status="failed", status="failed",
                              telemetry_error={"type": type(exc).__name__, "reason": str(exc),
                                               "category": error_category(exc)})
            write_json(report_path, report)
            print(json.dumps({k: v for k, v in report.items() if k not in {"model", "errors"}}), flush=True)
            if telemetry_error is not None and primary is None:
                raise telemetry_error
    if report["status"] == "safe_stopped":
        return report
    if report["status"] != "completed":
        raise IncompleteExtraction(f"Unsuccessful samples remain; inspect {report_path}")
    return path


def run_extraction(config, model=None, tokenizer=None, provenance=None, **kwargs):
    """Also classify preparation/loading failures before a store can be opened."""
    started = time.monotonic()
    try:
        return _run_extraction(config, model, tokenizer, provenance, **kwargs)
    except Exception as exc:
        path = output_path(resolve_path(config["extraction"]["output"]))
        write_json(path.parent / (path.stem + ".failures") / (uuid.uuid4().hex + ".json"), {
            "status": "failed", "category": error_category(exc), "type": type(exc).__name__,
            "reason": str(exc), "wall_seconds": time.monotonic() - started})
        raise
