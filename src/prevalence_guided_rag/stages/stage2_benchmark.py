"""Small check and interrupted benchmark, reusing one frozen loaded model."""
import copy
import datetime
import os
import subprocess
import time

import torch

from ..artifacts import output_path, write_json
from ..config import resolve_path
from ..models import load_model
from .. import gpu_memory
from .stage1_plan import freeze_plan
from .stage2_extract import run_extraction, StopRequest, error_category
from .stage3_accept import check_hidden_states


def benchmark(config, directory=None, small_count=50, count=200, stop=None):
    if config["dataset"].get("limit") is not None:
        raise ValueError("Benchmark requires the full global source configuration")
    if not 0 < small_count < count or count <= config["extraction"]["batch_size"]:
        raise ValueError("Need 0 < small_count < count and more than one benchmark batch")
    destination = output_path(resolve_path(directory or
                              str(resolve_path(config["extraction"]["output"]).parent / "benchmark")))
    summary_path = destination / "summary.json"
    if summary_path.exists():
        import json
        if json.loads(summary_path.read_text())["status"] == "completed":
            raise FileExistsError("Completed benchmark exists; choose a new directory")
    stop = stop if stop is not None else StopRequest()
    started = time.monotonic()
    report = {"status": "failed", "small_count": small_count, "benchmark_count": count,
              "phases": {}, "model_loads": 0,
              "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
              "commit": subprocess.check_output(["git", "rev-parse", "HEAD"],
                                                cwd=resolve_path("."), text=True).strip(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    try:
        plan = freeze_plan(config, output=config["extraction"].get("plan"))
        if count > len(plan["sample_ids"]):
            raise ValueError("Benchmark count exceeds the full dataset")
        report["plan_sha256"] = plan["plan_sha256"]
        report["phase"] = "cuda_initialization"
        devices, report["cuda_telemetry"] = gpu_memory.prepare(config["model"])
        report["load_gpu_baseline"] = gpu_memory.begin(devices, "model_load")
        report["phase"] = "model_load"
        load_started = time.monotonic()
        model, tokenizer, provenance = load_model(config["model"])
        load_peaks = gpu_memory.snapshot(devices, "model_load")
        report.update(model_loads=1, model=provenance,
                      load_seconds=time.monotonic() - load_started,
                      load_gpu_peaks=load_peaks, load_metrics_owner="benchmark", phase="small_check")

        def extract(name, size, max_batches=None):
            current = copy.deepcopy(config)
            current["dataset"]["limit"] = size
            current["extraction"]["output"] = str(destination / (name + ".h5"))
            result = run_extraction(current, model, tokenizer, provenance, stop=stop, max_batches=max_batches)
            return current, result

        small, result = extract("small", small_count)
        if isinstance(result, dict):
            report["status"] = "safe_stopped"
            return report
        report["phases"]["small"] = check_hidden_states(result, small, expected_count=small_count)
        # Only force an interruption when this benchmark has not started yet.
        artifact = destination / "benchmark.h5"
        if not artifact.exists():
            current, result = extract("benchmark", count, max_batches=1)
            if not isinstance(result, dict) or result["status"] != "safe_stopped":
                raise RuntimeError("Interruption check failed to stop at a batch boundary")
            report["phases"]["interruption"] = check_hidden_states(artifact, current, audit=True)
        if stop.requested:
            report["status"] = "safe_stopped"
            return report
        benchmark_started = time.monotonic()
        report["phase"] = "benchmark_resume"
        current, result = extract("benchmark", count)
        report["resume_wall_seconds"] = time.monotonic() - benchmark_started
        if isinstance(result, dict):
            report["status"] = "safe_stopped"
            return report
        report["phases"]["benchmark"] = check_hidden_states(result, current, expected_count=count)
        report["status"] = "completed"
        report["phase"] = "completed"
        return report
    except Exception as exc:
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "category": error_category(exc)}
        raise
    finally:
        report["wall_seconds"] = time.monotonic() - started
        write_json(summary_path, report)
