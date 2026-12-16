"""Serial GPU checks/full extraction with a measured walltime admission gate."""
import copy
import gc
import hashlib
import json
import os
import subprocess
import time

import torch
import yaml

from ..artifacts import output_path, write_json, manifest_fingerprint
from ..config import load_config, resolve_path
from ..models import checkpoint_files
from .stage1_plan import freeze_plan
from .stage2_benchmark import benchmark
from .stage2_extract import run_extraction, StopRequest, error_category
from .stage3_accept import check_hidden_states


def projection(check, rows):
    """Use this model's resumed forward/write measurement, including setup margin."""
    artifact = resolve_path(check["phases"]["benchmark"]["artifact"])
    reports = [json.loads(p.read_text()) for p in (artifact.parent / (artifact.stem + ".runs")).glob("*.json")]
    successful = [r for r in reports if r["status"] in {"completed", "safe_stopped"} and r["new_success"] > 0]
    if not any(r["status"] == "completed" for r in successful):
        raise ValueError("No completed measured benchmark run")
    rate = sum(r["new_success"] for r in successful) / sum(r["extraction_seconds"] for r in successful)
    setup = max(max(0, r["wall_seconds"] - r["extraction_seconds"]) for r in successful)
    return {"samples_per_second": rate, "load_seconds": check["load_seconds"],
            "projected_full_seconds": 1.3 * (check["load_seconds"] + setup + rows / rate) + 60,
            "basis_run_ids": [r.get("run_id") for r in successful], "margin_factor": 1.3, "check_seconds": 60}


def run_budgeted(config_paths, max_seconds, directory="outputs/budgeted", stop=None, allow_tuning=True,
                 model_names=("qwen8", "qwen32", "mistral24")):
    model_names = tuple(model_names)
    if model_names not in {("qwen8", "qwen32", "mistral24"), ("qwen32",)}:
        raise ValueError("Supported workflows are all three models or priority Qwen32 only")
    root = output_path(resolve_path(directory))
    summary_path = root / "summary.json"
    if summary_path.exists():
        raise FileExistsError("Budgeted allocation already recorded; audit remaining GPU budget before another run")
    stop = stop if stop is not None else StopRequest()
    started = time.monotonic()
    end = started + max_seconds
    if os.environ.get("SLURM_JOB_END_TIME"):
        end = min(end, started + float(os.environ["SLURM_JOB_END_TIME"]) - time.time())
    reserve = 180
    report = {"status": "running", "commit": subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=resolve_path("."), text=True).strip(),
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "max_seconds": max_seconds,
              "stop_reserve_seconds": reserve, "requested_models": list(model_names),
              "checks": {}, "selected": {}, "full": {}}

    def save():
        report["wall_seconds"] = time.monotonic() - started
        report["remaining_seconds"] = max(0, end - time.monotonic())
        write_json(summary_path, report)

    def release():
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def check(name, config):
        if stop.requested or end - time.monotonic() <= reserve:
            return False
        result = benchmark(config, root / (name + "-benchmark"), stop=stop)
        report["checks"][name] = result
        release()
        save()
        return result["status"] == "completed"

    def select(name, config, measurement):
        config_path = root / "configs" / (name + "-batch" + str(config["extraction"]["batch_size"]) + ".yaml")
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
        item = {"config": str(config_path), "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                "artifact": str(resolve_path(config["extraction"]["output"])),
                "projection": projection(measurement, config["dataset"]["expected_count"])}
        report["selected"][name] = item

    try:
        if len(config_paths) != len(model_names):
            raise ValueError("Config paths must match the requested model sequence")
        configs = {name: load_config(path) for name, path in zip(model_names, config_paths)}
        for name, config in configs.items():
            if config["dataset"].get("limit") is not None or not checkpoint_files(config["model"])["complete"]:
                raise ValueError("Full source and complete offline weights required for " + name)
            plan = freeze_plan(config, output=config["extraction"]["plan"])
            identity = {key: plan[key] for key in ("dataset", "sample_ids", "splits", "split_settings")}
            identity_sha256 = manifest_fingerprint(identity)
            if "global_identity" not in report:
                report["global_identity"] = {"sha256": identity_sha256, "dataset": plan["dataset"],
                                             "split_settings": plan["split_settings"],
                                             "split_counts": {k: len(v) for k, v in plan["splits"].items()}}
            elif identity_sha256 != report["global_identity"]["sha256"]:
                raise ValueError("Models must share the exact global dataset and split")
            if not check(name, config):
                report["status"] = "safe_stopped"
                return report
            if name != "qwen8":
                select(name, config, report["checks"][name])

        def full_cost():
            return sum(item["projection"]["projected_full_seconds"] for item in report["selected"].values())

        # Runtime-only tuning; no citation/probe metrics enter this decision.
        if allow_tuning and full_cost() + reserve > end - time.monotonic():
            order = sorted(report["selected"], key=lambda n: report["selected"][n]["projection"]["projected_full_seconds"], reverse=True)
            for name in order:
                if full_cost() + reserve <= end - time.monotonic():
                    break
                if stop.requested or end - time.monotonic() < report["checks"][name]["wall_seconds"] * 1.3 + reserve:
                    break
                candidate = copy.deepcopy(configs[name])
                candidate["extraction"]["batch_size"] = 4
                base = resolve_path(candidate["extraction"]["output"]).parent.with_name(name + "-batch4")
                candidate["extraction"].update(output=str(base / "hidden_states.h5"), plan=str(base / "plan.json"))
                candidate["probe"]["output"] = str(base / "probes")
                if not check(name + "-batch4", candidate):
                    report["status"] = "safe_stopped"
                    return report
                measure = report["checks"][name + "-batch4"]
                estimate = projection(measure, candidate["dataset"]["expected_count"])
                if estimate["projected_full_seconds"] < report["selected"][name]["projection"]["projected_full_seconds"]:
                    configs[name] = candidate
                    select(name, candidate, measure)
                save()
        report["projected_full_seconds"] = full_cost()
        if stop.requested or full_cost() + reserve > end - time.monotonic():
            report["status"] = "budget_insufficient"
            return report
        for name in (model for model in model_names if model != "qwen8"):
            estimate = report["selected"][name]["projection"]["projected_full_seconds"]
            if stop.requested or estimate + reserve > end - time.monotonic():
                report["status"] = "safe_stopped"
                return report
            full_started = time.monotonic()
            result = run_extraction(configs[name], stop=stop)
            release()
            if isinstance(result, dict):
                report["status"] = "safe_stopped"
                return report
            report["full"][name] = check_hidden_states(result, configs[name], require_full=True,
                                                        expected_count=configs[name]["dataset"]["expected_count"])
            report["full"][name]["wall_seconds"] = time.monotonic() - full_started
            save()
        report["status"] = "completed"
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = {"type": type(exc).__name__, "message": str(exc), "category": error_category(exc)}
        raise
    finally:
        save()
