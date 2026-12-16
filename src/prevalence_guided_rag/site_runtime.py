"""Small site/run adapter around the existing Stage 0–4 implementation.

Freeze metadata locally, render (never submit) a job, execute a verified snapshot.
No model is imported by freeze or job rendering.
"""
import contextlib
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import uuid
from datetime import datetime, timezone

from .config import PROJECT_ROOT, load_site, portable_config, resolve_path
from .artifacts import artifact_lock, output_path, write_json, manifest_fingerprint, environment_versions


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def implementation():
    paths = sorted((PROJECT_ROOT / "src/prevalence_guided_rag").rglob("*.py"))
    paths += [PROJECT_ROOT / "scripts/prevalence_pipeline.py"]
    return {str(p.relative_to(PROJECT_ROOT)).replace("\\", "/"): digest(p) for p in paths}


def commit():
    return subprocess.check_output(["git", "-C", str(PROJECT_ROOT), "rev-parse", "HEAD"], text=True).strip()


def freeze_run(config_path, site_path, run_dir, artifact, limit=None):
    run, artifact = output_path(run_dir), output_path(artifact)
    if any(c in str(p) for p in (run, artifact) for c in "\n\r\0"):
        raise ValueError("Run/artifact paths must not contain control characters")
    if artifact.is_relative_to(run) or run == artifact:
        raise ValueError("Representation artifact must be outside the independent run directory")
    site = load_site(site_path)
    config = portable_config(config_path, site, run, artifact)
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("Development limit must be positive")
        config["dataset"]["limit"] = limit
    dataset = Path(config["dataset"]["path"])
    if not dataset.is_file():
        raise ValueError("Dataset must exist before freezing a run")
    with artifact_lock(run):
        run.mkdir(parents=True, exist_ok=False)
        (run / "logs").mkdir()
        write_json(run / "config.json", config)
        write_json(run / "site.json", site)
        record = {"run_schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
                  "code_commit": commit(), "code_root_at_freeze": str(PROJECT_ROOT),
                  "implementation_sha256": implementation(), "config_sha256": digest(run / "config.json"),
                  "site_sha256": digest(run / "site.json"), "dataset_sha256": digest(dataset),
                  "source_config": str(resolve_path(config_path)), "source_site": str(resolve_path(site_path)),
                  "source_config_sha256": digest(resolve_path(config_path)), "source_site_sha256": digest(resolve_path(site_path)),
                  "artifact": str(artifact), "git_status_at_freeze": subprocess.check_output(
                      ["git", "-C", str(PROJECT_ROOT), "status", "--short"], text=True)}
        sidecar = artifact.with_suffix(".manifest.json")
        record["artifact_manifest_sha256_at_freeze"] = (
            manifest_fingerprint(json.loads(sidecar.read_text(encoding="utf-8"))) if sidecar.is_file() else None)
        record["record_sha256"] = manifest_fingerprint(record)
        write_json(run / "run.json", record)
    return record


def read_run(run_dir):
    run = Path(run_dir).resolve()
    record = json.loads((run / "run.json").read_text(encoding="utf-8"))
    if record.get("record_sha256") != manifest_fingerprint({k: v for k, v in record.items() if k != "record_sha256"}):
        raise ValueError("Run snapshot record checksum changed")
    if record.get("run_schema") != 1:
        raise ValueError("Unsupported run snapshot schema")
    if digest(run / "config.json") != record["config_sha256"] or digest(run / "site.json") != record["site_sha256"]:
        raise ValueError("Frozen configuration/site snapshot changed")
    if commit() != record["code_commit"] or implementation() != record["implementation_sha256"]:
        raise ValueError("Frozen runtime code changed; use the recorded checkout or freeze a new run")
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    site = json.loads((run / "site.json").read_text(encoding="utf-8"))
    if digest(config["dataset"]["path"]) != record["dataset_sha256"]:
        raise ValueError("Frozen source dataset changed")
    expected = record.get("artifact_manifest_sha256_at_freeze")
    if expected is not None:
        sidecar = Path(config["extraction"]["output"]).with_suffix(".manifest.json")
        if not sidecar.is_file() or manifest_fingerprint(json.loads(sidecar.read_text(encoding="utf-8"))) != expected:
            raise ValueError("Frozen input artifact manifest changed")
    return config, site, record


def gpu_stage(stage, config):
    if stage == 'stage4' and config.get('probe', {}).get('estimator') == 'mlp':
        device = config['probe'].get('mlp', {}).get('device', 'cpu')
        if device not in ('cpu', 'cuda'):
            raise ValueError('Invalid MLP device')
        return device == 'cuda'
    return stage in {"stage2", "benchmark", "stage8", "popqa", "self_assess", "popqa_self_assess"} and config["model"].get("require_single_gpu", False)


def gpu_preflight(site):
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("GPU execution requires a compute-node Slurm allocation")
    spec = site["scheduler"].get("gpu", {})
    pattern, minimum = spec.get("expected_name_regex"), spec.get("minimum_memory_mib")
    if not isinstance(pattern, str) or not pattern or type(minimum) is not int or minimum < 1:
        raise ValueError("Fill verified GPU expected_name_regex and minimum_memory_mib")
    import torch
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one logical visible GPU")
    prop = torch.cuda.get_device_properties(0)
    if not re.search(pattern, prop.name) or prop.total_memory / 1024**2 < minimum:
        raise RuntimeError(f"Unexpected GPU before model loading: {prop.name}, {prop.total_memory} bytes")
    print(json.dumps({"gpu": prop.name, "memory_bytes": prop.total_memory,
                      "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                      "torch": torch.__version__, "cuda_build": torch.version.cuda}))
    print(subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv"], text=True))


class Tee:
    def __init__(self, console, file):
        self.console, self.file = console, file
    def write(self, value):
        self.console.write(value)
        self.file.write(value)
        self.file.flush()
    def flush(self):
        self.console.flush()
        self.file.flush()


@contextlib.contextmanager
def _execution(run_dir, stage, download=None):
    run = Path(run_dir).resolve()
    with artifact_lock(run):
        config, site, frozen = read_run(run)
        if site.get("name") == "aicr" and not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("AICR stage execution requires an allocated compute job; freeze/job are control-only")
        if os.path.normcase(os.path.abspath(sys.executable)) != os.path.normcase(site["python"]):
            raise ValueError("Execute with the frozen site's Python interpreter")
        if stage == 'stage4' and config.get('probe', {}).get('estimator') == 'mlp':
            os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        os.environ.update(HF_HOME=site["hf_home"], HF_HUB_CACHE=str(Path(site["hf_home"]) / "hub"),
                          HF_HUB_OFFLINE="0" if download else "1", TRANSFORMERS_OFFLINE="0" if download else "1",
                          TOKENIZERS_PARALLELISM="false", PYTHONDONTWRITEBYTECODE="1")
        threads = site["scheduler"]["cpus"]
        allocated = os.environ.get("SLURM_CPUS_PER_TASK")
        if allocated and (not allocated.isdigit() or threads > int(allocated)):
            raise RuntimeError("Configured threads exceed allocated CPUs")
        for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[key] = str(threads)
        gpu = gpu_stage(stage, config)
        if not gpu:
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
        tag = stage + "-" + uuid.uuid4().hex
        record = {"stage": stage, "status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                  "code_commit": frozen["code_commit"], "config_sha256": frozen["config_sha256"],
                  "site_sha256": frozen["site_sha256"], "config": config, "python": sys.executable,
                  "hostname": socket.gethostname(), "python_version": platform.python_version(),
                  "environment": environment_versions(), "slurm": {k: os.environ.get(k) for k in
                      ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_CPUS_PER_TASK", "SLURM_JOB_NODELIST")}}
        record_path = run / "logs" / (tag + ".json")
        write_json(record_path, record)
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=threads), (run / "logs" / (tag + ".log")).open("x", encoding="utf-8") as sink:
            with contextlib.redirect_stdout(Tee(sys.stdout, sink)), contextlib.redirect_stderr(Tee(sys.stderr, sink)), contextlib.ExitStack() as guards:
                try:
                    if stage == 'stage4' and config.get('probe', {}).get('estimator') == 'mlp':
                        from .stages.probing.source_guard import source_use
                        guards.enter_context(source_use(run, frozen['implementation_sha256'], implementation))
                    if gpu:
                        gpu_preflight(site)
                    yield config, record
                    guards.close()
                except BaseException as exc:
                    record.update(status="failed", error={"type": type(exc).__name__, "message": str(exc)})
                    raise
                finally:
                    record["ended_utc"] = datetime.now(timezone.utc).isoformat()
                    sidecar = Path(config["extraction"]["output"]).with_suffix(".manifest.json")
                    if sidecar.is_file():
                        record["input_manifest_sha256"] = manifest_fingerprint(json.loads(sidecar.read_text(encoding="utf-8")))
                    write_json(record_path, record)


@contextlib.contextmanager
def execution(run_dir, stage, download=None):
    keys = ("HF_HOME", "HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "TOKENIZERS_PARALLELISM",
            "PYTHONDONTWRITEBYTECODE", "CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "CUBLAS_WORKSPACE_CONFIG")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        with _execution(run_dir, stage, download) as value:
            yield value
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def render_job(run_dir, stage, *, resume=False, evaluate_test=None, download=None):
    config, site, _ = read_run(run_dir)
    spec = site["scheduler"]
    values = {"partition": spec.get("partition"), "account": spec.get("account"),
              "cpus-per-task": spec.get("cpus"), "mem": spec.get("memory"), "time": spec.get("time")}
    if spec.get("qos"):
        values["qos"] = spec["qos"]
    for key, value in values.items():
        if value is None or not re.fullmatch(r"[A-Za-z0-9_.:,/@+|&=\[\]-]+", str(value)):
            raise ValueError(f"Missing or invalid required scheduler resource: {key}")
    match = re.fullmatch(r"(?:(\d+)-)?(\d+):(\d{2}):(\d{2})", str(values["time"]))
    if not match or int(match[3]) > 59 or int(match[4]) > 59:
        raise ValueError("time must be Slurm [days-]HH:MM:SS")
    seconds = int(match[1] or 0)*86400 + int(match[2])*3600 + int(match[3])*60 + int(match[4])
    signal = spec.get("signal_seconds", 300)
    if type(signal) is not int or not 0 < signal < seconds:
        raise ValueError("Early signal must be positive and less than the verified time limit")
    if gpu_stage(stage, config):
        gpu = spec.get("gpu", {})
        if bool(gpu.get("gres")) == bool(gpu.get("gpus")):
            raise ValueError("Specify exactly one verified GPU request: gres or gpus")
        request = str(gpu.get("gres") or gpu.get("gpus"))
        pattern = r"gpu(?::[A-Za-z0-9_.-]+)?:1" if gpu.get("gres") else r"(?:[A-Za-z0-9_.-]+:)?1"
        if not re.fullmatch(pattern, request):
            raise ValueError("This protocol requests exactly one GPU")
        for key in ("gres", "gpus", "constraint"):
            if gpu.get(key):
                if not re.fullmatch(r"[A-Za-z0-9_.:@+|&=\[\]-]+", str(gpu[key])):
                    raise ValueError("Invalid GPU scheduler value")
                values[key] = gpu[key]
        if not gpu.get("expected_name_regex") or type(gpu.get("minimum_memory_mib")) is not int:
            raise ValueError("GPU runtime expectations must be specified before rendering")
    run = Path(run_dir).resolve()
    q = shlex.quote
    command = [site["python"], "-u", str(PROJECT_ROOT / "scripts/prevalence_pipeline.py"), stage, "--run", str(run)]
    if resume: command += ["--resume"]
    if evaluate_test is not None: command += ["--evaluate-test" if evaluate_test else "--selection-only"]
    if download:
        if stage != "stage0": raise ValueError("Downloads belong only to Stage 0")
        command += ["--download", download]
    lines = ["#!/usr/bin/env bash", "# Rendered only: no job was submitted.", "#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --no-requeue"]
    lines += [f"#SBATCH --{k}={v}" for k, v in values.items()]
    lines += [f"#SBATCH --signal=B:USR1@{signal}", f"#SBATCH --output={q(str(run / 'logs/%x-%j.out'))}",
              f"#SBATCH --error={q(str(run / 'logs/%x-%j.err'))}", "set -euo pipefail",
              "# Background telemetry sidecar (read-only, standard library); exits with the stage process.",
              shlex.join([site["python"], "-u", str(PROJECT_ROOT / "src/prevalence_guided_rag/telemetry.py"),
                          "--run", str(run), "--pid"]) + " $$ --interval 30 >/dev/null 2>&1 &",
              "# exec forwards batch USR1 directly to the existing Python safe-stop handlers.",
              "exec " + shlex.join(command)]
    target = run / (stage + ".sbatch")
    with target.open("x", encoding="utf-8", newline="\n") as sink:
        sink.write("\n".join(lines) + "\n")
    return target
