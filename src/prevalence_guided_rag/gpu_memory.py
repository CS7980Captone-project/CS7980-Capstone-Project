"""Explicit, process-local CUDA initialization and strict phase memory metrics.

Runtime telemetry only: never changes scientific manifests or model inputs.
"""
import os
import json
import sys
import time

import torch


class CudaTelemetryError(RuntimeError):
    def __init__(self, operation, phase, device, reason):
        self.operation, self.phase, self.device = operation, phase, device
        self.category = "cuda_initialization" if phase == "initialization" else "gpu_telemetry"
        super().__init__(f"CUDA telemetry {operation} failed in {phase}, logical device {device}: {reason}")


def _call(operation, phase, device, callback):
    try:
        return callback()
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, AssertionError, ValueError) as exc:
        raise CudaTelemetryError(operation, phase, device, str(exc)) from exc


def environment():
    keys = ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_JOB_GPUS",
            "SLURM_STEP_GPUS", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER", "CUDA_MODULE_LOADING",
            "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "PYTORCH_NVML_BASED_CUDA_CHECK")
    return {"pid": os.getpid(), "python": sys.executable, "torch": torch.__version__,
            "torch_file": torch.__file__, "torch_git_version": torch.version.git_version,
            "cuda_build": torch.version.cuda, "environment": {key: os.environ.get(key) for key in keys}}


def prepare(spec):
    """A CPU config never invokes CUDA, including on a GPU-equipped test host."""
    if spec.get("device_map") == "cpu":
        return (), {"schema_version": 1, "status": "not_applicable", "reason": "cpu_model"}
    info = {"schema_version": 1, "status": "initializing", **environment(),
            "initialized_before": torch.cuda.is_initialized()}
    print(json.dumps({"cuda_telemetry_initialization": info}), flush=True)
    count = torch.cuda.device_count()
    if not count:
        if spec.get("require_single_gpu") or str(spec.get("device_map", "")).startswith("cuda"):
            raise CudaTelemetryError("device_count", "initialization", None, "No visible CUDA devices")
        info.update(status="not_applicable", reason="no_cuda_devices")
        return (), info
    started = time.monotonic()
    _call("init", "initialization", None, torch.cuda.init)
    count = torch.cuda.device_count()
    if spec.get("require_single_gpu") and count != 1:
        raise CudaTelemetryError("device_count", "initialization", None, f"Expected one visible GPU, got {count}")
    requested = spec.get("device_map", "auto")
    if isinstance(requested, str) and requested.startswith("cuda:"):
        devices = (int(requested.split(":", 1)[1]),)
    else:
        devices = tuple(range(count))
    if any(device < 0 or device >= count for device in devices):
        raise CudaTelemetryError("device_mapping", "initialization", None, f"Invalid logical devices {devices}, count={count}")
    backend = torch.cuda.memory.get_allocator_backend()
    if backend != "native":
        raise CudaTelemetryError("allocator_backend", "initialization", None,
                                 f"Strict peak telemetry requires native allocator, got {backend}; environment was not changed")
    info.update(status="available", initialized_after=torch.cuda.is_initialized(),
                init_seconds=time.monotonic() - started, device_count=count,
                current_device=torch.cuda.current_device(), allocator_backend=backend,
                devices=[{"logical_device": device, "name": torch.cuda.get_device_name(device),
                          "total_memory_bytes": torch.cuda.get_device_properties(device).total_memory,
                          "uuid": str(getattr(torch.cuda.get_device_properties(device), "uuid", "unavailable"))}
                         for device in devices])
    return devices, info


def snapshot(devices, phase):
    rows = []
    required = ("allocated_bytes.all.current", "allocated_bytes.all.peak",
                "reserved_bytes.all.current", "reserved_bytes.all.peak")
    for device in devices:
        _call("synchronize", phase, device, lambda: torch.cuda.synchronize(device))
        stats = _call("memory_stats", phase, device, lambda: torch.cuda.memory_stats(device))
        missing = [key for key in required if key not in stats]
        if missing:
            raise CudaTelemetryError("memory_stats", phase, device, f"Missing allocator statistics: {missing}")
        if any(type(stats[key]) is not int or stats[key] < 0 for key in required):
            raise CudaTelemetryError("memory_stats", phase, device, "Invalid allocator statistics")
        rows.append({"device": device, "allocated_bytes": stats[required[1]],
                     "reserved_bytes": stats[required[3]], "current_allocated_bytes": stats[required[0]],
                     "current_reserved_bytes": stats[required[2]]})
    return rows


def begin(devices, phase):
    baseline = snapshot(devices, phase)
    for device in devices:
        _call("reset_peak_memory_stats", phase, device, lambda: torch.cuda.reset_peak_memory_stats(device))
    return baseline
