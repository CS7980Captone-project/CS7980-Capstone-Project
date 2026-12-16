"""Process-local allocator order and fail-closed telemetry contracts, without a GPU."""
from types import SimpleNamespace

import pytest
import torch

from prevalence_guided_rag import gpu_memory


class FakeCuda:
    OutOfMemoryError = torch.cuda.OutOfMemoryError

    def __init__(self):
        self.events = []
        self.initialized = False
        self.stats = {"allocated_bytes.all.current": 32, "allocated_bytes.all.peak": 64,
                      "reserved_bytes.all.current": 128, "reserved_bytes.all.peak": 128}
        self.memory = SimpleNamespace(get_allocator_backend=lambda: "native")

    def is_initialized(self):
        return self.initialized

    def device_count(self):
        self.events.append("count")
        return 1

    def init(self):
        self.events.append("init")
        self.initialized = True

    def current_device(self):
        assert self.initialized
        return 0

    def get_device_name(self, _device):
        return "test GPU"

    def get_device_properties(self, _device):
        return SimpleNamespace(total_memory=80 * 1024**3, uuid="GPU-test")

    def synchronize(self, device):
        assert self.initialized and device == 0
        self.events.append("synchronize")

    def memory_stats(self, device):
        assert self.initialized and device == 0
        self.events.append("stats")
        return self.stats

    def reset_peak_memory_stats(self, device):
        if not self.initialized:
            raise RuntimeError("Invalid device argument")
        assert device == 0
        self.events.append("reset")


def test_cold_allocator_is_initialized_before_reset(monkeypatch):
    fake = FakeCuda()
    with pytest.raises(RuntimeError, match="Invalid device argument"):
        fake.reset_peak_memory_stats(0)
    monkeypatch.setattr(gpu_memory.torch, "cuda", fake)
    devices, info = gpu_memory.prepare({"device_map": "cuda:0", "require_single_gpu": True})
    baseline = gpu_memory.begin(devices, "model_load")
    assert fake.events.index("init") < fake.events.index("reset")
    assert info["initialized_before"] is False and info["initialized_after"] is True
    assert baseline[0]["current_allocated_bytes"] == 32
    assert gpu_memory.snapshot(devices, "extraction")[0]["reserved_bytes"] == 128


def test_cpu_config_never_touches_cuda(monkeypatch):
    fake = FakeCuda()
    monkeypatch.setattr(gpu_memory.torch, "cuda", fake)
    devices, info = gpu_memory.prepare({"device_map": "cpu"})
    assert not fake.events and not devices and info["status"] == "not_applicable"
    assert gpu_memory.begin(devices, "cpu") == gpu_memory.snapshot(devices, "cpu") == []


def test_missing_statistics_are_errors_not_zero(monkeypatch):
    fake = FakeCuda()
    fake.initialized = True
    fake.stats = {}
    monkeypatch.setattr(gpu_memory.torch, "cuda", fake)
    with pytest.raises(gpu_memory.CudaTelemetryError, match="Missing allocator statistics") as error:
        gpu_memory.snapshot((0,), "extraction")
    assert error.value.phase == "extraction" and error.value.device == 0


def test_out_of_memory_is_not_reclassified():
    original = torch.cuda.OutOfMemoryError("original CUDA OOM")
    def fail():
        raise original
    with pytest.raises(torch.cuda.OutOfMemoryError) as error:
        gpu_memory._call("memory_stats", "extraction", 0, fail)
    assert error.value is original


def test_reset_failure_contains_phase_and_device(monkeypatch):
    fake = FakeCuda()
    fake.initialized = True
    def fail(_device):
        raise RuntimeError("bad statistic operation")
    fake.reset_peak_memory_stats = fail
    monkeypatch.setattr(gpu_memory.torch, "cuda", fake)
    with pytest.raises(gpu_memory.CudaTelemetryError) as error:
        gpu_memory.begin((0,), "model_load")
    assert error.value.operation == "reset_peak_memory_stats"
    assert error.value.phase == "model_load" and error.value.device == 0


def test_allocator_backend_is_not_silently_switched(monkeypatch):
    fake = FakeCuda()
    fake.memory.get_allocator_backend = lambda: "cudaMallocAsync"
    monkeypatch.setattr(gpu_memory.torch, "cuda", fake)
    with pytest.raises(gpu_memory.CudaTelemetryError, match="environment was not changed"):
        gpu_memory.prepare({"device_map": "cuda:0", "require_single_gpu": True})
