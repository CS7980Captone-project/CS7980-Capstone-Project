"""CPU recovery tests: committed candidates, provenance, corruption, and test isolation."""
import csv
import json

import h5py
import numpy as np
import pytest

from test_prevalence_contracts import synthetic_artifact
from prevalence_guided_rag import prevalence as p
from prevalence_guided_rag.artifacts import manifest_fingerprint
from prevalence_guided_rag.probe_checkpoints import (CorruptProbeCheckpoint, ProbeStop, digest,
                                                     validate_parameters)


def assert_same_parameters(first, second):
    for layer in range(3):
        with np.load(first / f"layer_{layer}.npz") as a, np.load(second / f"layer_{layer}.npz") as b:
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name])


def test_layer_stop_and_resume_is_identical(tmp_path, monkeypatch):
    artifact = tmp_path / "states.h5"
    synthetic_artifact(artifact)
    reference, recovered = tmp_path / "reference", tmp_path / "recovered"
    expected = p.train_layerwise(artifact, reference, [0.1, 1, 10])
    partial = p.train_layerwise(artifact, recovered, [0.1, 1, 10], max_layers=1)
    assert partial["status"] == "safe_stopped" and partial["completed_layers"] == 1
    assert not (recovered / "selection.json").exists()
    original_fit = p.Ridge.fit
    fitted = []
    def record_fit(self, *args, **kwargs):
        fitted.append(self.alpha)
        return original_fit(self, *args, **kwargs)
    monkeypatch.setattr(p.Ridge, "fit", record_fit)
    actual = p.train_layerwise(artifact, recovered, [0.1, 1, 10], resume=True)
    assert len(fitted) == 6  # The completed first layer is not refitted.
    assert actual["selection"]["per_layer_alpha"] == expected["selection"]["per_layer_alpha"]
    assert actual["selected_layer_metrics"] == expected["selected_layer_metrics"]
    assert_same_parameters(reference, recovered)
    monkeypatch.setattr(p.Ridge, "fit", lambda *a, **k: pytest.fail("Completed resume refitted a model"))
    assert p.train_layerwise(artifact, recovered, [0.1, 1, 10], resume=True)["status"] == "completed"


def test_candidate_stop_keeps_completed_fit_and_no_test_reads(tmp_path, monkeypatch):
    artifact, output = tmp_path / "states.h5", tmp_path / "probes"
    synthetic_artifact(artifact)
    stop = ProbeStop()
    original_fit, original_features = p.Ridge.fit, p._features
    fits = []
    def fit(self, *args, **kwargs):
        result = original_fit(self, *args, **kwargs)
        fits.append(self.alpha)
        stop.request()
        return result
    def read(h5, indices, position):
        if "test" in set(h5["split"].asstr()[indices]):
            assert (output / "selection.json").exists()
        return original_features(h5, indices, position)
    monkeypatch.setattr(p.Ridge, "fit", fit)
    monkeypatch.setattr(p, "_features", read)
    result = p.train_layerwise(artifact, output, [1, 10], stop=stop)
    assert result["status"] == "safe_stopped" and len(fits) == 1
    assert (output / "checkpoints/layer_0/candidate_0.json").exists()
    assert not (output / "selection.json").exists()
    monkeypatch.setattr(p.Ridge, "fit", original_fit)
    final = p.train_layerwise(artifact, output, [1, 10], resume=True)
    assert final["status"] == "completed"
    report = json.loads((output / "progress.json").read_text())
    assert report["resumed_candidates"] == 1 and report["fitted_candidates"] == 5


@pytest.mark.parametrize("change", ["alphas", "artifact", "provenance", "solver"])
def test_resume_rejects_identity_changes(tmp_path, monkeypatch, change):
    artifact, output = tmp_path / "states.h5", tmp_path / "probes"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1, 10], max_layers=1)
    alphas, options = [1, 10], {}
    if change == "alphas":
        alphas = [1, 100]
    elif change == "artifact":
        artifact = tmp_path / "changed.h5"
        synthetic_artifact(artifact, perturb_test=True)
    elif change == "provenance":
        options["provenance"] = {"commit": "other"}
    else:
        import prevalence_guided_rag.probe_checkpoints as c
        monkeypatch.setattr(c, "SOLVER", {**c.SOLVER, "tol": 1e-5})
    with pytest.raises(ValueError, match="identity mismatch"):
        p.train_layerwise(artifact, output, alphas, resume=True, **options)


@pytest.mark.parametrize("which", ["parameters", "record", "candidate"])
def test_committed_corruption_is_rejected(tmp_path, which):
    artifact, output = tmp_path / "states.h5", tmp_path / "probes"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1, 10], max_layers=1)
    path = {"parameters": output / "layer_0.npz", "record": output / "checkpoints/layer_0.json",
            "candidate": output / "checkpoints/layer_0/candidate_0.npz"}[which]
    path.write_bytes(b"corrupt")
    with pytest.raises(CorruptProbeCheckpoint):
        p.train_layerwise(artifact, output, [1, 10], resume=True)


def test_orphan_file_is_pending_and_legacy_reuse_matches(tmp_path):
    artifact = tmp_path / "states.h5"
    _, _, manifest = synthetic_artifact(artifact)
    alphas = [0.1, 1, 10]
    reference = tmp_path / "reference"
    p.train_layerwise(artifact, reference, alphas)
    legacy = reference / "layer_0.npz"
    before = digest(legacy)
    audit = {"status": "audited", "artifact_manifest_sha256": manifest_fingerprint(manifest),
             "alphas": alphas, "parameters": {"0": {"path": str(legacy), "sha256": before}}}
    output = tmp_path / "imported"
    partial = p.train_layerwise(artifact, output, alphas, legacy_audit=audit, max_layers=1)
    assert partial["legacy_candidates"] == 1 and partial["fitted_candidates"] == 2
    # A killed process may leave a temporary NPZ. It must not count as completed.
    orphan = output / "checkpoints/layer_1/candidate_0.npz"
    orphan.parent.mkdir(parents=True)
    orphan.write_bytes(b"incomplete")
    result = p.train_layerwise(artifact, output, alphas, legacy_audit=audit, resume=True)
    assert result["status"] == "completed" and digest(legacy) == before
    assert_same_parameters(reference, output)
    candidates = list(csv.DictReader((output / "validation_candidates.csv").open()))
    assert len(candidates) == 9


def test_wrong_legacy_scaler_is_refitted_not_trusted(tmp_path):
    artifact = tmp_path / "states.h5"
    _, _, manifest = synthetic_artifact(artifact)
    reference = tmp_path / "reference"
    p.train_layerwise(artifact, reference, [1])
    legacy = tmp_path / "wrong.npz"
    with np.load(reference / "layer_0.npz") as source:
        parameters = {name: source[name] for name in source.files}
    parameters["mean"] = parameters["mean"] + 1
    np.savez(legacy, **parameters)
    audit = {"status": "audited", "artifact_manifest_sha256": manifest_fingerprint(manifest),
             "alphas": [1.0], "parameters": {"0": {"path": str(legacy), "sha256": digest(legacy)}}}
    output = tmp_path / "rejected"
    p.train_layerwise(artifact, output, [1], legacy_audit=audit)
    report = json.loads((output / "progress.json").read_text())
    assert len(report["legacy_rejected"]) == 1 and report["legacy_candidates"] == 0
    assert_same_parameters(reference, output)


def test_legacy_shape_and_numeric_checks(tmp_path):
    path = tmp_path / "bad.npz"
    path.write_bytes(b"bad archive")
    with pytest.raises(CorruptProbeCheckpoint):
        validate_parameters(path, 0, 8, [1])


def test_source_audit_checks_recorded_chain(tmp_path, monkeypatch):
    import yaml
    from prevalence_guided_rag import probe_legacy as audit_module
    from prevalence_guided_rag.config import load_config
    from prevalence_guided_rag.artifacts import environment_versions
    artifact = tmp_path / "states.h5"
    _, _, manifest = synthetic_artifact(artifact)
    reference = tmp_path / "reference"
    p.train_layerwise(artifact, reference, [1])
    root = tmp_path / "old"
    implementation = root / "src/prevalence_guided_rag/prevalence.py"
    implementation.parent.mkdir(parents=True)
    implementation.write_text("legacy implementation")
    old_config = {"dataset": {"path": str(tmp_path / "data.csv"), "expected_count": 40},
                  "split": {"seed": 42}, "model": {"name_or_path": "synthetic"},
                  "extraction": {"output": str(artifact)}, "probe": {"alphas": [1], "output": str(reference)}}
    selected = root / "selected.yaml"
    selected.write_text(yaml.safe_dump(old_config))
    stdout, stderr, environment = root / "cpu.out", root / "cpu.err", root / "environment.txt"
    fingerprint = manifest_fingerprint(manifest)
    stdout.write_text(f"oldcommit\nJob: oldcpu | Partition: short\n{selected}\n{fingerprint}\n")
    stderr.write_text("JOB oldcpu ON node CANCELLED DUE TO TIME LIMIT")
    versions = environment_versions()
    environment.write_text("\n".join(f"{k}=={versions[k]}" for k in ("numpy", "scipy", "scikit-learn", "h5py")))
    budget_path = root / "outputs/budgeted/summary.json"
    budget_path.parent.mkdir(parents=True)
    budget = {"status": "completed", "commit": "oldcommit", "slurm_job_id": "oldgpu",
              "full": {"qwen32": {"status": "passed", "artifact_manifest_sha256": fingerprint}},
              "selected": {"qwen32": {"config": str(selected), "config_sha256": digest(selected)}}}
    budget_path.write_text(json.dumps(budget))
    source = {"checkout": str(root), "code_commit": "oldcommit", "implementation_sha256": digest(implementation),
              "gpu_job_id": "oldgpu", "cpu_job_id": "oldcpu", "stdout": str(stdout), "stderr": str(stderr),
              "environment": str(environment), "expected_layers": [0, 1, 2]}
    config = {**load_config(selected), "probe_source": source}
    monkeypatch.setattr(audit_module, "code_commit", lambda *args: "oldcommit")
    result = audit_module.audit_legacy_parameters(config, manifest, tmp_path / "audit.json")
    assert len(result["parameters"]) == 3 and result["rejected"] == []
    assert "reconstructed" in result["limitations"]
    implementation.write_text("changed")
    with pytest.raises(ValueError, match="implementation changed"):
        audit_module.audit_legacy_parameters(config, manifest, tmp_path / "changed.json")


def test_target_validation_exact_libm_fallback_without_rewriting(monkeypatch):
    import math
    from prevalence_guided_rag import artifacts
    citations = np.array([0, 2, 99, 1000000], dtype=np.int64)
    target = np.array([math.log1p(int(c)) for c in citations])
    before = target.copy()
    reference = target.copy()
    reference[1] = np.nextafter(reference[1], np.inf)
    monkeypatch.setattr(artifacts.np, "log1p", lambda _: reference.copy())
    result = artifacts.validate_log1p_targets(citations, target)
    assert result["numpy_mismatches"] == 1 and result["libm_mismatches"] == 0
    np.testing.assert_array_equal(target, before)
    for bad in (np.nextafter(target, -np.inf), target + 1e-10, np.full_like(target, np.nan)):
        with pytest.raises(ValueError):
            artifacts.validate_log1p_targets(citations, bad)
