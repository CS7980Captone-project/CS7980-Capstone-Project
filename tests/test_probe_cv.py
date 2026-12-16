"""Tiny offline contracts for the shared train-only CV strategy, not a formal CV run."""
import csv
import json

import h5py
import numpy as np
import pytest

from test_prevalence_contracts import synthetic_artifact
from test_probe_recovery import assert_same_parameters
from prevalence_guided_rag import prevalence as p, probe_cv as cv
from prevalence_guided_rag.probe_checkpoints import CorruptProbeCheckpoint, ProbeStop


SETTINGS = {"n_splits": 5, "shuffle": True, "random_state": 42,
            "prior_test_results_observed": True}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_id_folds_cover_train_once_without_outer_leakage(tmp_path):
    _, split, manifest = synthetic_artifact(tmp_path / "states.h5")
    plan = cv.make_folds(manifest, SETTINGS)
    membership = plan["validation_fold_by_sample_id"]
    assert set(membership) == set(split["train"])
    assert not set(membership) & set(split["validation"] + split["test"])
    assert set(membership.values()) == set(range(5))
    covered = []
    ids = list(reversed(split["train"]))
    for fold in range(5):
        fit, held, _ = cv.fold_spec(plan, ids, fold)
        assert not set(fit) & set(held)
        assert set(fit) | set(held) == set(range(len(ids)))
        covered.extend(ids[i] for i in held)
    assert sorted(covered) == sorted(split["train"])
    shuffled = {**manifest, "splits": {k: list(reversed(v)) for k, v in split.items()}}
    assert cv.make_folds(shuffled, SETTINGS)["validation_fold_by_sample_id"] == membership


def test_each_fold_scaler_and_ridge_fit_only_fold_train_then_full_train(tmp_path, monkeypatch):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    _, split, manifest = synthetic_artifact(artifact)
    plan = cv.make_folds(manifest, SETTINGS)
    fits, ridge_counts = [], []
    original_scaler, original_ridge = p.StandardScaler.fit, p.Ridge.fit
    def fit_scaler(self, X, y=None, **kwargs):
        fits.append(X.copy())
        return original_scaler(self, X, y, **kwargs)
    def fit_ridge(self, X, y, **kwargs):
        ridge_counts.append(len(y))
        return original_ridge(self, X, y, **kwargs)
    monkeypatch.setattr(p.StandardScaler, "fit", fit_scaler)
    monkeypatch.setattr(p.Ridge, "fit", fit_ridge)
    result = p.train_layerwise(artifact, output, [0.1, 10], cv=SETTINGS)
    assert result["status"] == "selection_frozen"
    expected = []
    with h5py.File(artifact) as h5:
        labels = h5["split"].asstr()[:]
        indices = np.flatnonzero(labels == "train")
        ids = h5["sample_ids"].asstr()[indices].tolist()
        for layer in range(3):
            X = h5["hidden_states"][indices, layer, :].astype(np.float32)
            for alpha in [0.1, 10]:
                for fold in range(5):
                    fit, _, _ = cv.fold_spec(plan, ids, fold)
                    expected.append(X[fit])
            expected.append(X)
    assert len(fits) == len(expected) == 33
    for actual, wanted, ridge_count in zip(fits, expected, ridge_counts, strict=True):
        np.testing.assert_array_equal(actual, wanted)
        assert ridge_count == len(wanted)


def test_cv_default_never_reads_test_and_all_layers_share_folds(tmp_path, monkeypatch):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    features = p._features
    def guarded(h5, indices, position):
        assert "test" not in set(h5["split"].asstr()[indices])
        return features(h5, indices, position)
    monkeypatch.setattr(p, "_features", guarded)
    result = p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS)
    assert result["status"] == "selection_frozen" and result["test_evaluated"] is False
    assert not (output / "summary.json").exists() and not (output / "predictions.csv").exists()
    for fold in range(5):
        records = [read(output / f"cv/layer_{layer}/alpha_0/fold_{fold}.json") for layer in range(3)]
        assert len({r["fold_train_ids_sha256"] for r in records}) == 1
        assert len({r["fold_validation_ids_sha256"] for r in records}) == 1
    rows = list(csv.DictReader((output / "cv_fold_scores.csv").open()))
    assert len(rows) == 30
    candidates = list(csv.DictReader((output / "cv_candidates.csv").open()))
    assert len(candidates) == 6
    first = candidates[0]
    scores = [read(output / f"cv/layer_0/alpha_0/fold_{f}.json")["validation"]["r2"] for f in range(5)]
    assert float(first["r2"]) == np.mean(scores)
    assert float(first["std_r2"]) == np.std(scores, ddof=1)
    assert not (output / "validation_candidates.csv").exists()  # CV scores must not pretend to be outer validation.


def test_changed_test_labels_and_features_cannot_change_selection(tmp_path):
    first, second = tmp_path / "a.h5", tmp_path / "b.h5"
    synthetic_artifact(first)
    synthetic_artifact(second, perturb_test=True)
    a, b = tmp_path / "a", tmp_path / "b"
    one = p.train_layerwise(first, a, [0.1, 10], cv=SETTINGS)
    two = p.train_layerwise(second, b, [0.1, 10], cv=SETTINGS)
    assert one["selection"]["selected_layer"] == two["selection"]["selected_layer"]
    assert one["selection"]["per_layer_alpha"] == two["selection"]["per_layer_alpha"]
    assert_same_parameters(a, b)


def test_explicit_test_phase_resumes_frozen_selection_without_fitting(tmp_path, monkeypatch):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS)
    original_selection = (output / "selection.json").read_bytes()
    original_features = p._features
    def read_features(h5, indices, position):
        if "test" in set(h5["split"].asstr()[indices]):
            assert (output / "selection.json").read_bytes() == original_selection
        return original_features(h5, indices, position)
    monkeypatch.setattr(p.Ridge, "fit", lambda *a, **k: pytest.fail("Frozen selection refitted a model"))
    monkeypatch.setattr(p, "_features", read_features)
    result = p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS, resume=True, evaluate_test=True)
    assert result["status"] == "completed" and result["protocol"] == cv.PROTOCOL
    assert result["prior_test_results_observed"] is True
    assert len(list(csv.DictReader((output / "layer_metrics.csv").open()))) == 3


def test_ties_and_layer_ties_are_deterministic(tmp_path, monkeypatch):
    options = [{"alpha": a, "r2": 0.5, "spearman": 0.8} for a in [10, 1, .1]]
    assert cv.choose_alpha(options) == .1
    options[0]["spearman"] = .9
    assert cv.choose_alpha(options) == 10
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    monkeypatch.setattr(p, "metrics", lambda *a: {"r2": .5, "spearman": .8,
                                                 "r2_status": "defined", "spearman_status": "defined"})
    result = p.train_layerwise(artifact, output, [10, 1], cv=SETTINGS)
    assert result["selection"]["selected_layer"] == 0
    assert set(result["selection"]["per_layer_alpha"].values()) == {1}


def test_fold_interruption_resume_matches_reference(tmp_path, monkeypatch):
    artifact, reference, output = tmp_path / "states.h5", tmp_path / "reference", tmp_path / "out"
    synthetic_artifact(artifact)
    expected = p.train_layerwise(artifact, reference, [1, 10], cv=SETTINGS)
    stop = ProbeStop()
    real_fit = p.Ridge.fit
    def interrupted(self, *args, **kwargs):
        value = real_fit(self, *args, **kwargs)
        stop.request()
        return value
    monkeypatch.setattr(p.Ridge, "fit", interrupted)
    partial = p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS, stop=stop)
    assert partial["status"] == "safe_stopped" and partial["fitted_cv_folds"] == 1
    assert not (output / "selection.json").exists()
    monkeypatch.setattr(p.Ridge, "fit", real_fit)
    actual = p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS, resume=True)
    report = read(output / "progress.json")
    assert report["resumed_cv_folds"] == 1 and report["fitted_cv_folds"] == 29
    assert actual["selection"] == expected["selection"]
    assert_same_parameters(reference, output)


@pytest.mark.parametrize("change", ["seed", "alpha", "source", "fold_file", "non_cv"])
def test_resume_identity_conflicts_rejected(tmp_path, change):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1, 10], cv=SETTINGS, max_layers=1)
    settings, alphas, kwargs = SETTINGS, [1, 10], {}
    if change == "seed": settings = {**SETTINGS, "random_state": 43}
    elif change == "alpha": alphas = [1, 100]
    elif change == "source": kwargs["provenance"] = {"source": "changed"}
    elif change == "non_cv": settings = None
    else:
        value = read(output / "folds.json")
        value["validation_fold_by_sample_id"][next(iter(value["validation_fold_by_sample_id"]))] = 99
        (output / "folds.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="identity mismatch|folds changed"):
        p.train_layerwise(artifact, output, alphas, cv=settings, resume=True, **kwargs)


@pytest.mark.parametrize("change", ["corrupt", "missing"])
def test_completed_layer_rejects_damaged_fold(tmp_path, change):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1], cv=SETTINGS, max_layers=1)
    checkpoint = output / "cv/layer_0/alpha_0/fold_0.json"
    if change == "missing": checkpoint.unlink()
    else: checkpoint.write_text("corrupt")
    with pytest.raises(CorruptProbeCheckpoint):
        p.train_layerwise(artifact, output, [1], cv=SETTINGS, resume=True)


def test_cv_refuses_legacy_parameters_and_bad_source(tmp_path):
    artifact = tmp_path / "states.h5"
    synthetic_artifact(artifact)
    with pytest.raises(ValueError, match="cannot be imported"):
        p.train_layerwise(artifact, tmp_path / "a", [1], cv=SETTINGS, legacy_audit={})
    with pytest.raises(ValueError, match="source provenance mismatch"):
        p.train_layerwise(artifact, tmp_path / "b", [1], cv=SETTINGS,
                          provenance={"artifact_file_sha256": "wrong"})


def test_fold_error_saved_and_not_misreported_complete(tmp_path, monkeypatch):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    monkeypatch.setattr(p.Ridge, "fit", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("intentional fit failure")))
    with pytest.raises(RuntimeError, match="intentional"):
        p.train_layerwise(artifact, output, [1], cv=SETTINGS)
    assert read(output / "progress.json")["status"] == "failed"
    failure = read(output / "cv_failures/layer_0_alpha_0_fold_0.json")
    assert failure["status"] == "failed" and failure["layer_index"] == failure["fold_index"] == 0
    assert not (output / "summary.json").exists()


def test_outer_validation_cannot_change_cv_alpha(tmp_path):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(25, 5)).astype(np.float32)
    y = X[:, 0] + rng.normal(size=25)
    ids = [str(i) for i in range(25)]
    plan = cv.make_folds({"splits": {"train": ids, "validation": ["v1", "v2"], "test": ["t1", "t2"]}}, SETTINGS)
    results = []
    for name, labels in [("one", np.arange(6)), ("two", np.arange(6)[::-1] * 1000)]:
        result, candidates, _ = cv.select_cv_probe(X, y, ids, X[:6], labels, [1, 10],
            output=tmp_path / name, layer=0, plan=plan, identity_sha="test", build_model=p.build_probe,
            score=p.metrics, stop=ProbeStop(), on_fold=lambda *args: None)
        results.append((result[1], candidates))
    assert results[0] == results[1]


def test_completed_test_run_cannot_be_relabelled_selection_only(tmp_path):
    artifact, output = tmp_path / "states.h5", tmp_path / "out"
    synthetic_artifact(artifact)
    p.train_layerwise(artifact, output, [1], cv=SETTINGS, evaluate_test=True)
    summary = (output / "summary.json").read_bytes()
    with pytest.raises(ValueError, match="already contains final test"):
        p.train_layerwise(artifact, output, [1], cv=SETTINGS, resume=True)
    assert (output / "summary.json").read_bytes() == summary


def test_cpu_templates_and_cv_config_are_separate():
    from pathlib import Path
    from prevalence_guided_rag.config import load_config
    root = Path(__file__).resolve().parents[1]
    formal = load_config(root / "configs/qwen32_train_cv.yaml")
    bench = load_config(root / "configs/qwen32_train_cv_benchmark.yaml")
    original = load_config(root / "configs/qwen32_cpu_resume.yaml")
    assert formal["extraction"]["output"] == bench["extraction"]["output"] == original["extraction"]["output"]
    assert len({formal["probe"]["output"], bench["probe"]["output"], original["probe"]["output"]}) == 3
    assert formal["probe"]["cv"]["n_splits"] == 5 and "probe_source" in formal
    for name in ["benchmark_qwen32_cv.sbatch", "train_qwen32_cv.sbatch"]:
        text = (root / "scripts/slurm" / name).read_text()
        assert "--gres" not in text and "--gpus" not in text
        assert "--cpus-per-task=8" in text and "--signal=B:USR1@300" in text
    assert "PGR_PROBE_SELECTION_ONLY=1" in (root / "scripts/slurm/benchmark_qwen32_cv.sbatch").read_text()


def test_benchmark_total_cap_survives_resume_and_has_separate_acceptance(tmp_path, monkeypatch):
    from check_cv_benchmark import accept_benchmark
    from prevalence_guided_rag.artifacts import HiddenStateStore, build_manifest
    source = tmp_path / "source.h5"
    samples, splits, _ = synthetic_artifact(source)
    with h5py.File(source) as h5:
        states = h5["hidden_states"][:]
    states = np.concatenate([states, states[:, :1]], axis=1)
    artifact = tmp_path / "four.h5"
    manifest = build_manifest(samples, splits, list(range(4)), 8, {"model": "synthetic"},
                              {"storage_dtype": "float32"}, "prompt")
    with HiddenStateStore(artifact, samples, splits, manifest) as store:
        store.write_batch(list(range(40)), states, np.full(40, 6), np.full(40, 5))
    output = tmp_path / "bench"
    alphas = [.01, .1, 1, 10, 100, 1000, 10000]
    p.train_layerwise(artifact, output, alphas, cv=SETTINGS, max_layers=1)
    with pytest.raises(ValueError, match="not a complete"):
        accept_benchmark(output)
    result = p.train_layerwise(artifact, output, alphas, cv=SETTINGS, resume=True, max_total_layers=3)
    assert result["status"] == "safe_stopped" and result["completed_layers"] == 3
    assert result["skipped_layers"] == 1 and result["fitted_cv_folds"] == 70
    summary = accept_benchmark(output)
    assert summary["status"] == "benchmark_completed" and summary["test_evaluated"] is False
    assert not (output / "selection.json").exists() and not (output / "layer_3.npz").exists()
    monkeypatch.setattr(p.Ridge, "fit", lambda *a, **k: pytest.fail("Completed benchmark continued fitting"))
    assert p.train_layerwise(artifact, output, alphas, cv=SETTINGS, resume=True, max_total_layers=3)["completed_layers"] == 3
