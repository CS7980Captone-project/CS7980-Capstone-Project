"""Layer-grid probes (P XGBoost, R logistic/MLP/XGBoost): selection freeze, resume and single test read."""
import copy
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pytest

from test_prevalence_smoke import tiny_checkpoint
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.stages.probing.checkpoints import CorruptProbeCheckpoint, ProbeStop
from prevalence_guided_rag.stages.probing.grid import classification_metrics, run_grid
from prevalence_guided_rag.stages.stage2_extract import run_extraction


@pytest.fixture
def grid_config(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tiny_checkpoint(checkpoint)
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations"])
        for i in range(60):
            writer.writerow([f"p{i:02}", f"paper{i % 30}", 2000 + i % 30, (i * 7) % 50])
    config = {"dataset": {"path": str(source), "expected_count": 60, "limit": None},
              "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
              "model": {"name_or_path": str(checkpoint), "dtype": "float32", "device_map": "cpu",
                        "adapter": "hf_causal", "attention_backend": "eager"},
              "extraction": {"layers": "all", "batch_size": 1, "max_prompt_tokens": 256, "storage_dtype": "float32",
                             "output": str(tmp_path / "states.h5"), "plan": str(tmp_path / "plan.json")},
              "probe": {"alphas": [1.0], "output": str(tmp_path / "probes")}}
    run_extraction(config, *load_model(config["model"]))
    with h5py.File(tmp_path / "states.h5", "r") as h5:
        ids, splits = h5["sample_ids"].asstr()[:], h5["split"].asstr()[:]
    scored = tmp_path / "scored.tsv.gz"
    with gzip.open(scored, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["paper_id", "split", "R_any", "R_strict"], delimiter="\t")
        writer.writeheader()
        counters = {}
        for pid, split in zip(ids, splits):
            k = counters[split] = counters.get(split, -1) + 1
            writer.writerow({"paper_id": pid, "split": split, "R_any": k % 2, "R_strict": int(k % 3 == 0)})
    return config, tmp_path, scored


def settings(tmp_path, scored, estimator, targets=("R_any", "R_strict"), layers=(0, 2), name=None):
    return {"protocol": "layer_grid_v1", "estimator": estimator, "targets": list(targets), "layers": list(layers),
            "scored": str(scored) if targets != ("prevalence",) else None,
            "output": str(tmp_path / (name or estimator)), "threads": 1}


@pytest.mark.parametrize("estimator", ["logistic_l2", "logistic_none", "mlp", "xgboost"])
def test_r_grid_freezes_selection_then_reads_test_once(grid_config, estimator):
    config, tmp_path, scored = grid_config
    config = {**config, "probe_grid": settings(tmp_path, scored, estimator)}
    report = run_grid(config, ProbeStop())
    assert report["status"] == "selection_frozen" and report["completed_fits"] == report["total_fits"]
    selection = json.loads(Path(tmp_path / estimator / "selection.json").read_text())
    assert selection["test_evaluated"] is False and set(selection["selections"]) == {"R_any", "R_strict"}
    for chosen in selection["selections"].values():
        assert chosen["selected_layer"] in (0, 2) and chosen["test_used_for_selection"] is False
    again = run_grid(config, ProbeStop())
    assert again["fitted_now"] == 0 and again["resumed"] == report["total_fits"]
    summary = run_grid(config, ProbeStop(), evaluate_test=True)
    result = summary["targets"]["R_any"]
    assert 0 <= result["test"]["auroc"]["mean"] <= 1 and len(result["per_seed"]) == (1 if estimator.startswith("logistic") else 3)
    rows = list(csv.DictReader(open(result["predictions_csv"], encoding="utf-8")))
    assert len(rows) == 60 and {r["split"] for r in rows} == {"train", "validation", "test"}
    if estimator == "logistic_l2":
        comparisons = result["comparisons"]
        assert set(comparisons["citations_only_logistic"]) == {"train", "validation", "test"}
        assert "auroc" in comparisons["shuffled_label_control"]["test"]
    if estimator == "logistic_none":
        record = next((tmp_path / estimator / "fits").rglob("complete.json"))
        assert "converged" in json.loads(record.read_text())
    with pytest.raises(ValueError, match="already evaluated"):
        run_grid(config, ProbeStop(), evaluate_test=True)


def test_p_xgboost_regression_and_guards(grid_config):
    config, tmp_path, scored = grid_config
    p = {**config, "probe_grid": settings(tmp_path, scored, "xgboost", targets=("prevalence",), layers=(1,), name="pxgb")}
    report = run_grid(p, ProbeStop())
    assert report["task"] == "regression" and report["total_fits"] == 8 * 3
    summary = run_grid(p, ProbeStop(), evaluate_test=True)
    assert "r2" in summary["targets"]["prevalence"]["test"]
    for bad in ({"estimator": "logistic_l2"}, {"layers": [99]}, {"protocol": "other"}):
        wrong = copy.deepcopy(p)
        wrong["probe_grid"].update(bad, output=str(tmp_path / "bad"))
        with pytest.raises(ValueError):
            run_grid(wrong, ProbeStop())
    changed = copy.deepcopy(p)
    changed["probe_grid"]["layers"] = [0, 1]
    with pytest.raises(CorruptProbeCheckpoint, match="identity changed"):
        run_grid(changed, ProbeStop())


def test_selection_requires_frozen_run_and_labels_must_match(grid_config):
    config, tmp_path, scored = grid_config
    config = {**config, "probe_grid": settings(tmp_path, scored, "logistic_l2", name="fresh")}
    with pytest.raises((ValueError, CorruptProbeCheckpoint)):
        run_grid(config, ProbeStop(), evaluate_test=True)
    short = tmp_path / "short.tsv.gz"
    with gzip.open(scored, "rt") as source, gzip.open(short, "wt") as sink:
        sink.writelines(source.readlines()[:-1])
    config["probe_grid"].update(scored=str(short), output=str(tmp_path / "short"))
    with pytest.raises(ValueError, match="cover exactly"):
        run_grid(config, ProbeStop())


def test_classification_metrics():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["auroc"] == 1.0 and m["positives"] == 2
    with pytest.raises(ValueError):
        classification_metrics([1, 1], [0.5, 0.6])


def write_t_scores(tmp_path, h5_path):
    """Synthetic Plan 3 table: logit_T_main plus the columns t_eval reads."""
    with h5py.File(h5_path, "r") as h5:
        ids, splits, cites = h5["sample_ids"].asstr()[:], h5["split"].asstr()[:], h5["citation_count"][:]
    path = tmp_path / "t_scores.tsv.gz"
    rng = np.random.default_rng(3)
    fields = ["paper_id", "split", "citation_count", "citation_bin", "R_any", "R_strict"] + [
        f"{c}_{v}" for v in ("main", "para1", "para2") for c in ("T", "logit_T", "mass", "top")]
    counters = {}
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        for pid, split, c in zip(ids, splits, cites):
            k = counters[split] = counters.get(split, -1) + 1
            row = {"paper_id": pid, "split": split, "citation_count": int(c), "citation_bin": "0-2" if c < 25 else "3-4",
                   "R_any": k % 2, "R_strict": int(k % 3 == 0)}
            for v in ("main", "para1", "para2"):
                t = float(np.clip(rng.uniform(), 0.01, 0.99))
                row.update({f"T_{v}": t, f"logit_T_{v}": float(np.log(t / (1 - t))), f"mass_{v}": 0.9, f"top_{v}": "Yes"})
            writer.writerow(row)
    return path


@pytest.mark.parametrize("estimator", ["ridge", "ols", "mlp", "xgboost"])
def test_t_probe_regression_grid(grid_config, estimator):
    config, tmp_path, _ = grid_config
    t_scores = write_t_scores(tmp_path, config["extraction"]["output"])
    config = {**config, "probe_grid": settings(tmp_path, t_scores, estimator, targets=("T",), name=f"t_{estimator}")}
    report = run_grid(config, ProbeStop())
    assert report["task"] == "regression" and report["completed_fits"] == report["total_fits"]
    summary = run_grid(config, ProbeStop(), evaluate_test=True)
    result = summary["targets"]["T"]
    assert summary["task"] == "regression" and "r2" in result["test"] and "spearman" in result["test"]
    rows = list(csv.DictReader(open(result["predictions_csv"], encoding="utf-8")))
    assert len(rows) == 60 and "comparisons" not in result
    if estimator == "ridge":
        selection = json.loads((tmp_path / "t_ridge/selection.json").read_text())
        assert len(selection["selections"]["T"]["candidate_table"]) == 2 * 7


def test_ridge_ols_only_for_t(grid_config):
    config, tmp_path, scored = grid_config
    with pytest.raises(ValueError, match="only for the T target"):
        run_grid({**config, "probe_grid": settings(tmp_path, scored, "ridge")}, ProbeStop())
    with pytest.raises(ValueError, match="T targets need"):
        run_grid({**config, "probe_grid": settings(tmp_path, scored, "logistic_l2", targets=("T",))}, ProbeStop())


def test_shuffle_null_resumes_and_summarizes(grid_config):
    from prevalence_guided_rag.stages.probing.shuffle_null import run_shuffle_null
    from prevalence_guided_rag.stages.stage2_extract import StopRequest
    config, tmp_path, scored = grid_config
    run = tmp_path / "r_l2"
    grid = {**settings(tmp_path, scored, "logistic_l2"), "output": str(run / "grid")}
    c = {**config, "probe_grid": grid}
    run_grid(c, ProbeStop())
    run_grid(c, ProbeStop(), evaluate_test=True)
    (run / "config.json").write_text(json.dumps(c))
    config["shuffle_null"] = {"protocol": "shuffle_null_v1", "r_run": str(run), "n_permutations": 5, "threads": 1,
                              "output": str(tmp_path / "null")}

    class StopAfterThree(StopRequest):
        calls = 0
        @property
        def requested(self):
            self.calls += 1
            return self.calls > 3
        @requested.setter
        def requested(self, value):
            pass

    assert run_shuffle_null(config, StopAfterThree())["status"] == "safe_stopped"
    result = run_shuffle_null(config, StopRequest())
    assert set(result["targets"]) == {"R_any", "R_strict"}
    entry = result["targets"]["R_any"]
    assert entry["test"]["ci95"][0] <= entry["test"]["mean"] <= entry["test"]["ci95"][1] and 0 < entry["p_value_test"] <= 1
    lines = (tmp_path / "null/null.jsonl").read_text().splitlines()
    assert len(lines) == 10 and len({(json.loads(l)["target"], json.loads(l)["permutation"]) for l in lines}) == 10
