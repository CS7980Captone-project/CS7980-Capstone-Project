"""STEP 08: training-set × evaluation-set 2×2 matrices for P, R and T (papers ↔ PopQA).

Cells per family and method:
  papers → papers  : the paper probe's saved test predictions (paper test, 1,367).
  papers → PopQA   : the saved frozen-transfer predictions restricted to the PopQA test split;
                     the all-row value (14,267) is reported next to the matrix, never inside it.
  PopQA → PopQA    : the PopQA probe's saved test predictions.
  PopQA → papers   : the frozen PopQA probe, restored and first checked to reproduce its saved
                     PopQA test predictions exactly, applied to the paper test states.
Each domain is scored against its own target: P by Spearman with its own popularity (citations
and page views are never put on one scale), R by AUROC/AUPRC with its own correctness label, T by
Spearman with its own logit(T_main) and AUROC with its own correctness label.
"""
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr

from ..pr_report import auprc, auroc, bootstrap, write_csv
from .probing.checkpoints import read_json
from .stage11_popqa import sha256

PROTOCOL = "cross_eval_2x2_v1"
KEYS = {"protocol", "popqa_split_run", "popqa_states", "paper_scored", "paper_t_scores", "transfer_predictions",
        "t_transfer_predictions", "entries", "output"}
POPQA_TARGET = {"P": "prevalence_popqa", "R": "correct", "T": "T_popqa"}
PAPER_GRID_TARGET = {"P": "prevalence", "R": "R_any", "T": "T"}
B = 1000


def read_tsv(path):
    csv.field_size_limit(1 << 30)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def read_csv(path):
    with open(path, encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def spearman_ci(x, y, seed=0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        i = rng.integers(0, len(x), len(x))
        vals.append(spearmanr(x[i], y[i]).statistic)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def cell(family, score, domain):
    """Metrics of one score vector against one domain's targets (same row order)."""
    out = {"n": int(len(score))}
    if family == "P":
        out["spearman_vs_popularity"] = float(spearmanr(score, domain["popularity"]).statistic)
        out["spearman_ci95"] = spearman_ci(score, domain["popularity"])
    if family == "T":
        out["spearman_vs_logit_T"] = float(spearmanr(score, domain["logit_T"]).statistic)
        out["spearman_ci95"] = spearman_ci(score, domain["logit_T"])
    if family in ("R", "T"):
        for name, y in domain["labels"].items():
            b = bootstrap(y, score, domain["popularity"], b=B, seed=0)
            out[f"auroc_{name}"] = auroc(y, score)
            out[f"auroc_{name}_ci95"] = b["auroc_ci95"]
            out[f"auprc_{name}"] = auprc(y, score)
            out[f"positives_{name}"] = int(y.sum())
    return out


def paper_test_predictions(entry, test_ids):
    """Saved paper-probe test predictions, aligned to test_ids (engine runs or grid runs)."""
    run = Path(entry["paper_run"])
    grid = run / "grid/summary.json"
    if grid.exists():
        rows = {r["paper_id"]: float(r["score_mean"]) for r in read_csv(run / f"grid/predictions_{PAPER_GRID_TARGET[entry['family']]}.csv") if r["split"] == "test"}
    else:
        summary = read_json(run / "probes/summary.json")
        layer = summary["selected_layer"]
        files = sorted((run / "probes/evaluation").glob("seed_*.csv")) or [run / f"probes/evaluation/layer_{layer}.csv"]
        acc = {}
        for f in files:
            for r in read_csv(f):
                if r["split"] == "test" and int(r["layer_index"]) == layer:
                    acc.setdefault(r["sample_id"], []).append(float(r["prediction"]))
        rows = {k: float(np.mean(v)) for k, v in acc.items()}
    if sorted(rows) != sorted(test_ids):
        raise ValueError(f"Paper test predictions do not cover the paper test set: {run}")
    return np.array([rows[i] for i in test_ids])


def run_cross_eval(config):
    from .stage12_popqa_transfer import grid_predictor
    s = config["cross_eval"]
    if not isinstance(s, dict) or set(s) != KEYS or s["protocol"] != PROTOCOL:
        raise ValueError(f"cross_eval needs exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    out = Path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "cross_eval_summary.json").exists():
        raise ValueError("Cross evaluation already run here; use a new run")
    # PopQA domain (test split and all rows).
    split_run = Path(s["popqa_split_run"])
    targets = {r["id"]: r for r in read_tsv(split_run / "popqa_targets.tsv.gz")}
    pq_test = sorted(i for i, r in targets.items() if r["split"] == "test")
    pq_all = sorted(targets)

    def popqa_domain(ids):
        return {"popularity": np.array([float(targets[i]["log1p_s_pop"]) for i in ids]),
                "logit_T": np.array([float(targets[i]["logit_T_main"]) for i in ids]),
                "labels": {"correct": np.array([int(targets[i]["correct"]) for i in ids])}}

    # Paper domain (test split).
    scored = {r["paper_id"]: r for r in read_tsv(s["paper_scored"])}
    paper_t = {r["paper_id"]: r for r in read_tsv(s["paper_t_scores"])}
    paper_test = sorted(i for i, r in scored.items() if r["split"] == "test")
    paper = {"popularity": np.log1p(np.array([float(scored[i]["citation_count"]) for i in paper_test])),
             "logit_T": np.array([float(paper_t[i]["logit_T_main"]) for i in paper_test]),
             "labels": {"R_any": np.array([int(scored[i]["R_any"]) for i in paper_test]),
                        "R_strict": np.array([int(scored[i]["R_strict"]) for i in paper_test])}}
    transfer = {r["id"]: r for r in read_csv(s["transfer_predictions"])}
    t_transfer = {r["id"]: r for r in read_csv(s["t_transfer_predictions"])}
    results = []
    with h5py.File(config["extraction"]["output"], "r") as paper_h5, h5py.File(s["popqa_states"], "r") as pq_h5:
        paper_ids = paper_h5["sample_ids"].asstr()[:].tolist()
        paper_rows = np.array([paper_ids.index(i) for i in paper_test])
        pq_ids = pq_h5["ids"].asstr()[:].tolist()
        pq_rows = np.array([pq_ids.index(i) for i in pq_test])
        for e in s["entries"]:
            fam, method = e["family"], e["method"]
            task = "classification" if fam == "R" else "regression"
            # papers → papers
            pp = cell(fam, paper_test_predictions(e, paper_test), paper)
            # papers → PopQA (test subset in the matrix; all rows reported beside it)
            src = t_transfer if fam == "T" else transfer
            col = lambda ids: np.array([float(src[i][e["paper_column"]]) for i in ids])
            pq_sub, pq_full = cell(fam, col(pq_test), popqa_domain(pq_test)), cell(fam, col(pq_all), popqa_domain(pq_all))
            # PopQA → PopQA (saved test predictions)
            run = Path(e["popqa_run"])
            target = POPQA_TARGET[fam]
            saved = {r["paper_id"]: float(r["score_mean"]) for r in read_csv(run / f"grid/predictions_{target}.csv") if r["split"] == "test"}
            if sorted(saved) != pq_test:
                raise ValueError(f"PopQA probe test predictions do not match the frozen PopQA test split: {run}")
            saved_score = np.array([saved[i] for i in pq_test])
            qq = cell(fam, saved_score, popqa_domain(pq_test))
            # PopQA → papers: restore, reproduce the saved PopQA test predictions, then read paper test
            layer, predict = grid_predictor(run, target, task, method)
            again = predict(np.asarray(pq_h5["hidden_states"][np.sort(pq_rows), layer, :], np.float64))
            order = np.argsort(pq_rows)
            restored = np.empty_like(again)
            restored[order] = again
            if not np.allclose(restored, saved_score, rtol=1e-5, atol=1e-6):
                raise ValueError(f"Restored PopQA probe does not reproduce its saved test predictions: {run}")
            sort = np.argsort(paper_rows)
            raw = predict(np.asarray(paper_h5["hidden_states"][paper_rows[sort], layer, :], np.float64))
            qp_score = np.empty_like(raw)
            qp_score[sort] = raw
            qp = cell(fam, qp_score, paper)
            results.append({"family": fam, "method": method, "popqa_layer": layer, "paper_column": e["paper_column"],
                            "matrix": {"papers→papers": pp, "papers→popqa_test": pq_sub, "popqa→popqa_test": qq, "popqa→papers": qp},
                            "papers→popqa_all_rows (beside the matrix)": pq_full})
    flat = []
    for r in results:
        for name, c in list(r["matrix"].items()) + [("papers→popqa_all_rows", r["papers→popqa_all_rows (beside the matrix)"])]:
            for k, v in c.items():
                if not isinstance(v, list):
                    flat.append({"family": r["family"], "method": r["method"], "cell": name, "metric": k, "value": v})
    write_csv(out / "cross_eval_cells.csv", flat)
    summary = {"status": "completed", "protocol": PROTOCOL, "entries": results, "n_paper_test": len(paper_test),
               "n_popqa_test": len(pq_test), "n_popqa_all": len(pq_all),
               "inputs": {"popqa_split_sha256": sha256(split_run / "popqa_split.json"), "popqa_targets_sha256": sha256(split_run / "popqa_targets.tsv.gz"),
                          "transfer_predictions_sha256": sha256(s["transfer_predictions"]), "t_transfer_predictions_sha256": sha256(s["t_transfer_predictions"])},
               "note": "Matrix cells use each domain's fixed test split; the papers→PopQA all-row value is reported beside the matrix only. "
                       "Paper test and PopQA were viewed before; no reselection on any test."}
    (out / "cross_eval_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
