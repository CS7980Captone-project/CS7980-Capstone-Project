"""Plan 3 Steps 3 and 5: T as a direct predictor of correctness, and P/R/T direction cosines.

Reads only small frozen outputs (t_scores.tsv.gz, grid prediction CSVs, selections and saved
linear parameters); numpy/scipy only, so it runs in the report env. Main result is fixed in
advance: T_main vs R_any on the test split; para1/para2 and R_strict are supplementary.
"""
import csv
import gzip
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..pr_report import BINS, auprc, auroc, bootstrap, read_json, sha, write_csv

PROTOCOL = "t_eval_v1"
KEYS = {"protocol", "t_scores", "r_probes", "t_probes", "p_ridge", "cosine_layers", "output"}
MAIN_R = "logistic_l2"
B = 1000


def read_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def test_scores(path, ids):
    with open(path, encoding="utf-8", newline="") as source:
        rows = {r["paper_id"]: r for r in csv.DictReader(source) if r["split"] == "test"}
    if sorted(rows) != sorted(ids):
        raise ValueError(f"Prediction file does not cover the test papers: {path}")
    return np.array([float(rows[p]["score_mean"]) for p in ids])


def calibration(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    which = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, bins - 1)
    rows, ece = [], 0.0
    for k in range(bins):
        m = which == k
        if m.any():
            rows.append({"bin": k, "low": float(edges[k]), "high": float(edges[k + 1]), "n": int(m.sum()),
                         "mean_T": float(p[m].mean()), "accuracy": float(y[m].mean())})
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(ece), rows


def within_bin(y, s, bins):
    out = {}
    for b in BINS:
        m = bins == b
        out[b] = {"n": int(m.sum()), "positives": int(y[m].sum()),
                  "auroc": auroc(y[m], s[m]) if m.any() and 0 < y[m].sum() < m.sum() else None}
    return out


def best_candidate(grid_dir, target, layer, key):
    table = read_json(Path(grid_dir) / "selection.json")["selections"][target]["candidate_table"]
    rows = [r for r in table if r["layer"] == layer]
    if not rows:
        raise ValueError(f"No fits at layer {layer} for {target} in {grid_dir}")
    return max(rows, key=lambda r: r["validation"][key])["candidate"]


def coefficient(path):
    with np.load(path, allow_pickle=False) as p:
        return np.asarray(p["coefficient"], np.float64).ravel()


def directions(s, layer):
    """Standardized-space weight vectors at one layer; each uses its best validation setting there."""
    r_grid, t_grid = Path(s["r_probes"][MAIN_R]) / "grid", Path(s["t_probes"]["ridge"]) / "grid"
    r_c = best_candidate(r_grid, "R_any", layer, "auroc")
    t_c = best_candidate(t_grid, "T", layer, "r2")
    return {"P": coefficient(Path(s["p_ridge"]) / f"probes/layer_{layer}.npz"),
            "R": coefficient(r_grid / f"fits/R_any/layer_{layer}/{r_c}/seed_0/parameters.npz"),
            "T": coefficient(t_grid / f"fits/T/layer_{layer}/{t_c}/seed_0/parameters.npz")}, {"R": r_c, "T": t_c}


def paired(y, score, other):
    """Paired bootstrap on the same resampled rows; diff_ci95 is AUROC(score) - AUROC(other)."""
    r = bootstrap(y, score, other, b=B)
    return {"auroc_ci95": r["auroc_ci95"], "diff_ci95": r["diff_vs_citations_ci95"], "resamples": r["resamples"], "seed": r["seed"]}


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def run_t_eval(config):
    s = config["t_eval"]
    if not isinstance(s, dict) or set(s) != KEYS or s["protocol"] != PROTOCOL:
        raise ValueError(f"t_eval needs exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    out = Path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "t_eval_summary.json").exists():
        raise ValueError("T evaluation was already run for this output")
    rows = [r for r in read_tsv(s["t_scores"]) if r["split"] == "test"]
    ids = [r["paper_id"] for r in rows]
    bins = np.array([r["citation_bin"] for r in rows])
    citations = np.log1p(np.array([float(r["citation_count"]) for r in rows]))
    variants = [k[2:] for k in rows[0] if k.startswith("T_")]
    T = {v: np.array([float(r[f"T_{v}"]) for r in rows]) for v in variants}
    r_scores = {}
    for est, run in s["r_probes"].items():
        summary = read_json(Path(run) / "grid/summary.json")
        if summary["status"] != "completed":
            raise ValueError(f"R probe {est} has no frozen test evaluation")
        r_scores[est] = {label: test_scores(v["predictions_csv"], ids) for label, v in summary["targets"].items()}
    result = {"status": "completed", "protocol": PROTOCOL, "n_test": len(rows), "main": {"T": "T_main", "label": "R_any", "r_probe": MAIN_R},
              "inputs": {"t_scores": s["t_scores"], "t_scores_sha256": sha(s["t_scores"])}, "labels": {}}
    bin_rows, sens_rows = [], []
    for label in ("R_any", "R_strict"):
        y = np.array([int(r[label]) for r in rows])
        t = T["main"]
        ece, calib = calibration(y, t)
        entry = {"positives": int(y.sum()), "T_main": {"auroc": auroc(y, t), "auprc": auprc(y, t), "ece": ece,
                                                        "spearman_vs_log_citations": float(spearmanr(t, citations).statistic),
                                                        "bootstrap_vs_citations": paired(y, t, citations)},
                 "citations_only": {"auroc": auroc(y, citations), "auprc": auprc(y, citations)},
                 "calibration": calib, "r_probes": {}, "within_bin": {"T_main": within_bin(y, t, bins)}}
        for est, by_label in r_scores.items():
            r = by_label[label]
            entry["r_probes"][est] = {"auroc": auroc(y, r), "auprc": auprc(y, r), "bootstrap_vs_T_main": paired(y, r, t)}
            entry["within_bin"][est] = within_bin(y, r, bins)
        for name, values in entry["within_bin"].items():
            bin_rows += [{"label": label, "score": name, "citation_bin": b, **v} for b, v in values.items()]
        for v in variants:
            sens_rows.append({"label": label, "variant": v, "auroc": auroc(y, T[v]), "auprc": auprc(y, T[v]),
                              "main": v == "main"})
        result["labels"][label] = entry
    result["variant_sensitivity"] = sens_rows
    y_any = np.array([int(r["R_any"]) for r in rows])
    t_probes = {}
    for est, run in s["t_probes"].items():
        summary = read_json(Path(run) / "grid/summary.json")
        if summary["status"] != "completed":
            raise ValueError(f"T probe {est} has no frozen test evaluation")
        target = summary["targets"]["T"]
        score = test_scores(target["predictions_csv"], ids)
        t_probes[est] = {"layer": target["selected_layer"], "candidate": target["selected_candidate"],
                         "test_r2": target["test"]["r2"], "test_spearman": target["test"].get("spearman"),
                         "auroc_vs_R_any": auroc(y_any, score), "auprc_vs_R_any": auprc(y_any, score)}
    result["t_probes"] = t_probes
    layers = list(dict.fromkeys(s["cosine_layers"] + [
        read_json(Path(s["r_probes"][MAIN_R]) / "grid/selection.json")["selections"]["R_any"]["selected_layer"],
        read_json(Path(s["t_probes"]["ridge"]) / "grid/selection.json")["selections"]["T"]["selected_layer"]]))
    cos_rows = []
    for layer in layers:
        w, chosen = directions(s, layer)
        d = len(w["P"])
        null = float(1.96 / np.sqrt(d))  # 95% band of the cosine between two random directions in d dims
        cos_rows += [{"layer": layer, "pair": f"{a}~{b}", "cosine": cosine(w[a], w[b]), "null_95": null,
                      "R_candidate": chosen["R"], "T_candidate": chosen["T"]}
                     for a, b in (("P", "R"), ("P", "T"), ("R", "T"))]
    result["cosines"] = cos_rows
    write_csv(out / "within_bin_auroc.csv", bin_rows)
    write_csv(out / "variant_sensitivity.csv", sens_rows)
    write_csv(out / "cosines.csv", cos_rows)
    write_csv(out / "calibration_T_main_R_any.csv", result["labels"]["R_any"]["calibration"])
    (out / "t_eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
