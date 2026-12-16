"""Structured P/R probe report (Steps 8-10): Markdown + PNG figures + CSV tables.

Reads only small frozen outputs (summaries, selections, per-layer records, prediction CSVs,
scored.tsv.gz). Runs in the report env (numpy, scipy, matplotlib); no sklearn/h5py/torch.
"""
import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

# The release sample bins, as stage8_score.BIN_ORDER (copied: the report env lacks the matcher deps).
BINS = ["0-2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", "257-512", "513-1024",
        "1025-2048", "2049-4096", "4097+"]
NAMES = {"logistic_l2": "L2 logistic", "logistic_none": "Unregularized logistic", "mlp": "MLP", "xgboost": "XGBoost"}
COLORS = {"logistic_l2": "#2f6fdf", "logistic_none": "#9aa3ad", "mlp": "#1a9e6b", "xgboost": "#d9822b",
          "Ridge": "#2f6fdf", "OLS": "#9aa3ad", "MLP": "#1a9e6b", "XGBoost": "#d9822b", "citations": "#c4372b"}


def auroc(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    n1, n0 = y.sum(), len(y) - y.sum()
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(s)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def auprc(y, s):
    """Average precision with tied scores grouped as one threshold (as sklearn)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    precision, recall = tp / (last + 1), tp / max(y.sum(), 1)
    return float(np.sum(np.diff(np.r_[0, recall]) * precision))


def roc_curve(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp, fp = np.cumsum(y)[last], (last + 1) - np.cumsum(y)[last]
    return np.r_[0, fp / max(len(y) - y.sum(), 1)], np.r_[0, tp / max(y.sum(), 1)]


def pr_curve(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    order = np.argsort(-s, kind="mergesort")
    y, s = y[order], s[order]
    last = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(y)[last]
    return tp / max(y.sum(), 1), tp / (last + 1)


def bootstrap(y, scores, baseline, b=2000, seed=0):
    rng = np.random.default_rng(seed)
    y, scores, baseline = map(np.asarray, (y, scores, baseline))
    values, diffs = [], []
    for _ in range(b):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        a, c = auroc(y[i], scores[i]), auroc(y[i], baseline[i])
        values.append(a)
        diffs.append(a - c)
    q = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"auroc_ci95": q(values), "diff_vs_citations_ci95": q(diffs), "resamples": len(values), "seed": seed}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_scored(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return {r["paper_id"]: r for r in csv.DictReader(source, delimiter="\t")}


def read_predictions(path):
    with open(path, encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def layer_curve(run, metric):
    """Best candidate per layer from a frozen Step 5-7 run's committed layer records."""
    points = []
    for path in sorted(Path(run, "probes/checkpoints").glob("layer_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        record = read_json(path)
        points.append((record["layer_index"], record["validation"][metric]))
    return points


def grid_curve(selection, metric):
    best = {}
    for row in selection["candidate_table"]:
        value = row["validation"][metric]
        if row["layer"] not in best or value > best[row["layer"]]:
            best[row["layer"]] = value
    return sorted(best.items())


def fig(plt, path):
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def build(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(args.output)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Report directory is not empty: {out}")
    (out / "figures").mkdir(parents=True)
    (out / "tables").mkdir()
    scored_summary = read_json(args.scored_summary)
    scored = read_scored(scored_summary["scored_tsv"])
    inputs = {"scored_summary": args.scored_summary, "scored_tsv": scored_summary["scored_tsv"]}
    main = scored_summary["label_rule"]["main_label"]
    labels = [main] + scored_summary["label_rule"]["supplementary_labels"]

    # 1. Answer quality by citation bin.
    by_bin = scored_summary["by_citation_bin"]
    rows = [{"citation_bin": b, "n": by_bin[b]["n"], **{k: round(by_bin[b][k], 4) for k in ("R_any", "R_strict", "recall", "hr2", "first_author_ok", "empty_answer")}}
            for b in BINS]
    write_csv(out / "tables/answer_quality_by_bin.csv", rows)
    plt.figure(figsize=(7, 3.6))
    x = np.arange(len(BINS))
    for k, color in (("R_any", "#2f6fdf"), ("recall", "#1a9e6b"), ("R_strict", "#d9822b")):
        plt.plot(x, [by_bin[b][k] for b in BINS], marker="o", label=k, color=color)
    plt.xticks(x, BINS, rotation=45, ha="right")
    plt.xlabel("citation bin")
    plt.ylabel("rate")
    plt.title("Qwen3-32B answer quality by citation bin")
    plt.legend()
    plt.grid(alpha=.3)
    fig(plt, out / "figures/01_answer_quality_by_bin.png")

    # 2. P probes: per-layer validation R2 and test table.
    p_rows = [r for r in csv.DictReader(open(args.p_comparison, encoding="utf-8"))]
    inputs["p_comparison"] = args.p_comparison
    xgb_p_sel = read_json(Path(args.p_xgb) / "grid/selection.json")["selections"]["prevalence"]
    xgb_p = read_json(Path(args.p_xgb) / "grid/summary.json")["targets"]["prevalence"]
    inputs["p_xgb"] = args.p_xgb
    p_table = []
    for r in p_rows:
        if r["split"] in ("validation", "test") and not r["seed"]:
            p_table.append({"model": r["estimator"], "split": r["split"], "layer": r["layer"], "r2": float(r["r2"]),
                            "r2_sd": float(r["r2_sd"]) if r["r2_sd"] else "", "spearman": float(r["rho"])})
    for split in ("validation", "test"):
        p_table.append({"model": "XGBoost", "split": split, "layer": xgb_p["selected_layer"],
                        "r2": xgb_p[split]["r2"]["mean"], "r2_sd": xgb_p[split]["r2"]["sd"],
                        "spearman": xgb_p[split]["spearman"]["mean"]})
    write_csv(out / "tables/p_probe_comparison.csv", p_table)
    plt.figure(figsize=(7, 3.6))
    for name, run in (("Ridge", args.ridge_run), ("MLP", args.mlp_run)):
        pts = layer_curve(run, "r2")
        plt.plot([p[0] for p in pts], [p[1] for p in pts], label=name, color=COLORS[name])
    pts = grid_curve(xgb_p_sel, "r2")
    plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-", label="XGBoost (5 layers)", color=COLORS["XGBoost"])
    plt.ylim(0, None)
    plt.xlabel("layer")
    plt.ylabel("validation R²")
    plt.title("P probe: validation R² by layer (OLS omitted, negative)")
    plt.legend()
    plt.grid(alpha=.3)
    fig(plt, out / "figures/02_p_validation_by_layer.png")

    # 3. R probes per label.
    r_runs = dict(item.split("=", 1) for item in args.r_run)
    inputs.update({f"r_{k}": v for k, v in r_runs.items()})
    results, test_rows, layer_rows, bin_rows, calib_rows = {}, [], [], [], []
    for label in labels:
        results[label] = {}
        plt.figure(figsize=(7, 3.6))
        for est, run in r_runs.items():
            sel = read_json(Path(run) / "grid/selection.json")["selections"][label]
            summ = read_json(Path(run) / "grid/summary.json")["targets"][label]
            preds = read_predictions(summ["predictions_csv"])
            if sha(summ["predictions_csv"]) != summ["predictions_sha256"]:
                raise ValueError("Prediction file changed after evaluation")
            test = [p for p in preds if p["split"] == "test"]
            y = np.array([int(float(p["y"])) for p in test])
            s = np.array([float(p["score_mean"]) for p in test])
            cites = np.array([float(scored[p["paper_id"]]["citation_count"]) for p in test])
            if not np.isclose(auroc(y, s), summ["test"]["auroc"]["mean"], atol=0.02) and est != "mlp" and est != "xgboost":
                raise ValueError(f"Recomputed AUROC disagrees: {label} {est}")
            boot = bootstrap(y, s, cites)
            results[label][est] = {"summary": summ, "selection": sel, "y": y, "score": s, "citations": cites, "test": test, "boot": boot}
            pts = grid_curve(sel, "auroc")
            plt.plot([p[0] for p in pts], [p[1] for p in pts], "o-" if len(pts) < 10 else "-", label=NAMES[est], color=COLORS[est])
            for layer, value in pts:
                layer_rows.append({"label": label, "model": NAMES[est], "layer": layer, "validation_auroc": round(value, 4)})
            test_rows.append({"label": label, "model": NAMES[est], "layer": sel["selected_layer"], "candidate": sel["selected_candidate"],
                              "validation_auroc": round(sel["validation"]["auroc"], 4),
                              "test_auroc_mean": round(summ["test"]["auroc"]["mean"], 4), "test_auroc_seed_sd": round(summ["test"]["auroc"]["sd"], 4),
                              "test_auroc_ci95_low": round(boot["auroc_ci95"][0], 4), "test_auroc_ci95_high": round(boot["auroc_ci95"][1], 4),
                              "test_auprc": round(summ["test"]["auprc"]["mean"], 4), "test_log_loss": round(summ["test"]["log_loss"]["mean"], 4),
                              "minus_citations_ci95_low": round(boot["diff_vs_citations_ci95"][0], 4),
                              "minus_citations_ci95_high": round(boot["diff_vs_citations_ci95"][1], 4)})
        l2 = results[label]["logistic_l2"]
        comp = l2["summary"]["comparisons"]
        plt.axhline(comp["citations_only_logistic"]["validation"]["auroc"], color=COLORS["citations"], ls="--", label="citations only")
        plt.xlabel("layer")
        plt.ylabel("validation AUROC")
        plt.title(f"R probe ({label}): validation AUROC by layer")
        plt.legend(fontsize=8)
        plt.grid(alpha=.3)
        fig(plt, out / f"figures/03_r_validation_by_layer_{label}.png")
        test_rows.append({"label": label, "model": "Citations only (baseline)", "layer": "", "candidate": "",
                          "validation_auroc": round(comp["citations_only_logistic"]["validation"]["auroc"], 4),
                          "test_auroc_mean": round(comp["citations_only_logistic"]["test"]["auroc"], 4), "test_auroc_seed_sd": "",
                          "test_auroc_ci95_low": "", "test_auroc_ci95_high": "",
                          "test_auprc": round(comp["citations_only_logistic"]["test"]["auprc"], 4),
                          "test_log_loss": round(comp["citations_only_logistic"]["test"]["log_loss"], 4),
                          "minus_citations_ci95_low": "", "minus_citations_ci95_high": ""})
        test_rows.append({"label": label, "model": "Shuffled-label control", "layer": l2["selection"]["selected_layer"], "candidate": l2["selection"]["selected_candidate"],
                          "validation_auroc": round(comp["shuffled_label_control"]["validation"]["auroc"], 4),
                          "test_auroc_mean": round(comp["shuffled_label_control"]["test"]["auroc"], 4), "test_auroc_seed_sd": "",
                          "test_auroc_ci95_low": "", "test_auroc_ci95_high": "",
                          "test_auprc": round(comp["shuffled_label_control"]["test"]["auprc"], 4),
                          "test_log_loss": round(comp["shuffled_label_control"]["test"]["log_loss"], 4),
                          "minus_citations_ci95_low": "", "minus_citations_ci95_high": ""})
        # ROC / PR for the main linear probe vs citations.
        fpr, tpr = roc_curve(l2["y"], l2["score"])
        cfpr, ctpr = roc_curve(l2["y"], l2["citations"])
        rec, prec = pr_curve(l2["y"], l2["score"])
        crec, cprec = pr_curve(l2["y"], l2["citations"])
        _, axes = plt.subplots(1, 2, figsize=(8, 3.6))
        axes[0].plot(fpr, tpr, color=COLORS["logistic_l2"], label=f"L2 logistic ({auroc(l2['y'], l2['score']):.3f})")
        axes[0].plot(cfpr, ctpr, color=COLORS["citations"], ls="--", label=f"citations ({auroc(l2['y'], l2['citations']):.3f})")
        axes[0].plot([0, 1], [0, 1], color="#bbb", lw=.8)
        axes[0].set(xlabel="false positive rate", ylabel="true positive rate", title=f"ROC, test ({label})")
        axes[1].plot(rec, prec, color=COLORS["logistic_l2"], label=f"L2 logistic ({auprc(l2['y'], l2['score']):.3f})")
        axes[1].plot(crec, cprec, color=COLORS["citations"], ls="--", label=f"citations ({auprc(l2['y'], l2['citations']):.3f})")
        axes[1].axhline(l2["y"].mean(), color="#bbb", lw=.8)
        axes[1].set(xlabel="recall", ylabel="precision", title=f"Precision-recall, test ({label})")
        for a in axes:
            a.legend(fontsize=8)
            a.grid(alpha=.3)
        fig(plt, out / f"figures/04_roc_pr_{label}.png")
        # Within-bin AUROC (test).
        bins = np.array([scored[p["paper_id"]]["citation_bin"] for p in l2["test"]])
        plt.figure(figsize=(7, 3.6))
        for est, r in results[label].items():
            values = []
            for b in BINS:
                m = bins == b
                value = auroc(r["y"][m], r["score"][m]) if m.sum() else float("nan")
                values.append(value)
                bin_rows.append({"label": label, "model": NAMES[est], "citation_bin": b, "n": int(m.sum()),
                                 "positives": int(r["y"][m].sum()), "auroc": round(value, 4) if np.isfinite(value) else ""})
            plt.plot(np.arange(len(BINS)), values, "o-", label=NAMES[est], color=COLORS[est])
        cite_values = [auroc(l2["y"][bins == b], l2["citations"][bins == b]) for b in BINS]
        for b, v in zip(BINS, cite_values):
            m = bins == b
            bin_rows.append({"label": label, "model": "Citations only (baseline)", "citation_bin": b, "n": int(m.sum()),
                             "positives": int(l2["y"][m].sum()), "auroc": round(v, 4) if np.isfinite(v) else ""})
        plt.plot(np.arange(len(BINS)), cite_values, "s--", label="citations", color=COLORS["citations"])
        plt.axhline(.5, color="#bbb", lw=.8)
        plt.xticks(np.arange(len(BINS)), BINS, rotation=45, ha="right")
        plt.xlabel("citation bin")
        plt.ylabel("test AUROC within bin")
        plt.title(f"Does the probe rank answers inside a citation bin? ({label})")
        plt.legend(fontsize=8)
        plt.grid(alpha=.3)
        fig(plt, out / f"figures/05_within_bin_auroc_{label}.png")
        # Calibration of the main linear probe.
        edges = np.quantile(l2["score"], np.linspace(0, 1, 11))
        which = np.clip(np.searchsorted(edges, l2["score"], side="right") - 1, 0, 9)
        plt.figure(figsize=(4.2, 4))
        mean_p, frac = [], []
        for k in range(10):
            m = which == k
            if m.any():
                mean_p.append(l2["score"][m].mean())
                frac.append(l2["y"][m].mean())
                calib_rows.append({"label": label, "decile": k + 1, "n": int(m.sum()), "mean_predicted": round(mean_p[-1], 4),
                                   "observed_rate": round(frac[-1], 4)})
        plt.plot([0, max(mean_p + frac)], [0, max(mean_p + frac)], color="#bbb", lw=.8)
        plt.plot(mean_p, frac, "o-", color=COLORS["logistic_l2"])
        plt.xlabel("mean predicted probability")
        plt.ylabel("observed rate")
        plt.title(f"Calibration, test deciles ({label})")
        plt.grid(alpha=.3)
        fig(plt, out / f"figures/06_calibration_{label}.png")
        # Test AUROC with CIs.
        plt.figure(figsize=(7, 3.4))
        names = list(results[label])
        means = [results[label][e]["summary"]["test"]["auroc"]["mean"] for e in names]
        lows = [m - results[label][e]["boot"]["auroc_ci95"][0] for m, e in zip(means, names)]
        highs = [results[label][e]["boot"]["auroc_ci95"][1] - m for m, e in zip(means, names)]
        plt.bar(range(len(names)), means, yerr=[lows, highs], color=[COLORS[e] for e in names], capsize=4)
        plt.axhline(comp["citations_only_logistic"]["test"]["auroc"], color=COLORS["citations"], ls="--", label="citations only")
        plt.axhline(comp["shuffled_label_control"]["test"]["auroc"], color="#666", ls=":", label="shuffled labels")
        plt.xticks(range(len(names)), [NAMES[e] for e in names])
        plt.ylim(.4, 1)
        plt.ylabel("test AUROC (95% bootstrap CI)")
        plt.title(f"R probes on test ({label})")
        plt.legend(fontsize=8)
        fig(plt, out / f"figures/07_test_auroc_{label}.png")
    write_csv(out / "tables/r_probe_test.csv", test_rows)
    write_csv(out / "tables/r_validation_by_layer.csv", layer_rows)
    write_csv(out / "tables/r_within_bin_auroc.csv", bin_rows)
    write_csv(out / "tables/r_calibration.csv", calib_rows)
    data = {"main_label": main, "labels": labels, "scored_summary": scored_summary, "p_table": p_table, "test_rows": test_rows,
            "bin_rows": bin_rows, "inputs": {k: str(v) for k, v in inputs.items()},
            "input_sha256": {k: sha(v) for k, v in inputs.items() if Path(v).is_file()}}
    write_json = lambda p, v: p.write_text(json.dumps(v, indent=2, ensure_ascii=False, default=float) + "\n", encoding="utf-8")
    write_json(out / "report_data.json", data)
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "FILES.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(out)}\n" for p in files), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scored-summary", required=True)
    parser.add_argument("--p-comparison", required=True, help="Validated Step 5-7 comparison_metrics.csv")
    parser.add_argument("--ridge-run", required=True)
    parser.add_argument("--mlp-run", required=True)
    parser.add_argument("--p-xgb", required=True)
    parser.add_argument("--r-run", action="append", required=True, help="estimator=RUN_DIR")
    parser.add_argument("--output", required=True)
    build(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
