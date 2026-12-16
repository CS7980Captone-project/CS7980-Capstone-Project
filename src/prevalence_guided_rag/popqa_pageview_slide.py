"""One-slide comparison on the fixed PopQA test split: frozen PopQA-trained L2 correctness probe vs page-view baseline.

Reads saved artifacts only (no fitting, no selection, no model). Two steps, two environments:

  metrics  (needs numpy + scikit-learn; the same metric functions the grid used)
      python -m prevalence_guided_rag.popqa_pageview_slide metrics --probe-run RUN --split-run RUN --output DIR
  render   (needs matplotlib + python-pptx; reads only the files written by `metrics`)
      python -m prevalence_guided_rag.popqa_pageview_slide render --output DIR
"""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from pathlib import Path

TARGET = "correct"
PROBE_BLUE, BASE_GOLD, REF_GREY = "#1f5fbf", "#c99a06", "#8a94a6"
TITLE = "PopQA-trained R probe versus page-view baseline"
FOOTNOTE = ("PopQA test n = 2,140; 533 positives; target = correct. "
            "Probe selected on source validation and frozen before test.")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def receipts(run):
    out = []
    for p in sorted((run / "logs").glob("stage9-*.json")):
        r = read_json(p)
        out.append({"file": p.name, "job_id": r["slurm"]["SLURM_JOB_ID"], "status": r["status"], "exit_code": r["exit_code"],
                    "code_commit": r.get("code_commit"), "started_utc": r.get("started_utc")})
    return sorted(out, key=lambda r: r["started_utc"] or "")


def metrics_step(args):
    import numpy as np
    import sklearn
    from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

    probe_run, split_run, out = Path(args.probe_run), Path(args.split_run), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    grid, split_dir = probe_run / "grid", split_run / "split"
    checks = []

    def check(ok, label):
        require(ok, label)
        checks.append(label)

    # 1. Frozen run record, identity, selection, test summary, job receipts.
    run = read_json(probe_run / "run.json")
    check(run["record_sha256"] == fingerprint({k: v for k, v in run.items() if k != "record_sha256"}), "run.json record hash")
    check(digest(probe_run / "config.json") == run["config_sha256"], "config.json matches frozen run record")
    check(digest(probe_run / "site.json") == run["site_sha256"], "site.json matches frozen run record")
    identity = read_json(grid / "identity.json")
    selection, summary = read_json(grid / "selection.json"), read_json(grid / "summary.json")
    ident_sha = fingerprint(identity)
    check(selection["identity_sha256"] == summary["identity_sha256"] == ident_sha, "identity.json fingerprint = selection = summary")
    sel, res = selection["selections"][TARGET], summary["targets"][TARGET]
    check(selection["status"] == "selection_frozen" and sel["test_used_for_selection"] is False, "selection frozen, test not used")
    check((res["selected_layer"], res["selected_candidate"]) == (sel["selected_layer"], sel["selected_candidate"]),
          "test summary uses the frozen layer and candidate")
    C = {c["id"]: c["C"] for c in identity["candidates"]}[sel["selected_candidate"]]
    jobs = receipts(probe_run)
    check(len(jobs) >= 2 and all(j["status"] == "stage_completed" and j["exit_code"] == 0 for j in jobs),
          "selection and test receipts completed")
    check(all(j["code_commit"] == run["code_commit"] for j in jobs), "receipts use the frozen code commit")

    # 2. Split and targets: the targets file is exactly the one the grid used.
    targets_path, split_path = split_dir / "popqa_targets.tsv.gz", split_dir / "popqa_split.json"
    check(digest(targets_path) == identity["scored_sha256"], "popqa_targets.tsv.gz sha256 = grid identity scored_sha256")
    with gzip.open(targets_path, "rt", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    ids = [r["id"] for r in rows]
    check(len(ids) == len(set(ids)), "target IDs unique")
    split = read_json(split_path)
    check(all(split["assignment"][r["id"]] == r["split"] for r in rows) and len(split["assignment"]) == len(rows),
          "targets split column = popqa_split.json assignment")
    test = {r["id"]: r for r in rows if r["split"] == "test"}

    # 3. Saved probe predictions (ID column is named paper_id but holds PopQA IDs).
    with (grid / f"predictions_{TARGET}.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        pred_fields = reader.fieldnames
        preds = list(reader)
    pid = [p["paper_id"] for p in preds]
    check(len(pid) == len(set(pid)), "prediction IDs unique")
    check(set(pid) == set(ids), "predictions cover every PopQA row (IDs are PopQA IDs)")
    check(all(split["assignment"][p["paper_id"]] == p["split"] for p in preds), "prediction split column = frozen split")
    ptest = {p["paper_id"]: p for p in preds if p["split"] == "test"}
    check(set(ptest) == set(test), "test IDs identical in predictions and targets")
    order = sorted(test)
    y = np.array([int(test[i][TARGET]) for i in order])
    check(all(int(float(ptest[i]["y"])) == int(test[i][TARGET]) for i in order), "prediction y = targets correct (test)")
    probe = np.array([float(ptest[i]["score_mean"]) for i in order])
    check(all(float(ptest[i]["score_seed_0"]) == float(ptest[i]["score_mean"]) for i in order), "single seed: score_mean = score_seed_0")
    check(np.isfinite(probe).all() and probe.min() >= 0 and probe.max() <= 1, "probe scores are finite probabilities")
    s_pop = np.array([float(test[i]["s_pop"]) for i in order])
    check(np.isfinite(s_pop).all() and s_pop.min() >= 0, "s_pop present, finite, non-negative")
    baseline = np.log1p(s_pop)
    stored = np.array([float(test[i]["log1p_s_pop"]) for i in order])
    check(np.allclose(baseline, stored, rtol=0, atol=1e-9), "log1p(s_pop) recomputed = stored log1p_s_pop")
    n, pos = len(y), int(y.sum())
    check((n, pos) == (args.expect_n, args.expect_pos), f"test n = {args.expect_n}, positives = {args.expect_pos}")

    # 4. Metrics (rank-based; the baseline is a raw score, not a probability, so no probability helper).
    m = {"probe": {"auroc": float(roc_auc_score(y, probe)), "ap": float(average_precision_score(y, probe))},
         "pageview": {"auroc": float(roc_auc_score(y, baseline)), "ap": float(average_precision_score(y, baseline))}}
    rep = res["test"]
    m["probe"]["reported_auroc"], m["probe"]["reported_ap"] = rep["auroc"]["mean"], rep["auprc"]["mean"]
    m["probe"]["abs_diff_auroc"] = abs(m["probe"]["auroc"] - rep["auroc"]["mean"])
    m["probe"]["abs_diff_ap"] = abs(m["probe"]["ap"] - rep["auprc"]["mean"])
    check(m["probe"]["abs_diff_auroc"] < 1e-12 and m["probe"]["abs_diff_ap"] < 1e-12, "probe AUROC/AP reproduce summary.json")
    logit = summary["targets"][TARGET].get("comparisons", {}).get("citations_only_logistic", {}).get("test")
    m["logistic_crosscheck"] = None if logit is None else {
        "source": "summary.json comparisons.citations_only_logistic.test (standardized log1p(s_pop), train-fitted logistic)",
        "auroc": logit["auroc"], "ap": logit["auprc"],
        "diff_auroc_direct_minus_logistic": m["pageview"]["auroc"] - logit["auroc"],
        "diff_ap_direct_minus_logistic": m["pageview"]["ap"] - logit["auprc"]}
    m["pageview"]["distinct_scores"] = int(len(np.unique(baseline)))
    m["probe"]["distinct_scores"] = int(len(np.unique(probe)))

    # 5. Aligned table and exact curve points (for plotting only; nothing is smoothed).
    with (out / "popqa_test_aligned.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "split", "correct", "probe_score", "s_pop", "pageview_score_log1p_s_pop"])
        for i, yy, p, s, b in zip(order, y, probe, s_pop, baseline):
            w.writerow([i, "test", int(yy), repr(float(p)), int(s) if float(s).is_integer() else s, repr(float(b))])
    for name, score in (("probe", probe), ("pageview", baseline)):
        fpr, tpr, thr = roc_curve(y, score, drop_intermediate=False)
        prec, rec, _ = precision_recall_curve(y, score)
        with (out / f"curve_roc_{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([["fpr", "tpr", "threshold"]] + [[repr(float(a)), repr(float(b)), repr(float(c))] for a, b, c in zip(fpr, tpr, thr)])
        with (out / f"curve_pr_{name}.csv").open("w", newline="") as f:
            csv.writer(f).writerows([["recall", "precision"]] + [[repr(float(a)), repr(float(b))] for a, b in zip(rec, prec)])
        # AP from the exported step points must equal sklearn's AP (same step definition the plot uses).
        ap_steps = -float(np.sum(np.diff(rec) * prec[:-1]))
        check(abs(ap_steps - m[name]["ap"]) < 1e-12, f"{name}: step-sum over exported PR points = AP")

    receipt = {
        "title": TITLE, "model": "Qwen3-32B", "target": TARGET,
        "probe": {"run": str(probe_run), "estimator": identity["estimator"], "selected_layer_0based": sel["selected_layer"],
                  "selected_candidate": sel["selected_candidate"], "C": C, "seeds": identity["seeds"],
                  "selection_rule": identity["metric"], "selection_split": identity["selection_split"],
                  "validation": sel["validation"], "jobs": jobs, "code_commit": run["code_commit"],
                  "identity_sha256": ident_sha, "prediction_columns": pred_fields},
        "split": {"run": str(split_run), "protocol": split["protocol"], "seed": split["seed"], "ratios": split["ratios"],
                  "grouping": split["grouping"], "test_n": n, "test_positives": pos, "positive_rate": pos / n},
        "baseline": {"score": "log1p(s_pop) of the question's subject entity, raw (no standardization, no sigmoid, no fitting)"},
        "inputs": {str(p): digest(p) for p in (probe_run / "run.json", probe_run / "config.json", grid / "identity.json",
                                               grid / "selection.json", grid / "summary.json", grid / f"predictions_{TARGET}.csv",
                                               targets_path, split_path, split_dir / "split_summary.json")},
        "metrics": m, "checks": checks,
        "software": {"python": sys.version.split()[0], "numpy": np.__version__, "scikit_learn": sklearn.__version__,
                     "metric_functions": "sklearn.metrics.roc_auc_score, average_precision_score, roc_curve(drop_intermediate=False), precision_recall_curve"},
        "not_done": ["no refit", "no reselection", "no bootstrap CI", "no GPU", "no hidden-state extraction"]}
    (out / "metrics_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    print(json.dumps({"checks": len(checks), "metrics": m}, indent=1))


def read_curve(path):
    with Path(path).open() as f:
        rows = list(csv.reader(f))
    return [[float(v) for v in col] for col in zip(*rows[1:])]


def render_step(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from pptx import Presentation
    from pptx.util import Inches, Pt
    from pptx.dml.color import RGBColor

    out = Path(args.output)
    rec = read_json(out / "metrics_receipt.json")
    m, sp, pr = rec["metrics"], rec["split"], rec["probe"]
    layer = pr["selected_layer_0based"]
    base_rate = sp["test_positives"] / sp["test_n"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none", "savefig.facecolor": "white"})
    probe_label, base_label = f"L2 probe (layer {layer})", "Page-view baseline, log1p(s_pop)"

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    fpr, tpr, _ = read_curve(out / "curve_roc_probe.csv")
    ax.plot(fpr, tpr, color=PROBE_BLUE, lw=2.2, label=f"{probe_label}  AUROC {m['probe']['auroc']:.3f}")
    fpr, tpr, _ = read_curve(out / "curve_roc_pageview.csv")
    ax.plot(fpr, tpr, color=BASE_GOLD, lw=2.2, ls="--", label=f"{base_label}  AUROC {m['pageview']['auroc']:.3f}")
    ax.plot([0, 1], [0, 1], color=REF_GREY, lw=1, ls=":", label="Random ranking")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="False positive rate", ylabel="True positive rate", title="ROC")
    ax.set_aspect("equal")
    ax.legend(loc="lower right", fontsize=10, frameon=False)
    fig.tight_layout()
    for s in ("png", "svg"):
        fig.savefig(out / f"roc.{s}", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.2, 5.6))
    for name, color, ls, label in (("probe", PROBE_BLUE, "-", probe_label), ("pageview", BASE_GOLD, "--", base_label)):
        rec_, prec_ = read_curve(out / f"curve_pr_{name}.csv")
        # steps-post on sklearn's (decreasing-recall) arrays draws exactly the step function AP sums over.
        ax.plot(rec_, prec_, color=color, lw=2.2, ls=ls, drawstyle="steps-post", label=f"{label}  AP {m[name]['ap']:.3f}")
    ax.axhline(base_rate, color=REF_GREY, lw=1, ls=":", label=f"Positive rate {sp['test_positives']}/{sp['test_n']:,} = {base_rate:.3f}")
    ax.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Recall", ylabel="Precision", title="Precision–recall")
    ax.set_aspect("equal")
    ax.legend(loc="lower left", fontsize=10, frameon=False)
    fig.tight_layout()
    for s in ("png", "svg"):
        fig.savefig(out / f"pr.{s}", dpi=200)
    plt.close(fig)

    script = (
        f"This slide asks whether the probe knows more than popularity. On the held-out PopQA test split, 2,140 questions "
        f"with 533 answered correctly, we rank questions two ways. The blue line is the L2 logistic probe trained on PopQA, "
        f"read at layer {layer}; its layer and regularization were chosen on validation and frozen before test. "
        f"The gold dashed line ranks questions only by how often the subject's Wikipedia page is viewed. "
        f"On the left, the probe reaches an AUROC of {m['probe']['auroc']:.2f}, against {m['pageview']['auroc']:.2f} for page views. "
        f"On the right, where only about a quarter of questions are positive, average precision is {m['probe']['ap']:.2f} "
        f"versus {m['pageview']['ap']:.2f}; the dotted line is the {base_rate:.2f} rate a random ranking would give. "
        f"So the hidden state ranks correctness well beyond popularity alone. These are single test-set numbers without "
        f"confidence intervals, and the scores are rankings, not calibrated probabilities.")
    jobs = ", ".join(f"{j['job_id']} ({'selection' if k == 0 else 'test'})" for k, j in enumerate(pr["jobs"]))
    lc = m.get("logistic_crosscheck")
    notes = "\n".join([
        "SCRIPT (about 50 seconds)", script, "",
        "METHOD AND SOURCES",
        f"Model Qwen3-32B. Probe: {pr['estimator']}, layer {layer} (0-based), candidate {pr['selected_candidate']} (C = {pr['C']}), "
        f"seed {pr['seeds']}; selected by {pr['selection_rule']} on PopQA validation; frozen before test. Jobs: {jobs}; code {pr['code_commit'][:7]}.",
        f"Probe scores: saved test probabilities from predictions_correct.csv (score_mean); no refit. Reproduced AUROC {m['probe']['auroc']:.6f}, "
        f"AP {m['probe']['ap']:.6f} (reported {m['probe']['reported_auroc']:.6f} / {m['probe']['reported_ap']:.6f}).",
        f"Baseline: raw log1p(s_pop) of the subject entity; no standardization, sigmoid or fitting. AUROC {m['pageview']['auroc']:.6f}, AP {m['pageview']['ap']:.6f}.",
        *( [f"Cross-check: the train-fitted log1p(s_pop)-only logistic in the same run gave AUROC {lc['auroc']:.6f}, AP {lc['ap']:.6f} "
            f"(direct minus logistic: {lc['diff_auroc_direct_minus_logistic']:+.1e}, {lc['diff_ap_direct_minus_logistic']:+.1e})."] if lc else []),
        f"Split: {sp['protocol']} ({sp['grouping']}), seed {sp['seed']}, ratios {sp['ratios']}; fixed test subset only "
        f"(n = {sp['test_n']:,}, {sp['test_positives']} positives); both methods use identical IDs and labels.",
        "Metrics: scikit-learn roc_auc_score and average_precision_score; ROC from roc_curve, PR drawn as the step function AP is defined on.",
        "No bootstrap CI, no significance test, no calibration claim. Input hashes: metrics_receipt.json."])
    (out / "speaker_script.md").write_text(f"# {TITLE}\n\n{script}\n\nWords: {len(script.split())}\n", encoding="utf-8")

    prs = Presentation()
    prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    tb = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.8)).text_frame
    tb.text = TITLE
    run = tb.paragraphs[0].runs[0]
    run.font.size, run.font.bold, run.font.color.rgb = Pt(30), True, RGBColor(0x15, 0x21, 0x39)
    # Images keep their 6.2 x 5.6 aspect; height 5.6 in fits between title and footnote.
    w = Inches(6.2)
    slide.shapes.add_picture(str(out / "roc.png"), Inches(0.35), Inches(1.15), width=w)
    slide.shapes.add_picture(str(out / "pr.png"), Inches(6.8), Inches(1.15), width=w)
    fb = slide.shapes.add_textbox(Inches(0.5), Inches(6.85), Inches(12.3), Inches(0.45)).text_frame
    fb.text = FOOTNOTE
    r = fb.paragraphs[0].runs[0]
    r.font.size, r.font.color.rgb = Pt(12), RGBColor(0x5b, 0x67, 0x7a)
    slide.notes_slide.notes_text_frame.text = notes
    prs.save(out / "popqa_pageview_baseline.pptx")

    # Preview of the same layout (inches -> figure fraction) for visual checking.
    fig = plt.figure(figsize=(13.333, 7.5))
    fig.text(0.5 / 13.333, 1 - 0.75 / 7.5, TITLE, fontsize=30, weight="bold", color="#152139")
    for x, name in ((0.35, "roc.png"), (6.8, "pr.png")):
        a = fig.add_axes([x / 13.333, 1 - (1.15 + 5.6) / 7.5, 6.2 / 13.333, 5.6 / 7.5])
        a.imshow(plt.imread(out / name)); a.axis("off")
    fig.text(0.5 / 13.333, 1 - 7.1 / 7.5, FOOTNOTE, fontsize=12, color="#5b677a")
    fig.savefig(out / "slide_preview.png", dpi=100)
    plt.close(fig)

    files = sorted(p for p in out.iterdir() if p.is_file() and p.name != "FILES.sha256")
    (out / "FILES.sha256").write_text("".join(f"{digest(p)}  {p.name}\n" for p in files), encoding="utf-8")
    print(json.dumps({"files": [p.name for p in files], "script_words": len(script.split())}, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    a = sub.add_parser("metrics")
    a.add_argument("--probe-run", required=True)
    a.add_argument("--split-run", required=True)
    a.add_argument("--output", required=True)
    a.add_argument("--expect-n", type=int, default=2140)
    a.add_argument("--expect-pos", type=int, default=533)
    b = sub.add_parser("render")
    b.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    (metrics_step if args.step == "metrics" else render_step)(args)


if __name__ == "__main__":
    main()
