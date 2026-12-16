"""Level-1 replication: recompute every reported number from the saved predictions in results/ (CPU, minutes).

Checks, for each released run:
  * grid runs: the frozen selection follows the rule max(k0, k1, -layer) over the candidate table, and every
    per-seed test metric equals the one recomputed from predictions_<target>.csv;
  * the three engine runs (paper P Ridge / OLS / MLP): test metrics recomputed from probes/evaluation/;
  * cross-evaluation: the papers->papers, papers->PopQA and PopQA->PopQA cells of all 12 2x2 matrices
    (PopQA->papers applies PopQA probes to paper hidden states, so it is level 2);
  * the PopQA page-view baseline log1p(s_pop) on the fixed test split.

    python scripts/verify.py [--results results]
Exit code 0 when every check passes.
"""
import argparse
import csv
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, r2_score, roc_auc_score

TOL = 1e-9
checks, failures = [], []


def check(label, got, want, tol=TOL):
    ok = (got == want) if isinstance(want, (str, int)) and not isinstance(want, bool) and not isinstance(got, float) \
        else abs(float(got) - float(want)) <= tol
    checks.append(label)
    if not ok:
        failures.append(f"{label}: recomputed {got!r} vs recorded {want!r}")


def read_csv(path, delimiter=","):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def classification(y, s):
    y, s = np.asarray(y, int), np.asarray(s, float)
    return {"auroc": roc_auc_score(y, s), "auprc": average_precision_score(y, s)}


def regression(y, s):
    y, s = np.asarray(y, float), np.asarray(s, float)
    return {"r2": r2_score(y, s), "spearman": spearmanr(y, s).statistic}


def verify_grid(run):
    summary, selection = read_json(run / "grid/summary.json"), read_json(run / "grid/selection.json")
    task = summary["task"]
    metric = classification if task == "classification" else regression
    for target, res in summary["targets"].items():
        sel = selection["selections"][target]
        table = sel["candidate_table"]
        k0, k1 = list(table[0]["validation"])[:2]
        best = max(table, key=lambda c: (c["validation"][k0], c["validation"][k1], -c["layer"]))
        check(f"{run.name}/{target} frozen choice follows the selection rule",
              f"{best['layer']}/{best['candidate']}", f"{sel['selected_layer']}/{sel['selected_candidate']}")
        rows = [r for r in read_csv(run / f"grid/predictions_{target}.csv") if r["split"] == "test"]
        y = [float(r["y"]) for r in rows]
        for seed_res in res["per_seed"]:
            col = f"score_seed_{seed_res['seed']}"
            got = metric(y, [float(r[col]) for r in rows])
            for k, v in got.items():
                check(f"{run.name}/{target} seed {seed_res['seed']} test {k}", v, seed_res["test"][k])


def verify_engine(run):
    summary = read_json(run / "probes/summary.json")
    layer = summary["selected_layer"]
    ev = run / "probes/evaluation"
    if "seed_metrics" in summary:  # MLP engine: one prediction file per seed
        for sm in summary["seed_metrics"]:
            rows = [r for r in read_csv(ev / f"seed_{sm['seed']}.csv") if r["split"] == "test" and int(r["layer_index"]) == layer]
            got = regression([float(r["target"]) for r in rows], [float(r["prediction"]) for r in rows])
            for k, v in got.items():
                check(f"{run.name} seed {sm['seed']} test {k}", v, sm["test"][k])
    else:  # Ridge / OLS engine
        rows = [r for r in read_csv(ev / f"layer_{layer}.csv") if r["split"] == "test"]
        got = regression([float(r["target"]) for r in rows], [float(r["prediction"]) for r in rows])
        for k, v in got.items():
            check(f"{run.name} test {k}", v, summary["selected_layer_metrics"][f"test_{k}"])


def paper_predictions(run, family, test_ids):
    """Mean over seeds of the saved paper test predictions (as the cross-evaluation stage reads them)."""
    grid_target = {"P": "prevalence", "R": "R_any", "T": "T"}[family]
    if (run / "grid/summary.json").is_file():
        rows = {r["paper_id"]: float(r["score_mean"]) for r in read_csv(run / f"grid/predictions_{grid_target}.csv") if r["split"] == "test"}
    else:
        layer = read_json(run / "probes/summary.json")["selected_layer"]
        files = sorted((run / "probes/evaluation").glob("seed_*.csv")) or [run / f"probes/evaluation/layer_{layer}.csv"]
        acc = {}
        for f in files:
            for r in read_csv(f):
                if r["split"] == "test" and int(r["layer_index"]) == layer:
                    acc.setdefault(r["sample_id"], []).append(float(r["prediction"]))
        rows = {k: float(np.mean(v)) for k, v in acc.items()}
    return np.array([rows[i] for i in test_ids])


def verify_cross(results):
    runs = results / "runs"
    cross = read_json(runs / "qwen32-cross-eval-all-20261113/cross_eval/cross_eval_summary.json")
    targets = {r["id"]: r for r in read_csv(runs / "qwen32-popqa-split-20261112/split/popqa_targets.tsv.gz", "\t")}
    pq_test = sorted(i for i, r in targets.items() if r["split"] == "test")
    scored = {r["paper_id"]: r for r in read_csv(runs / "qwen32-score-full-v2-20261104/scored/scored.tsv.gz", "\t")}
    paper_t = {r["paper_id"]: r for r in read_csv(runs / "qwen32-self-assess-fp32-20261105/t/t_scores.tsv.gz", "\t")}
    paper_test = sorted(i for i, r in scored.items() if r["split"] == "test")
    paper = {"pop": np.log1p([float(scored[i]["citation_count"]) for i in paper_test]),
             "logit_T": np.array([float(paper_t[i]["logit_T_main"]) for i in paper_test]),
             "R_any": np.array([int(scored[i]["R_any"]) for i in paper_test])}
    popqa = {"pop": np.array([float(targets[i]["log1p_s_pop"]) for i in pq_test]),
             "logit_T": np.array([float(targets[i]["logit_T_main"]) for i in pq_test]),
             "correct": np.array([int(targets[i]["correct"]) for i in pq_test])}
    transfer = {r["id"]: r for r in read_csv(runs / "qwen32-popqa-transfer-all-v2-20261105/transfer/predictions_popqa.csv")}
    t_transfer = {r["id"]: r for r in read_csv(runs / "qwen32-popqa-t-transfer-20261105/t_transfer/predictions_t_popqa.csv")}
    config = read_json(runs / "qwen32-cross-eval-all-20261113/config.json")["cross_eval"]

    def run_of(path):
        return runs / Path(path).name

    def cells(family, score, domain, labels_key):
        out = {}
        if family == "P":
            out["spearman_vs_popularity"] = spearmanr(score, domain["pop"]).statistic
        elif family == "T":
            out["spearman_vs_logit_T"] = spearmanr(score, domain["logit_T"]).statistic
            out[f"auroc_{labels_key}"] = roc_auc_score(domain[labels_key], score)
        else:
            out[f"auroc_{labels_key}"] = roc_auc_score(domain[labels_key], score)
        return out

    for entry, spec in zip(cross["entries"], config["entries"]):
        fam, method = entry["family"], entry["method"]
        name = f"cross {fam}/{method}"
        pp = cells(fam, paper_predictions(run_of(spec["paper_run"]), fam, paper_test), paper, "R_any")
        src = t_transfer if fam == "T" else transfer
        pq = cells(fam, np.array([float(src[i][spec["paper_column"]]) for i in pq_test]), popqa, "correct")
        grid = run_of(spec["popqa_run"]) / "grid"
        target = next(iter(read_json(grid / "summary.json")["targets"]))
        rows = {r["paper_id"]: float(r["score_mean"]) for r in read_csv(grid / f"predictions_{target}.csv") if r["split"] == "test"}
        qq = cells(fam, np.array([rows[i] for i in pq_test]), popqa, "correct")
        for cell, values in (("papers→papers", pp), ("papers→popqa_test", pq), ("popqa→popqa_test", qq)):
            for k, v in values.items():
                check(f"{name} {cell} {k}", v, entry["matrix"][cell][k])
    return targets, pq_test


def verify_pageview(results, targets, pq_test):
    y = np.array([int(targets[i]["correct"]) for i in pq_test])
    s_pop = np.array([float(targets[i]["s_pop"]) for i in pq_test])
    score = np.log1p(s_pop)
    check("page-view baseline: log1p(s_pop) recomputed = stored log1p_s_pop", float(np.max(np.abs(score - [float(targets[i]["log1p_s_pop"]) for i in pq_test]))), 0.0)
    check("page-view baseline: test n", len(y), 2140)
    check("page-view baseline: test positives", int(y.sum()), 533)
    logit = read_json(results / "runs/qwen32-popqa-r-l2-20261112/grid/summary.json")["targets"]["correct"]["comparisons"]["citations_only_logistic"]["test"]
    check("page-view baseline: AUROC (= train-fitted log1p(s_pop) logistic)", roc_auc_score(y, score), logit["auroc"])
    check("page-view baseline: AP (= train-fitted log1p(s_pop) logistic)", average_precision_score(y, score), logit["auprc"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(Path(__file__).resolve().parents[1] / "results"))
    args = ap.parse_args()
    results = Path(args.results)
    runs = results / "runs"
    for run in sorted(p for p in runs.iterdir() if p.is_dir()):
        if (run / "grid/summary.json").is_file():
            verify_grid(run)
        elif (run / "probes/summary.json").is_file():
            verify_engine(run)
    targets, pq_test = verify_cross(results)
    verify_pageview(results, targets, pq_test)
    print(f"{len(checks)} checks, {len(failures)} failures")
    for f in failures:
        print("FAIL", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
