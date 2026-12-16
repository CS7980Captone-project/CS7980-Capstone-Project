"""STEP 08 task 3: the three direct-T prompts compared on the same rows and the same correctness labels.

Samples: paper test (R_any, R_strict, and continuous author recall), PopQA all rows and the PopQA
test split (correct). Per prompt: Yes rate, AUROC, AUPRC, ECE; per prompt pair: Spearman rank
agreement and paired-bootstrap AUROC differences. The pre-specified main prompt stays the main
result; nothing here selects a prompt. The main-prompt AUROC must reproduce the earlier values.
"""
import csv
import gzip
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..pr_report import auprc, auroc, bootstrap, write_csv
from .stage11_popqa import sha256
from .stage14_t_eval import calibration

PROTOCOL = "t_variants_v1"
KEYS = {"protocol", "paper_t_scores", "paper_scored", "popqa_t_scores", "popqa_split_run", "expected_main_auroc", "output"}
VARIANTS = ("main", "para1", "para2")


def read_tsv(path):
    csv.field_size_limit(1 << 30)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def compare(T, labels, extra=None):
    out = {"n": int(len(next(iter(T.values())))), "per_prompt": {}, "pairs": {}}
    for v, t in T.items():
        row = {"yes_rate": float((t > .5).mean())}
        for name, y in labels.items():
            ece, _ = calibration(y, t)
            row.update({f"auroc_{name}": auroc(y, t), f"auprc_{name}": auprc(y, t), f"ece_{name}": ece})
        for name, x in (extra or {}).items():
            row[f"spearman_{name}"] = float(spearmanr(t, x).statistic)
        out["per_prompt"][v] = row
    for a, b in combinations(VARIANTS, 2):
        pair = {"spearman_rank_agreement": float(spearmanr(T[a], T[b]).statistic)}
        for name, y in labels.items():
            r = bootstrap(y, T[a], T[b], b=1000, seed=0)
            pair[f"auroc_diff_{name}_ci95"] = r["diff_vs_citations_ci95"]  # AUROC(a) − AUROC(b), paired rows
            pair[f"auroc_diff_{name}"] = auroc(y, T[a]) - auroc(y, T[b])
        out["pairs"][f"{a}−{b}"] = pair
    return out


def run_t_variants(config):
    s = config["t_variants"]
    if not isinstance(s, dict) or set(s) != KEYS or s["protocol"] != PROTOCOL:
        raise ValueError(f"t_variants needs exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    out = Path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "t_variants_summary.json").exists():
        raise ValueError("Already run here; use a new run")
    paper = [r for r in read_tsv(s["paper_t_scores"]) if r["split"] == "test"]
    scored = {r["paper_id"]: r for r in read_tsv(s["paper_scored"])}
    T = {v: np.array([float(r[f"T_{v}"]) for r in paper]) for v in VARIANTS}
    labels = {k: np.array([int(r[k]) for r in paper]) for k in ("R_any", "R_strict")}
    recall = np.array([float(scored[r["paper_id"]]["recall"]) for r in paper])
    results = {"papers_test": compare(T, labels, {"recall": recall})}
    split = {r["id"]: r["split"] for r in read_tsv(Path(s["popqa_split_run"]) / "popqa_targets.tsv.gz")}
    pq = read_tsv(s["popqa_t_scores"])
    if sorted(split) != sorted(r["id"] for r in pq):
        raise ValueError("PopQA T table and frozen split cover different ids")
    for name, rows in (("popqa_all", pq), ("popqa_test", [r for r in pq if split[r["id"]] == "test"])):
        T = {v: np.array([float(r[f"T_{v}"]) for r in rows]) for v in VARIANTS}
        results[name] = compare(T, {"correct": np.array([int(r["correct"]) for r in rows])})
    expected = s["expected_main_auroc"]
    got = {"papers_test": results["papers_test"]["per_prompt"]["main"]["auroc_R_any"],
           "popqa_all": results["popqa_all"]["per_prompt"]["main"]["auroc_correct"]}
    for k, v in expected.items():
        if abs(got[k] - v) > 5e-4:
            raise ValueError(f"Main-prompt AUROC does not reproduce the earlier value for {k}: {got[k]} vs {v}")
    flat = []
    for sample, res in results.items():
        for v, row in res["per_prompt"].items():
            flat += [{"sample": sample, "what": v, "metric": k, "value": x} for k, x in row.items()]
        for pair, row in res["pairs"].items():
            flat += [{"sample": sample, "what": pair, "metric": k, "value": json.dumps(x) if isinstance(x, list) else x} for k, x in row.items()]
    write_csv(out / "t_variants.csv", flat)
    summary = {"status": "completed", "protocol": PROTOCOL, "main_prompt": "main (pre-specified; not selected here)",
               "reproduced_main_auroc": got, "results": results,
               "inputs": {"paper_t_scores_sha256": sha256(s["paper_t_scores"]), "popqa_t_scores_sha256": sha256(s["popqa_t_scores"]),
                          "popqa_targets_sha256": sha256(Path(s["popqa_split_run"]) / "popqa_targets.tsv.gz")}}
    (out / "t_variants_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
