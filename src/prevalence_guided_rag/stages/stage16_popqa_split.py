"""STEP 08: frozen grouped train/validation/test split of PopQA, plus the probe targets table.

Rows that share a subject entity, or share an identical question text, are joined into one group
(union-find), so no entity or question crosses splits. Whole groups are shuffled with a fixed seed
and assigned greedily to the split furthest below its row-count target (70/15/15). The output
targets table carries one row per question: split, relation, s_pop, log1p(s_pop), correct and the
main-prompt logit(T), joined from Part 1 scoring and the fp32 self-assessment table.
"""
import csv
import gzip
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..artifacts import output_path, write_json
from ..popqa import load_popqa
from .stage11_popqa import sha256

PROTOCOL = "popqa_grouped_split_v1"
KEYS = {"protocol", "data", "data_sha256", "scored_popqa", "t_popqa_scores", "ratios", "seed", "output"}
SPLITS = ("train", "validation", "test")


def read_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def groups_of(rows):
    """Union-find over shared subject and shared question text; returns id -> group label."""
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, r in enumerate(rows):
        for key in (("subj", r["subj"]), ("question", r["question"])):
            if key in first:
                a, b = find(i), find(first[key])
                if a != b:
                    parent[max(a, b)] = min(a, b)
            else:
                first[key] = i
    return {r["id"]: f"g{find(i):05d}" for i, r in enumerate(rows)}


def assign(group_of, ratios, seed):
    members = defaultdict(list)
    for i, g in group_of.items():
        members[g].append(i)
    order = sorted(members)
    np.random.default_rng(seed).shuffle(order)
    total = len(group_of)
    target = {name: r * total for name, r in zip(SPLITS, ratios)}
    count = dict.fromkeys(SPLITS, 0)
    split_of_group = {}
    for g in order:
        name = max(SPLITS, key=lambda s: (target[s] - count[s]) / target[s])  # most below its target share
        split_of_group[g] = name
        count[name] += len(members[g])
    return {i: split_of_group[g] for i, g in group_of.items()}


def run_popqa_split(config):
    s = config["popqa_split"]
    if not isinstance(s, dict) or set(s) != KEYS or s["protocol"] != PROTOCOL:
        raise ValueError(f"popqa_split needs exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    if sha256(s["data"]) != s["data_sha256"]:
        raise ValueError("PopQA data file differs from the pinned SHA256")
    if len(s["ratios"]) != 3 or not math.isclose(sum(s["ratios"]), 1.0):
        raise ValueError("ratios must be three numbers summing to 1")
    out = output_path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "popqa_split.json").exists():
        raise ValueError("A frozen split already exists here; use a new run")
    rows = load_popqa(s["data"], None)
    scored = {r["id"]: r for r in read_tsv(s["scored_popqa"])}
    t = {r["id"]: r for r in read_tsv(s["t_popqa_scores"])}
    ids = [r["id"] for r in rows]
    if sorted(scored) != sorted(ids) or sorted(t) != sorted(ids):
        raise ValueError("Scored or T table does not cover the PopQA rows")
    group_of = groups_of(rows)
    split_of = assign(group_of, s["ratios"], s["seed"])
    # No group may cross splits.
    seen = {}
    for i, g in group_of.items():
        if seen.setdefault(g, split_of[i]) != split_of[i]:
            raise AssertionError("A group crosses splits")
    table = []
    for r in rows:
        sp = float(scored[r["id"]]["s_pop"])
        if sp <= 0:
            raise ValueError(f"Non-positive s_pop: {r['id']}")
        table.append({"id": r["id"], "split": split_of[r["id"]], "group": group_of[r["id"]], "prop": scored[r["id"]]["prop"],
                      "s_pop": scored[r["id"]]["s_pop"], "log1p_s_pop": math.log1p(sp), "correct": int(scored[r["id"]]["correct"]),
                      "logit_T_main": float(t[r["id"]]["logit_T_main"])})
    path = out / "popqa_targets.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(table[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(table)
    counts = {}
    for name in SPLITS:
        part = [x for x in table if x["split"] == name]
        counts[name] = {"rows": len(part), "groups": len({x["group"] for x in part}), "positives": sum(x["correct"] for x in part),
                        "positive_rate": sum(x["correct"] for x in part) / len(part),
                        "relation_mix": dict(sorted(Counter(x["prop"] for x in part).items()))}
    write_json(out / "popqa_split.json", {"protocol": PROTOCOL, "seed": s["seed"], "ratios": s["ratios"], "data_sha256": s["data_sha256"],
                                          "grouping": "union-find over shared subject and identical question text",
                                          "assignment": split_of, "group": group_of})
    summary = {"status": "completed", "protocol": PROTOCOL, "n": len(table), "n_groups": len(set(group_of.values())),
               "largest_group": max(Counter(group_of.values()).values()), "counts": counts,
               "split_file": str(out / "popqa_split.json"), "split_sha256": sha256(out / "popqa_split.json"),
               "targets_tsv": str(path), "targets_sha256": sha256(path),
               "inputs": {"scored_popqa_sha256": sha256(s["scored_popqa"]), "t_popqa_scores_sha256": sha256(s["t_popqa_scores"])}}
    write_json(out / "split_summary.json", summary)
    return summary
