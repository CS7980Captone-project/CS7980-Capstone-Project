"""Score Stage 8 answers (CPU): scored.tsv.gz, per-name match levels, label rates and the label rule.

Labels are fixed here, before any R probe is fitted. The upstream DUA scored file is used only
as a sanity comparison, never as labels.
"""
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from ..artifacts import output_path, write_json
from ..config import PROJECT_ROOT
from ..scoring import SCORED_COLUMNS, SCORING_PROTOCOL, score_paper
from .stage8_generate import verify_answers
from ..data import load_samples

MIN_TRAIN_POSITIVES = 100
UPSTREAM_SCORED = PROJECT_ROOT / "upstream/dreaming-up-authors-code-v0/data/release/probing/runs/qwen3_32b/scored.tsv.gz"
# The release sample bins (log2 citation bins); any other value stops scoring.
BIN_ORDER = ["0-2", "3-4", "5-8", "9-16", "17-32", "33-64", "65-128", "129-256", "257-512", "513-1024",
             "1025-2048", "2049-4096", "4097+"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_release(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        return {row["paper_id"]: row for row in csv.DictReader(source)}


def rates(rows):
    n = len(rows)
    mean = lambda key: float(np.mean([float(r[key]) for r in rows])) if n else None
    return {"n": n, "R_any": mean("R_any"), "R_strict": mean("R_strict"), "recall": mean("recall"),
            "hr2": mean("hr2"), "first_author_ok": mean("first_author_ok"), "empty_answer": mean("empty_answer"),
            "R_any_positives": int(sum(int(r["R_any"]) for r in rows)),
            "R_strict_positives": int(sum(int(r["R_strict"]) for r in rows))}


def label_rule(by_split):
    strict = by_split["train"]["R_strict_positives"]
    return {"rule": f"R_strict is main only with >= {MIN_TRAIN_POSITIVES} train positives; else supplementary and R_any main",
            "train_positives": {"R_any": by_split["train"]["R_any_positives"], "R_strict": strict},
            "main_label": "R_strict" if strict >= MIN_TRAIN_POSITIVES else "R_any",
            "supplementary_labels": ["R_any"] if strict >= MIN_TRAIN_POSITIVES else ["R_strict"]}


def upstream_check(rows, path=UPSTREAM_SCORED):
    if not Path(path).is_file():
        return {"status": "missing", "path": str(path)}
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        upstream = list(csv.DictReader(source, delimiter="\t"))
    counts = Counter(r["paper_id"] for r in upstream)
    unique = {r["paper_id"]: r for r in upstream if counts[r["paper_id"]] == 1}
    ours = {r["paper_id"]: r for r in rows}
    common = sorted(set(unique) & set(ours))
    if not common:
        return {"status": "no_overlap", "path": str(path), "upstream_rows": len(upstream)}
    def up(r):
        m, h, u = int(r["n_match"]), int(r["n_hal"]), int(r["n_unretr"])
        return {"R_any": int(m > 0), "R_strict": int(h == 0 and u == 0), "recall": m / (m + u) if m + u else 0.0,
                "hr2": float(r["hr2"])}
    by_bin = {}
    for name in BIN_ORDER:
        mine = [ours[p] for p in common if ours[p]["citation_bin"] == name]
        theirs = [up(unique[p]) for p in common if ours[p]["citation_bin"] == name]
        by_bin[name] = {"n": len(mine), **{f"ours_{k}": float(np.mean([float(r[k]) for r in mine])) if mine else None
                                          for k in ("R_any", "R_strict", "recall", "hr2")},
                        **{f"upstream_{k}": float(np.mean([r[k] for r in theirs])) if theirs else None
                           for k in ("R_any", "R_strict", "recall", "hr2")}}
    agree = {k: float(np.mean([int(ours[p][k]) == up(unique[p])[k] for p in common])) for k in ("R_any", "R_strict")}
    same_text = float(np.mean([ours[p]["generated_text"].strip() == unique[p]["generated_text"].strip() for p in common]))
    return {"status": "compared", "path": str(path), "sha256": sha256(path),
            "upstream_rows": len(upstream), "upstream_duplicate_ids": sum(1 for c in counts.values() if c > 1),
            "common_unique_ids": len(common), "label_agreement": agree, "identical_answer_text": same_text,
            "by_citation_bin": by_bin, "note": "sanity comparison only; upstream labels are never used"}


def score_answers(config):
    settings = config["scoring"]
    out = output_path(settings["output"])
    out.mkdir(parents=True, exist_ok=True)
    answers_path = Path(settings["answers"])
    progress = json.loads((answers_path.parent / "progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "completed":
        raise ValueError("Generation run is not completed")
    samples = load_samples(config["dataset"]["path"], config["dataset"].get("limit"))
    answers = verify_answers(answers_path, samples)
    release = read_release(config["dataset"]["path"])
    rows, details = [], []
    for sample in samples:
        meta, answer = release[sample.sample_id], answers[sample.sample_id]
        scored, detail = score_paper(answer["generated_text"], meta["authors"])
        rows.append({"paper_id": sample.sample_id, "split": answer["split"], "field": meta["field"],
                     "citation_count": sample.citation_count, "citation_bin": meta["citation_bin"],
                     "title": sample.title, "year": sample.year, "generated_text": answer["generated_text"],
                     **scored})
        details.append({"paper_id": sample.sample_id, "finish_reason": answer["finish_reason"], **detail})
        if meta["citation_bin"] not in BIN_ORDER:
            raise ValueError(f"Unknown citation bin {meta['citation_bin']!r}: {sample.sample_id}")
    scored_path, detail_path = out / "scored.tsv.gz", out / "matches.jsonl.gz"
    with gzip.open(scored_path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=SCORED_COLUMNS, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with gzip.open(detail_path, "wt", encoding="utf-8") as sink:
        for detail in details:
            sink.write(json.dumps(detail, ensure_ascii=False) + "\n")
    splits = defaultdict(list)
    for row in rows:
        splits[row["split"]].append(row)
    by_split = {name: rates(splits[name]) for name in ("train", "validation", "test")}
    levels = Counter(m["match_level"].split("_")[0] for d in details for m in d["matches"])
    summary = {"status": "completed", "scoring_protocol": SCORING_PROTOCOL, "n_papers": len(rows),
               "answers": str(answers_path), "answers_sha256": sha256(answers_path),
               "generation_settings": progress["settings"], "generation_finish_reasons": progress.get("finish_reasons"),
               "scored_tsv": str(scored_path), "scored_sha256": sha256(scored_path),
               "matches_jsonl": str(detail_path), "matches_sha256": sha256(detail_path),
               "overall": rates(rows), "by_split": by_split,
               "by_citation_bin": {b: rates([r for r in rows if r["citation_bin"] == b]) for b in BIN_ORDER},
               "match_levels": dict(sorted(levels.items())), "label_rule": label_rule(by_split),
               "upstream_check": upstream_check(rows) if config["dataset"].get("limit") is None else {"status": "skipped_limited_run"}}
    write_json(out / "summary.json", summary)
    return summary
