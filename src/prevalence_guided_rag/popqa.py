"""PopQA rows and the decided correctness rule (plan 2).

Correct = after lowercasing, stripping punctuation and collapsing spaces on both sides, any
possible_answers alias occurs in the reply (the Mallen et al. 2023 substring rule, normalized).
"""
import csv
import json
import re
import unicodedata
from pathlib import Path

FIELDS = ["id", "subj", "prop", "obj", "s_pop", "o_pop", "question", "possible_answers"]


def load_popqa(path, limit=None):
    csv.field_size_limit(10**7)
    with Path(path).open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    if not rows or not set(FIELDS) <= set(rows[0]):
        raise ValueError("PopQA file lacks required columns")
    seen, out = set(), []
    for row in rows:
        if not row["id"] or row["id"] in seen:
            raise ValueError(f"Missing or duplicate PopQA id: {row['id']!r}")
        seen.add(row["id"])
        answers = json.loads(row["possible_answers"])
        if not isinstance(answers, list) or not answers or not all(isinstance(a, str) and a.strip() for a in answers):
            raise ValueError(f"Invalid possible_answers: {row['id']}")
        if not row["question"].strip():
            raise ValueError(f"Empty question: {row['id']}")
        s_pop = int(row["s_pop"]) if row["s_pop"].strip().lstrip("-").isdigit() else None
        out.append({"id": row["id"], "question": row["question"], "answers": answers, "prop": row["prop"],
                    "subj": row["subj"], "obj": row["obj"], "s_pop": s_pop,
                    "o_pop": int(row["o_pop"]) if row["o_pop"].strip().lstrip("-").isdigit() else None,
                    "s_pop_flag": "missing" if s_pop is None else "nonpositive" if s_pop <= 0 else ""})
    return out[:limit] if limit else out


def normalize(text):
    text = unicodedata.normalize("NFKC", text).lower()
    text = "".join(" " if unicodedata.category(c).startswith("P") else c for c in text)
    return " ".join(text.split())


def is_correct(reply, answers, word_boundary=False):
    """Return (correct, first matching alias) under the decided normalized-substring rule.

    word_boundary=True is a stricter sensitivity variant only (e.g. alias "pol" no longer matches "police").
    """
    target = normalize(reply)
    if word_boundary:
        target = " " + target + " "
    for alias in answers:
        key = normalize(alias)
        if key and ((" " + key + " ") if word_boundary else key) in target:
            return True, alias
    return False, None
