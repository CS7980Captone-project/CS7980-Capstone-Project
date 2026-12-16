"""Minimal adaptation of DUA's released sample schema, without author answers.

Reference: dua/sampling/stratified.py and dua/probing/prompts.py.
The frozen release is the input; no upstream modules are imported.
"""
import csv
import gzip
import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Sample:
    sample_id: str
    title: str
    year: int
    citation_count: int

    @property
    def target(self):
        return float(np.log1p(self.citation_count))


def _integer(value, field, minimum=0):
    try:
        number = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError(f"Invalid {field}: {value!r}") from exc
    if not number.is_finite() or number != number.to_integral_value():
        raise ValueError(f"{field} must be a finite integer: {value!r}")
    if number < minimum or number > np.iinfo(np.int64).max:
        raise ValueError(f"{field} out of range: {value!r}")
    return int(number)


def load_samples(path, limit=None):
    path = Path(path)
    if limit is not None and (not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    opener = gzip.open if path.suffix == ".gz" else open
    samples = []
    seen = set()
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        columns = set(reader.fieldnames or [])
        id_column = "sample_id" if "sample_id" in columns else "paper_id"
        citation_column = "citation_count" if "citation_count" in columns else "citations"
        required = {id_column, citation_column, "title", "year"}
        if not required <= columns:
            raise ValueError(f"Missing sample columns: {sorted(required - columns)}")
        for row in reader:
            sample_id = (row[id_column] or "").strip()
            title = (row["title"] or "").strip()
            if not sample_id or sample_id in seen:
                raise ValueError(f"Missing or duplicate sample_id: {sample_id!r}")
            if not title:
                raise ValueError(f"Missing title: {sample_id}")
            sample = Sample(sample_id, title, _integer(row["year"], "year", 1),
                            _integer(row[citation_column], "citation_count"))
            seen.add(sample_id)
            samples.append(sample)
    # Validate the complete source before taking a development subset.
    if limit is not None:
        samples = samples[:limit]
    if not samples:
        raise ValueError("Sample file is empty")
    return samples


def make_splits(samples, train=0.7, validation=0.15, test=0.15, seed=42):
    fractions = [train, validation, test]
    if not all(math.isfinite(x) and 0 < x < 1 for x in fractions):
        raise ValueError("Split fractions must be finite and between 0 and 1")
    if not math.isclose(sum(fractions), 1.0, abs_tol=1e-9):
        raise ValueError("Split fractions must sum to one")
    ids = sorted(s.sample_id for s in samples)
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample IDs")
    random.Random(seed).shuffle(ids)
    n_train = int(len(ids) * train)
    n_validation = int(len(ids) * validation)
    split = {"train": ids[:n_train],
             "validation": ids[n_train:n_train + n_validation],
             "test": ids[n_train + n_validation:]}
    validate_splits(split, ids)
    return split


def validate_splits(split, ids, require_evaluable=True):
    if set(split) != {"train", "validation", "test"}:
        raise ValueError("Expected train/validation/test split keys")
    flat = [pid for name in ("train", "validation", "test") for pid in split[name]]
    if len(flat) != len(set(flat)) or set(flat) != set(ids):
        raise ValueError("Split IDs overlap or do not exactly cover samples")
    if require_evaluable and any(len(split[name]) < 2 for name in split):
        raise ValueError("Each split needs at least two samples for evaluation")


def subset_splits(splits, samples):
    """Development subsets/shards inherit membership from the complete dataset."""
    ids = {s.sample_id for s in samples}
    result = {name: [pid for pid in members if pid in ids] for name, members in splits.items()}
    validate_splits(result, ids, require_evaluable=False)
    return result


def data_fingerprint(samples):
    payload = json.dumps([asdict(s) for s in samples], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
