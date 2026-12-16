"""Train-only CV selection strategy for the shared layerwise probe engine.

Only this module knows about folds. Artifact acceptance, layer parameters,
validation selection, prediction, locking and test evaluation stay shared.
"""
import time

import numpy as np
from sklearn.model_selection import KFold

from .artifacts import manifest_fingerprint, write_json
from .probe_checkpoints import (CorruptProbeCheckpoint, SafeProbeStop, atomic_csv,
                                commit_record, load_record, read_json)

PROTOCOL = "train_only_kfold_v1"


def normalize_cv(settings):
    defaults = {"n_splits": 5, "shuffle": True, "random_state": 42,
                "prior_test_results_observed": True}
    unknown = set(settings) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown CV settings: {sorted(unknown)}")
    result = {**defaults, **settings}
    if (type(result["n_splits"]) is not int or result["n_splits"] != 5
            or result["shuffle"] is not True
            or type(result["random_state"]) is not int
            or not 0 <= result["random_state"] < 2**32
            or type(result["prior_test_results_observed"]) is not bool):
        raise ValueError("CV requires five shuffled folds, a uint32 seed and an explicit test-history boolean")
    return result


def make_folds(manifest, settings):
    """Sort IDs before KFold so temporary HDF5 row order cannot define folds."""
    ids = sorted(manifest["splits"]["train"])
    if len(ids) != len(set(ids)) or len(ids) < 2 * settings["n_splits"]:
        raise ValueError("CV needs unique train IDs and at least two held-out rows per fold")
    membership = {}
    splitter = KFold(n_splits=5, shuffle=True, random_state=settings["random_state"])
    for fold, (_, held_out) in enumerate(splitter.split(ids)):
        membership.update({ids[int(i)]: fold for i in held_out})
    return {"schema_version": 1, "protocol": PROTOCOL, "settings": settings,
            "outer_splits": manifest["splits"], "sorted_train_sample_ids": ids,
            "validation_fold_by_sample_id": membership,
            "alpha_selection": "mean fold R2, then mean fold Spearman, then lowest alpha",
            "std_definition": "sample standard deviation, ddof=1; descriptive, not a confidence interval"}


def persist_folds(output, plan):
    path = output / "folds.json"
    if path.exists():
        if read_json(path) != plan:
            raise CorruptProbeCheckpoint("Persisted CV folds changed")
    else:
        write_json(path, plan)
    path = output / "outer_splits.json"
    if path.exists():
        if read_json(path) != plan["outer_splits"]:
            raise CorruptProbeCheckpoint("Persisted outer splits changed")
    else:
        write_json(path, plan["outer_splits"])


def fold_spec(plan, train_ids, fold):
    membership = plan["validation_fold_by_sample_id"]
    if len(train_ids) != len(set(train_ids)) or set(train_ids) != set(membership):
        raise ValueError("CV feature rows must exactly cover the original train IDs")
    held = np.array([i for i, pid in enumerate(train_ids) if membership[pid] == fold], dtype=int)
    fit = np.array([i for i, pid in enumerate(train_ids) if membership[pid] != fold], dtype=int)
    return fit, held, {"fold_index": fold,
                       "fold_train_ids_sha256": manifest_fingerprint(sorted(train_ids[i] for i in fit)),
                       "fold_validation_ids_sha256": manifest_fingerprint(sorted(train_ids[i] for i in held)),
                       "n_fold_train": len(fit), "n_fold_validation": len(held)}


def fold_path(output, layer, alpha_index, fold):
    return output / "cv" / f"layer_{layer}" / f"alpha_{alpha_index}" / f"fold_{fold}.json"


def checked_fold(path, identity_sha, expected):
    record = load_record(path, identity_sha)
    if record is None:
        return None
    if any(record.get(k) != v for k, v in expected.items()):
        raise CorruptProbeCheckpoint(f"CV layer/alpha/fold identity mismatch: {path}")
    scores = record.get("validation", {})
    for metric in ("r2", "spearman"):
        value = scores.get(metric)
        if value is not None and (type(value) not in (int, float) or not np.isfinite(value)):
            raise CorruptProbeCheckpoint(f"Invalid CV score: {path}")
    if scores.get("r2") is None:
        raise CorruptProbeCheckpoint(f"Undefined CV R2 cannot select alpha: {path}")
    if record.get("fit_and_score_seconds", -1) < 0:
        raise CorruptProbeCheckpoint(f"Invalid CV timing: {path}")
    return record


def summarize(alpha, records):
    result = {"alpha": float(alpha)}
    for metric in ("r2", "spearman"):
        values = [r["validation"][metric] for r in records]
        defined = all(v is not None for v in values)
        result[metric] = float(np.mean(values)) if defined else None
        result[f"std_{metric}"] = float(np.std(values, ddof=1)) if defined else None
        result[f"{metric}_status"] = "defined" if defined else "undefined_fold_score"
    return result


def choose_alpha(candidates):
    def key(c):
        if c["r2"] is None:
            raise ValueError("Every alpha needs all fold R2 scores defined")
        return (c["r2"], c["spearman"] if c["spearman"] is not None else -np.inf, -c["alpha"])
    return max(candidates, key=key)["alpha"]


def select_cv_probe(X_train, y_train, train_ids, X_validation, y_validation, alphas, *,
                    output, layer, plan, identity_sha, build_model, score, stop, on_fold):
    """Fold fits cannot access outer validation/test. Refit winner on full train."""
    candidates, records = [], []
    specs = [fold_spec(plan, train_ids, fold) for fold in range(5)]
    plan_sha = manifest_fingerprint(plan)
    for alpha_index, alpha in enumerate(sorted(alphas)):
        alpha_records = []
        for fold in range(5):
            if stop.requested:
                raise SafeProbeStop()
            fit, held, spec = specs[fold]
            expected = {"layer_index": layer, "alpha": alpha, **spec,
                        "fold_plan_sha256": plan_sha, "fit_split": "fold_train_only"}
            path = fold_path(output, layer, alpha_index, fold)
            record = checked_fold(path, identity_sha, expected)
            if record is None:
                started = time.monotonic()
                try:
                    model = build_model(alpha)
                    model.fit(X_train[fit], y_train[fit])
                    scores = score(y_train[held], model.predict(X_train[held]))
                    if scores["r2"] is None:
                        raise ValueError("A CV held-out fold has constant targets; protocol cannot select alpha")
                except Exception as exc:
                    write_json(output / "cv_failures" / f"layer_{layer}_alpha_{alpha_index}_fold_{fold}.json",
                               {"identity_sha256": identity_sha, **expected, "status": "failed",
                                "error": {"type": type(exc).__name__, "message": str(exc)}})
                    raise
                record = commit_record(path, {"identity_sha256": identity_sha, **expected,
                                       "validation": scores, "fit_and_score_seconds": time.monotonic() - started,
                                       "fit_split": "fold_train_only",
                                       "n_iter": getattr(model.named_steps["ridge"], "n_iter_", np.array([])).tolist()})
                del model
                source = "fitted"
            else:
                source = "checkpoint"
            alpha_records.append(record)
            records.append(record)
            on_fold(source, record)
        candidates.append(summarize(alpha, alpha_records))
    if stop.requested:
        raise SafeProbeStop()
    alpha = choose_alpha(candidates)
    started = time.monotonic()
    model = build_model(alpha)
    model.fit(X_train, y_train)
    refit_seconds = time.monotonic() - started
    validation = score(y_validation, model.predict(X_validation))
    return (model, alpha, validation), candidates, {
        "full_train_refit_seconds": refit_seconds,
        "cv_fold_fit_and_score_seconds": sum(r["fit_and_score_seconds"] for r in records)}


def validate_layer_folds(output, layer, alphas, plan, identity_sha):
    ids = plan["sorted_train_sample_ids"]
    specs = [fold_spec(plan, ids, fold)[2] for fold in range(5)]
    plan_sha = manifest_fingerprint(plan)
    candidates = []
    for ai, alpha in enumerate(sorted(alphas)):
        records = []
        for fold in range(5):
            spec = specs[fold]
            expected = {"layer_index": layer, "alpha": alpha, **spec,
                        "fold_plan_sha256": plan_sha, "fit_split": "fold_train_only"}
            record = checked_fold(fold_path(output, layer, ai, fold), identity_sha, expected)
            if record is None:
                raise CorruptProbeCheckpoint("Completed CV layer is missing fold checkpoints")
            records.append(record)
        candidates.append(summarize(alpha, records))
    return candidates


def export_cv_scores(output, identity_sha):
    """Committed fold JSON is authoritative, including an interrupted partial run."""
    rows = []
    for path in sorted((output / "cv").glob("layer_*/alpha_*/fold_*.json")):
        r = load_record(path, identity_sha)
        rows.append({k: r[k] for k in ("layer_index", "alpha", "fold_index", "n_fold_train",
                                      "n_fold_validation", "fit_and_score_seconds", "status")} | r["validation"])
    if rows:
        rows.sort(key=lambda r: (r["layer_index"], r["alpha"], r["fold_index"]))
        atomic_csv(output / "cv_fold_scores.csv", list(rows[0]), rows)


def export_cv_candidates(output, trained):
    rows = [{"layer_index": r["layer_index"], **c, "selected_by_cv": c["alpha"] == r["alpha"]}
            for r in trained for c in r["candidates"]]
    if rows:
        atomic_csv(output / "cv_candidates.csv", list(rows[0]), rows)
