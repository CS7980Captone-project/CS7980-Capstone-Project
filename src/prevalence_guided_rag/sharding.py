"""Optional independently written shards; merge restores exact global order."""
import copy
from pathlib import Path

import h5py

from .artifacts import HiddenStateStore, build_manifest, manifest_fingerprint, validate_artifact
from .config import resolve_path
from .data import data_fingerprint, load_samples, make_splits


def merge_shards(paths, output, config):
    from .stages.stage3_accept import check_hidden_states
    paths = [resolve_path(p) for p in paths]
    output = resolve_path(output)
    if len(set(paths)) != len(paths) or output in paths:
        raise ValueError("Duplicate shard input or output overlaps input")
    reports = []
    for path in paths:
        check_hidden_states(path, config)
        reports.append(validate_artifact(path))
    if not reports:
        raise ValueError("No shards")
    first = reports[0]["manifest"]
    plan = first.get("plan")
    if plan is None:
        raise ValueError("Legacy artifacts have no global shard identity; cannot merge")
    shard_ids, positions = [], []
    for report in reports:
        m = report["manifest"]
        for key in ("schema_version", "plan", "plan_sha256", "model", "extraction", "environment"):
            if m[key] != first[key]:
                raise ValueError(f"Shard protocol mismatch: {key}")
        if m.get("shard_index") is None:
            raise ValueError("Input is not a shard")
        shard_ids.append(m["shard_index"])
        positions.extend(m["global_indices"])
    if sorted(shard_ids) != list(range(plan["shard_count"])):
        raise ValueError("Duplicate or missing shard indices")
    if sorted(positions) != list(range(len(plan["sample_ids"]))):
        raise ValueError("Duplicate or missing global samples")
    samples = load_samples(resolve_path(config["dataset"]["path"]))
    splits = make_splits(samples, **config["split"])
    manifest = copy.deepcopy(first)
    manifest.update(sample_ids=plan["sample_ids"], data_sha256=data_fingerprint(samples),
                    citation_counts=[s.citation_count for s in samples], splits=splits,
                    global_indices=list(range(len(samples))), shard_index=None,
                    merged_from=sorted(r["artifact_manifest_sha256"] for r in reports))
    with HiddenStateStore(output, samples, splits, manifest) as store:
        for path, report in zip(paths, reports, strict=True):
            with h5py.File(path, "r") as source:
                for row, index in enumerate(report["manifest"]["global_indices"]):
                    store.write_batch([index], source["hidden_states"][row:row + 1],
                                      source["prompt_lengths"][row:row + 1], source["last_token_indices"][row:row + 1])
    return check_hidden_states(output, config, require_full=True)
