"""Source alignment over shared strict acceptance, or explicit incomplete audit."""
import h5py

from ..artifacts import validate_artifact
from ..config import resolve_path
from ..data import data_fingerprint, make_splits, subset_splits
from ..models import load_tokenizer, local_model_fingerprint
from ..prompts import prompt_fingerprint
from .stage0_prepare import dataset_identity


def check_hidden_states(artifact, config, *, limit=None, expected_count=None, require_full=False, audit=False):
    configured_limit = config["dataset"].get("limit")
    if require_full and (limit is not None or configured_limit is not None):
        raise ValueError("Full runs require dataset.limit: null and no --limit")
    effective_limit = limit if limit is not None else configured_limit
    if effective_limit is not None and (type(effective_limit) is not int or effective_limit < 1):
        raise ValueError("limit must be a positive integer")
    all_samples, identity = dataset_identity(config)
    samples = all_samples[:effective_limit] if effective_limit is not None else all_samples
    artifact = resolve_path(artifact)
    acceptance = validate_artifact(artifact, require_complete=not audit)
    manifest = acceptance["manifest"]
    global_splits = make_splits(all_samples, **config["split"])
    splits = subset_splits(global_splits, samples)
    if manifest["schema_version"] == 1:
        splits = make_splits(samples, **config["split"])
    else:
        plan = manifest["plan"]
        if require_full and manifest["sample_ids"] != plan["sample_ids"]:
            raise ValueError("Full runs require complete global sample order")
        if manifest.get("shard_index") is not None:
            if effective_limit is not None:
                raise ValueError("Shard checks cannot use a development limit")
            index = manifest["shard_index"]
            samples = [s for i, s in enumerate(all_samples) if i % plan["shard_count"] == index]
            splits = subset_splits(global_splits, samples)
        if plan["sample_ids"] != [s.sample_id for s in all_samples] or identity != plan["dataset"]:
            raise ValueError("Global dataset fingerprint differs from frozen plan")
        if plan["splits"] != global_splits:
            raise ValueError("Global split differs from frozen plan")
        for key, default in (("name_or_path", None), ("revision", None), ("adapter", "hf_causal"),
                             ("dtype", "bfloat16"), ("attention_backend", "sdpa")):
            if plan["model"][key] != config["model"].get(key, default):
                raise ValueError(f"Frozen model protocol mismatch: {key}")
        if local_model_fingerprint(config["model"]["name_or_path"]) != plan["model"]["local_checkpoint_sha256"]:
            raise ValueError("Local checkpoint fingerprint differs from frozen plan")
        if prompt_fingerprint(load_tokenizer(config["model"])) != plan["prompts"]["prompt_sha256"]:
            raise ValueError("Current prompt/tokenizer differs from frozen plan")
    if expected_count is not None and len(samples) != expected_count:
        raise ValueError(f"Source has {len(samples)} samples; expected {expected_count}")
    if manifest["sample_ids"] != [s.sample_id for s in samples]:
        raise ValueError("Artifact sample IDs/order do not match source")
    if manifest["data_sha256"] != data_fingerprint(samples):
        raise ValueError("Source data fingerprint mismatch")
    if manifest["splits"] != splits or manifest["split_settings"] != config["split"]:
        raise ValueError("Artifact splits do not match configuration")
    requested = config["extraction"]["layers"]
    layers = list(range(manifest["model"]["n_blocks"])) if requested == "all" else sorted(requested)
    if manifest["layer_indices"] != layers:
        raise ValueError("Artifact layers do not match configuration")
    if manifest["model"]["model"] != config["model"]["name_or_path"]:
        raise ValueError("Artifact model does not match configuration")
    if manifest["model"].get("revision_requested") != config["model"].get("revision"):
        raise ValueError("Artifact model revision does not match configuration")
    for key in ("batch_size", "max_prompt_tokens", "storage_dtype"):
        if manifest["extraction"][key] != config["extraction"][key]:
            raise ValueError(f"Artifact extraction setting mismatch: {key}")
    if audit:
        return {k: v for k, v in acceptance.items() if k != "manifest"}
    with h5py.File(artifact, "r") as h5:
        return {"status": "passed", "artifact": str(artifact), "n_samples": len(samples),
                "hidden_states_shape": list(h5["hidden_states"].shape), "dtype": str(h5["hidden_states"].dtype),
                "split_counts": {name: len(ids) for name, ids in splits.items()},
                "layer_indices": layers, "artifact_manifest_sha256": acceptance["artifact_manifest_sha256"]}
