"""Freeze global data/splits and model-specific complete token identities."""
import json
import re

from ..artifacts import manifest_fingerprint, write_json
from ..config import resolve_path
from ..data import make_splits, subset_splits
from ..hidden_states import resolve_layers
from ..models import load_tokenizer, local_model_fingerprint, cached_snapshot
from .stage0_prepare import dataset_identity, preflight_prompts


def freeze_plan(config, tokenizer=None, architecture=None, output=None):
    samples, identity = dataset_identity(config)
    spec = config["model"]
    local_hash = local_model_fingerprint(resolve_path(spec["name_or_path"]))
    if local_hash is None and not re.fullmatch(r"[0-9a-f]{40}", str(spec.get("revision", ""))):
        raise ValueError("Plan requires a fixed 40-character model revision")
    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(spec)
    if architecture is None:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(str(cached_snapshot(spec)), local_files_only=True)
        text = getattr(cfg, "text_config", cfg)
        architecture = {"n_blocks": text.num_hidden_layers, "hidden_dim": text.hidden_size}
    protocol = {k: spec.get(k, default) for k, default in (
        ("name_or_path", None), ("revision", None), ("adapter", "hf_causal"),
        ("dtype", "bfloat16"), ("attention_backend", "sdpa"))}
    protocol["local_checkpoint_sha256"] = local_hash
    plan = {"plan_version": 2, "dataset": identity, "sample_ids": [s.sample_id for s in samples],
            "splits": make_splits(samples, **config["split"]), "split_settings": config["split"],
            "model": protocol, "n_blocks": architecture["n_blocks"], "hidden_dim": architecture["hidden_dim"],
            "layers": resolve_layers(config["extraction"]["layers"], architecture["n_blocks"]),
            "extraction": {k: config["extraction"][k] for k in (
                "batch_size", "max_prompt_tokens", "storage_dtype")},
            "prompts": preflight_prompts(config, tokenizer, samples),
            "representation": "HF hidden_states[block_index+1]; final entry normalized; embedding excluded",
            "target": "log1p(citation_count)", "shard_count": config.get("sharding", {}).get("count", 1)}
    if type(plan["shard_count"]) is not int or plan["shard_count"] < 1 or plan["shard_count"] > len(samples):
        raise ValueError("Invalid shard count")
    plan["plan_sha256"] = manifest_fingerprint(plan)
    if output:
        path = resolve_path(output)
        if path.exists() and json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Frozen plan mismatch; choose a new output, never overwrite a plan")
        write_json(path, plan)
    return plan


def validate_plan(plan):
    value = {k: v for k, v in plan.items() if k != "plan_sha256"}
    if plan.get("plan_version") != 2 or manifest_fingerprint(value) != plan.get("plan_sha256"):
        raise ValueError("Invalid frozen plan fingerprint/version")
    from ..data import validate_splits
    ids = plan["sample_ids"]
    if len(ids) != len(set(ids)) or len(ids) != plan["dataset"]["rows"]:
        raise ValueError("Invalid global dataset identity")
    validate_splits(plan["splits"], ids)
    rows = plan["prompts"]["rows"]
    if [r["sample_id"] for r in rows] != ids or any(r["length"] < 1 or len(r["sha256"]) != 64 for r in rows):
        raise ValueError("Invalid global prompt identity")
    if type(plan["shard_count"]) is not int or not 1 <= plan["shard_count"] <= len(ids):
        raise ValueError("Invalid global shard plan")


def select_samples(config, plan, shard_index=None):
    validate_plan(plan)
    samples, identity = dataset_identity(config)
    if identity != plan["dataset"] or [s.sample_id for s in samples] != plan["sample_ids"]:
        raise ValueError("Frozen plan source mismatch")
    selected = samples
    limit = config["dataset"].get("limit")
    if limit is not None:
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer")
        selected = selected[:limit]
    if shard_index is not None:
        if limit is not None or type(shard_index) is not int or not 0 <= shard_index < plan["shard_count"]:
            raise ValueError("Shard index out of range, or combined with development limit")
        selected = [s for i, s in enumerate(samples) if i % plan["shard_count"] == shard_index]
    elif plan["shard_count"] != 1:
        raise ValueError("Sharded plan requires an explicit shard index")
    return selected, subset_splits(plan["splits"], selected)
