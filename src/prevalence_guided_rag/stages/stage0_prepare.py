"""CPU-only preparation; never performs a model forward or implicit download."""
import csv
import gzip
import hashlib
import os
import platform
import sys

from ..artifacts import environment_versions, write_json
from ..config import resolve_path
from ..data import data_fingerprint, load_samples
from ..models import checkpoint_files, load_tokenizer
from ..prompts import prompt_fingerprint, prompt_token_ids, token_fingerprint


def dataset_identity(config):
    path = resolve_path(config["dataset"]["path"])
    samples = load_samples(path)
    expected = config["dataset"].get("expected_count")
    if expected is not None and len(samples) != expected:
        raise ValueError(f"Source has {len(samples)} samples; expected {expected}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as source:
        fields = csv.DictReader(source).fieldnames
    return samples, {"rows": len(samples), "unique_ids": len({s.sample_id for s in samples}),
                     "fields": fields, "file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                     "data_sha256": data_fingerprint(samples)}


def preflight_prompts(config, tokenizer, samples):
    rows = []
    for sample in samples:
        ids = prompt_token_ids(tokenizer, sample)
        if not ids:
            raise ValueError(f"Empty prompt: {sample.sample_id}")
        rows.append({"sample_id": sample.sample_id, "length": len(ids), "sha256": token_fingerprint(ids)})
    maximum = max(r["length"] for r in rows)
    limit = config["extraction"]["max_prompt_tokens"]
    bad = [r for r in rows if r["length"] > limit]
    if bad:
        raise ValueError(f"No truncation allowed; {len(bad)} prompts exceed {limit}: {bad[:5]}")
    return {"prompt_sha256": prompt_fingerprint(tokenizer), "maximum_length": maximum, "rows": rows}


def prepare(config, output, download=None):
    samples, identity = dataset_identity(config)
    report = {"dataset": identity, "environment": environment_versions(),
              "python": sys.executable, "platform": platform.platform(),
              "HF_HOME": os.environ.get("HF_HOME"), "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
              "model": config["model"], "config_status": "unchecked", "tokenizer_status": "unchecked",
              "weight_status": "unchecked", "gpu_forward_status": "not_run"}
    try:
        report["weight_status"] = "failed"
        files = checkpoint_files(config["model"], download)
        report["weights"] = files
        report["weight_status"] = "complete" if files["complete"] else "incomplete"
        from transformers import AutoConfig
        report["config_status"] = "failed"
        model_config = AutoConfig.from_pretrained(files["snapshot"], local_files_only=True)
        report["config_status"] = "passed"
        text = getattr(model_config, "text_config", model_config)
        report["text_config"] = {"n_blocks": text.num_hidden_layers, "hidden_dim": text.hidden_size,
                                 "max_position_embeddings": text.max_position_embeddings}
        report["tokenizer_status"] = "failed"
        tokenizer = load_tokenizer(config["model"])
        report["prompts"] = preflight_prompts(config, tokenizer, samples)
        report["tokenizer_status"] = "passed"
        if report["prompts"]["maximum_length"] > text.max_position_embeddings:
            raise ValueError("Prompt exceeds model context length")
        report["status"] = "ready_offline" if files["complete"] else "weights_missing"
    except Exception as exc:
        report["status"] = "blocked"
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
    write_json(resolve_path(output), report)
    return report
