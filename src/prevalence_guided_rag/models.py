"""Small HF loader adapted from DUA Stage 1; no generation or quantization."""
import hashlib
import platform
import json
from pathlib import Path


def local_model_fingerprint(path):
    """Hash checkpoint files so local weight/tokenizer changes invalidate resume."""
    root = Path(path)
    if not root.is_dir():
        return None
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*")):
        if file.is_file() and file.suffix in {".json", ".safetensors", ".bin", ".model", ".txt"}:
            digest.update(str(file.relative_to(root)).encode())
            with file.open("rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
    return digest.hexdigest()


def cached_snapshot(spec):
    """Use a local snapshot path even for tokenizers with incidental Hub lookups."""
    root = Path(spec["name_or_path"])
    if root.is_dir():
        return root
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(spec["name_or_path"], "config.json", revision=spec.get("revision"),
                                local_files_only=True)).parent


def load_tokenizer(spec):
    from transformers import AutoTokenizer
    common = {"revision": spec.get("revision"), "local_files_only": spec.get("local_files_only", True),
              "trust_remote_code": False}
    root = cached_snapshot(spec)
    adapter = spec.get("adapter", "hf_causal")
    if adapter == "mistral3_tekken":
        from transformers import MistralCommonTokenizer
        file = root / "tekken.json"
        tokenizer = MistralCommonTokenizer(tokenizer_path=file, padding_side="right")
        tokenizer.pgr_identity = hashlib.sha256(file.read_bytes()).hexdigest()
    elif adapter == "hf_causal":
        tokenizer = AutoTokenizer.from_pretrained(str(root), **common)
        if tokenizer.pad_token_id is None:
            if tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer needs a pad or EOS token")
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "right"
    else:
        raise ValueError(f"Unsupported model adapter: {adapter}")
    tokenizer.pgr_adapter = adapter
    return tokenizer


def verify_placement(model, require_single_gpu=False):
    devices = sorted({str(p.device) for p in model.parameters()})
    mapping = {k: str(v) for k, v in getattr(model, "hf_device_map", {}).items()}
    if require_single_gpu and (devices != ["cuda:0"] or any(v in {"cpu", "disk", "meta"} for v in mapping.values())):
        raise RuntimeError(f"Pure single GPU placement required: devices={devices}, hf_device_map={mapping}")
    return {"parameter_devices": devices, "hf_device_map": mapping}


def load_model(spec):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, Mistral3ForConditionalGeneration

    dtype_name = spec.get("dtype", "bfloat16")
    if dtype_name not in {"float32", "float16", "bfloat16"}:
        raise ValueError(f"Unsupported compute dtype: {dtype_name}")
    common = {"revision": spec.get("revision"),
              "trust_remote_code": spec.get("trust_remote_code", False),
              "local_files_only": spec.get("local_files_only", True)}
    if common["trust_remote_code"]:
        raise ValueError("This pipeline uses built-in adapters only")
    # Resolve a remote alias once, then use the same commit for model and tokenizer.
    root = cached_snapshot(spec)
    resolved_config = AutoConfig.from_pretrained(str(root), **common)
    resolved_commit = getattr(resolved_config, "_commit_hash", None)
    if not Path(spec["name_or_path"]).is_dir():
        if root.name != spec.get("revision"):
            raise ValueError("Cached snapshot does not match the fixed revision")
        resolved_commit = root.name
    if resolved_commit is not None:
        common["revision"] = resolved_commit
    tokenizer = load_tokenizer({**spec, "revision": common["revision"]})
    adapter = spec.get("adapter", "hf_causal")
    if adapter == "mistral3_tekken" and resolved_config.model_type != "mistral3":
        raise ValueError("mistral3_tekken requires a mistral3 checkpoint")
    if adapter == "hf_causal" and resolved_config.model_type == "mistral3":
        raise ValueError("Mistral3 requires the explicit mistral3_tekken adapter")
    cls = Mistral3ForConditionalGeneration if adapter == "mistral3_tekken" else AutoModelForCausalLM
    model = cls.from_pretrained(
        str(root), torch_dtype=getattr(torch, dtype_name),
        device_map=spec.get("device_map", "auto"),
        attn_implementation=spec.get("attention_backend", "sdpa"), **common,
    )
    model.eval()
    model.requires_grad_(False)
    placement = verify_placement(model, spec.get("require_single_gpu", False))
    text_config = getattr(model.config, "text_config", model.config)
    resolved = resolved_commit or getattr(model.config, "_commit_hash", None)
    if resolved is None:
        resolved = getattr(text_config, "_commit_hash", None)
    tokenizer_revision = getattr(tokenizer, "init_kwargs", {}).get("_commit_hash") or resolved_commit
    provenance = {
        "model": spec["name_or_path"], "revision_requested": spec.get("revision"),
        "revision_resolved": resolved, "tokenizer_revision": tokenizer_revision,
        "local_checkpoint_sha256": local_model_fingerprint(spec["name_or_path"]),
        "dtype": dtype_name, "device_map": spec.get("device_map", "auto"),
        "adapter": adapter, "attention_backend": spec.get("attention_backend", "sdpa"),
        "attention_backend_resolved": getattr(getattr(model.config, "text_config", model.config), "_attn_implementation", None),
        "placement": placement, "model_class": type(model).__name__,
        "final_layer_semantics": "HF tuple final entry includes final text decoder normalization",
        "trust_remote_code": common["trust_remote_code"],
        "n_blocks": int(text_config.num_hidden_layers), "hidden_dim": int(text_config.hidden_size),
        "hardware": {"platform": platform.platform(), "python": platform.python_version(),
                     "cuda_version": torch.version.cuda,
                     "devices": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]},
    }
    return model, tokenizer, provenance


def checkpoint_files(spec, download=None):
    """Resolve only HF shards named by the index, never consolidated + HF copies.

    download=None is entirely offline. 'metadata' and 'weights' are explicit
    online preparation operations; callers must obtain resource authorization.
    """
    import struct
    from huggingface_hub import hf_hub_download, list_repo_files, snapshot_download

    root = Path(spec["name_or_path"])
    local = root.is_dir()
    revision = spec.get("revision")
    if download and not local:
        names = list_repo_files(spec["name_or_path"], revision=revision)
        metadata = [n for n in names if n in {
            "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
            "special_tokens_map.json", "vocab.json", "merges.txt", "tekken.json",
            "chat_template.jinja", "model.safetensors.index.json"}]
        root = Path(snapshot_download(spec["name_or_path"], revision=revision, allow_patterns=metadata))
    elif not local:
        root = Path(hf_hub_download(spec["name_or_path"], "config.json", revision=revision,
                                    local_files_only=True)).parent
    index = root / "model.safetensors.index.json"
    shards = sorted(set(json.loads(index.read_text())["weight_map"].values())) if index.exists() else ["model.safetensors"]
    if any(Path(n).name != n or not n.endswith(".safetensors") for n in shards):
        raise ValueError("Invalid safetensors index filenames")
    if download == "weights" and not local:
        for name in shards:
            hf_hub_download(spec["name_or_path"], name, revision=revision)
    missing, invalid = [], []
    for name in shards:
        file = root / name
        if not file.is_file():
            missing.append(name)
            continue
        try:
            # Validate the complete byte extent without mapping/loading weight tensors.
            with file.open("rb") as stream:
                length = struct.unpack("<Q", stream.read(8))[0]
                if length > 100_000_000:
                    raise ValueError("Oversize safetensors header")
                header = json.loads(stream.read(length))
            extent = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
            if file.stat().st_size != 8 + length + extent:
                raise ValueError("Truncated or unexpected weight extent")
            if index.exists():
                expected = {k for k, v in json.loads(index.read_text())["weight_map"].items() if v == name}
                if not expected <= set(header):
                    raise ValueError("Index tensor missing from shard")
        except (OSError, ValueError, KeyError, struct.error) as exc:
            invalid.append({"file": name, "reason": str(exc)})
    return {"snapshot": str(root), "revision": revision, "shards": shards,
            "missing": missing, "invalid": invalid, "complete": not missing and not invalid}
