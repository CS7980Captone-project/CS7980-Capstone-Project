"""The three models and how they are loaded.

    qwen      Qwen/Qwen3-32B                                   64 decoder layers
    llama     meta-llama/Llama-3.3-70B-Instruct                80
    mistral   mistralai/Mistral-Small-3.2-24B-Instruct-2506    40    a text + vision checkpoint: its text model alone
                                                                     is loaded (a plain causal LM), so that
                                                                     model.model.layers, lm_head and LoRA work as for
                                                                     the other two
Layer constants were chosen for Qwen3-32B (64 layers); qL maps them to the same relative depth of another model. A
probe's main layer is never mapped: it is read from the model's own run folder (common.probes.main_layer).
Local copies: --model_path (or KS_MODEL_PATH) for the weights, --tokenizer (or KS_TOKENIZER) for a tokenizer kept in
another folder. Mistral's prompts are written out as ids (common.builder), with the tokenizer of the model's own folder,
as in the reported runs: leave --tokenizer unset for Mistral on this dataset.
Differences from the reported base runs: Mistral was loaded there as the full text + vision model
(Mistral3ForConditionalGeneration), here as its text model; Llama was spread with device_map="auto", here put on one GPU.
Neither changes what is computed."""

from __future__ import annotations

import os
import re
import sys

MODELS = {"qwen": dict(hf="Qwen/Qwen3-32B", layers=64, tool_token="<tool_call>"),
          "llama": dict(hf="meta-llama/Llama-3.3-70B-Instruct", layers=80, tool_token=None),   # no single tool token
          "mistral": dict(hf="mistralai/Mistral-Small-3.2-24B-Instruct-2506", layers=40, tool_token="[TOOL_CALLS]")}
QWEN_LAYERS = 64


def qL(l: int, model: str) -> int:
    """Qwen3-32B layer l -> the same relative depth in `model` (hidden_states index 0..n)."""
    n = MODELS[model]["layers"]
    return int(min(n, max(0, round(l * n / QWEN_LAYERS))))


def model_path(a) -> str:
    return getattr(a, "model_path", None) or os.environ.get("KS_MODEL_PATH") or MODELS[a.model]["hf"]


def setup(a):
    """Model-specific settings of the shared modules; call once before building prompts."""
    from . import prompts
    prompts.TOOL_CALL_TOKEN = MODELS[a.model]["tool_token"]


LLAMA_DATE = "26 Jul 2024"      # the date in the Llama-3 system header, fixed as in the reported runs (llama_run.py)


def load_tokenizer(a):
    """The tokenizer. For llama the chat template gets a fixed date and lists the tools in the system block
    (tools_in_user_message=False), as llama_run.py did: every prompt of every experiment goes through this."""
    from functools import partial

    from transformers import AutoTokenizer
    alt = getattr(a, "tokenizer", None) or os.environ.get("KS_TOKENIZER")
    if not alt:
        tok = AutoTokenizer.from_pretrained(model_path(a))
    else:
        _say(f"tokenizer of {model_path(a)} loaded from {alt}")
        if os.path.exists(os.path.join(alt, "tokenizer.json")):
            from transformers import PreTrainedTokenizerFast
            tok = PreTrainedTokenizerFast.from_pretrained(alt)
        else:
            tok = AutoTokenizer.from_pretrained(alt)
    if a.model == "llama":
        tok.apply_chat_template = partial(tok.apply_chat_template, date_string=LLAMA_DATE, tools_in_user_message=False)
    return tok


def load_model(a, attn_implementation=None):
    """The model in bfloat16 on the GPU (not in eval mode: the caller decides). attn_implementation: e.g. "eager" where
    an experiment edits the attention mask."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    name = model_path(a)
    cfg = AutoConfig.from_pretrained(name, trust_remote_code=False)
    if is_multimodal(cfg):
        model = load_text_only(name, cfg, torch.bfloat16, attn_implementation, "cuda")
    else:
        kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16, device_map="cuda", **kw)
    n = int(model.config.num_hidden_layers)
    if n != MODELS[a.model]["layers"]:
        raise RuntimeError(f"{name} has {n} decoder layers, --model {a.model} expects {MODELS[a.model]['layers']}")
    return model


def _say(msg):
    print(f"[models] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- Mistral-3 checkpoint -> text-only causal LM

_MAP = [(re.compile(r"^language_model\.model\."), "model."),      # checkpoints saved before transformers 4.52
        (re.compile(r"^language_model\.lm_head\."), "lm_head."),
        (re.compile(r"^model\.language_model\."), "model."),       # checkpoints saved with transformers >= 4.52
        (re.compile(r"^lm_head\."), "lm_head.")]


def map_key(k: str):
    """Checkpoint key of a Mistral-3 (text + vision) model -> key of the text-only MistralForCausalLM, or None."""
    for pat, rep in _MAP:
        if pat.match(k):
            return pat.sub(rep, k, count=1)
    return None                                   # vision_tower.*, multi_modal_projector.*, model.vision_tower.* ...


def is_multimodal(cfg) -> bool:
    return hasattr(cfg, "text_config") and (hasattr(cfg, "vision_config") or getattr(cfg, "model_type", "") == "mistral3")


def _local_dir(name):
    if os.path.isdir(name):
        return name
    from huggingface_hub import snapshot_download
    return snapshot_download(name, allow_patterns=["*.json", "model*.safetensors"])


def _shards(path):
    import glob
    import json
    idx = os.path.join(path, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx) as f:
            return [os.path.join(path, s) for s in sorted(set(json.load(f)["weight_map"].values()))]
    one = os.path.join(path, "model.safetensors")
    if os.path.exists(one):
        return [one]
    files = sorted(glob.glob(os.path.join(path, "model-*.safetensors")))
    if not files:
        raise FileNotFoundError(f"no HF-format safetensors (model*.safetensors) in {path}; the Mistral-native "
                                "consolidated.safetensors cannot be read by this loader")
    return files


def load_text_only(name, cfg, dtype=None, attn_implementation=None, device="cuda"):
    import contextlib

    import torch
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM

    dtype = dtype or torch.bfloat16
    tcfg = cfg.text_config
    path = _local_dir(name)
    try:
        from transformers.modeling_utils import no_init_weights
    except ImportError:                                            # moved in newer versions
        try:
            from transformers.initialization import no_init_weights
        except ImportError:
            no_init_weights = contextlib.nullcontext
    kw = {"attn_implementation": attn_implementation} if attn_implementation else {}
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        with torch.device(device), no_init_weights():
            model = AutoModelForCausalLM.from_config(tcfg, **kw)
    finally:
        torch.set_default_dtype(old)
    params = dict(model.named_parameters())
    bufs = dict(model.named_buffers())
    want = set(model.state_dict().keys())
    got, skipped = set(), 0
    for fn in _shards(path):
        with safe_open(fn, framework="pt", device=str(device)) as g:
            for k in g.keys():
                nk = map_key(k)
                if nk is None:
                    skipped += 1
                    continue
                if nk not in want:
                    raise KeyError(f"checkpoint tensor {k} -> {nk} has no place in the text model")
                dst = params.get(nk, bufs.get(nk))
                t = g.get_tensor(k)
                if tuple(t.shape) != tuple(dst.shape):
                    raise ValueError(f"{k}: shape {tuple(t.shape)} vs {tuple(dst.shape)}")
                with torch.no_grad():
                    dst.copy_(t.to(dst.dtype))
                got.add(nk)
    missing = want - got
    if "lm_head.weight" in missing and getattr(tcfg, "tie_word_embeddings", False):
        model.tie_weights()
        missing.discard("lm_head.weight")
    if missing:
        raise RuntimeError(f"{len(missing)} text-model tensors not found in the checkpoint, e.g. {sorted(missing)[:5]}")
    try:
        from transformers import GenerationConfig
        model.generation_config = GenerationConfig.from_pretrained(path)
    except Exception:
        pass
    model.config.name_or_path = name
    _say(f"{name}: Mistral-3 checkpoint loaded as text-only {type(model).__name__} "
         f"({len(got)} tensors, {skipped} vision/projector tensors skipped, attention={attn_implementation or 'default'})")
    return model.eval()
