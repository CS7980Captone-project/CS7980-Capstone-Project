"""Build an HF *fast* tokenizer for Mistral-Small-3.2 from the cached snapshot, and check it token by token
against mistral-common (Mistral's reference encoder). CPU, ~1-2 min, offline.

Why: this transformers version loads the 2506 checkpoint with mistral-common's tokenizer, which has no offset
mappings (the scripts need them to find '?' and the subject) and here fails on an import. This converts the
snapshot's tekken.json (or tokenizer.json, if present) into a PreTrainedTokenizerFast with a chat template, then
encodes the experiment prompts both ways; the tokenizer is written only if the prompts without tools match exactly.

    export HF_HOME=<the cache that holds the weights>
    python tools/make_mistral_tokenizer.py              # -> /scratch/$USER/tokenizers/<model name>
    export KS_TOKENIZER=/scratch/$USER/tokenizers/Mistral-Small-3.2-24B-Instruct-2506
The prompts checked are this package's (common/prompts.py, the paper prompts).
It also reports whether the snapshot has the HF-format weights (model-*.safetensors) that lm_compat loads.
"""

from __future__ import annotations

import argparse
import base64
import glob
import json
import os
import sys

FALLBACK_TEMPLATE = (
    "{{- bos_token }}"
    "{%- if messages[0]['role'] == 'system' %}"
    "{{- '[SYSTEM_PROMPT]' + messages[0]['content'] + '[/SYSTEM_PROMPT]' }}"
    "{%- set msgs = messages[1:] %}"
    "{%- else %}{%- set msgs = messages %}{%- endif %}"
    "{%- for m in msgs %}"
    "{%- if m['role'] == 'user' %}"
    "{%- if tools and loop.last %}{{- '[AVAILABLE_TOOLS]' + (tools | tojson) + '[/AVAILABLE_TOOLS]' }}{%- endif %}"
    "{{- '[INST]' + m['content'] + '[/INST]' }}"
    "{%- elif m['role'] == 'assistant' %}{{- m['content'] + eos_token }}"
    "{%- endif %}"
    "{%- endfor %}"
)


def snapshot(model):
    if os.path.isdir(model):
        return model
    home = os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface"))
    base = os.path.join(home, "hub", "models--" + model.replace("/", "--"))
    ref = os.path.join(base, "refs", "main")
    if os.path.exists(ref):
        return os.path.join(base, "snapshots", open(ref).read().strip())
    snaps = sorted(glob.glob(os.path.join(base, "snapshots", "*")))
    if not snaps:
        sys.exit(f"no snapshot of {model} under {home}/hub (set HF_HOME, or M=<model folder>)")
    return snaps[-1]


def convert_tekken(path):
    """tekken.json -> PreTrainedTokenizerFast (byte-level BPE, tiktoken semantics)."""
    try:
        from transformers.integrations.mistral import convert_tekken_tokenizer
        tok = convert_tekken_tokenizer(path)
        print("  converted with transformers.integrations.mistral.convert_tekken_tokenizer")
        return tok
    except Exception as e:                                         # noqa: BLE001
        print(f"  transformers' converter not usable ({e!r}); converting directly")
    from tokenizers import AddedToken, Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    d = json.load(open(path))
    cfg = d["config"]
    nsp = cfg["default_num_special_tokens"]
    V = cfg.get("default_vocab_size", nsp + len(d["vocab"]))
    inner = d["vocab"][:V - nsp]
    b2u = bytes_to_unicode()
    s_of = lambda bs: "".join(b2u[x] for x in bs)
    ranks = {base64.b64decode(t["token_bytes"]): t["rank"] for t in inner}

    def bpe(token, max_rank):
        parts = [bytes([b]) for b in token]
        while True:
            best = None
            for i in range(len(parts) - 1):
                r = ranks.get(parts[i] + parts[i + 1])
                if r is not None and (best is None or r < best[1]):
                    best = (i, r)
            if best is None or best[1] >= max_rank:
                return parts
            i = best[0]
            parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2:]
    vocab = {s_of(k): r + nsp for k, r in ranks.items()}
    merges = []
    for token, r in sorted(ranks.items(), key=lambda x: x[1]):
        if len(token) > 1:
            p = bpe(token, r)
            if len(p) == 2:
                merges.append((s_of(p[0]), s_of(p[1])))
    sp = {t["rank"]: t["token_str"] for t in d.get("special_tokens", [])}
    specials = [sp.get(i, f"<SPECIAL_{i}>") for i in range(nsp)]
    for i, s in enumerate(specials):
        vocab[s] = i
    try:
        model = models.BPE(vocab, merges, ignore_merges=True)
    except TypeError:
        model = models.BPE(vocab, merges)
    t = Tokenizer(model)
    t.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split(Regex(cfg["pattern"]), behavior="isolated"),
                                               pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    t.decoder = decoders.ByteLevel()
    t.add_special_tokens([AddedToken(s, special=True, normalized=False) for s in specials])
    return PreTrainedTokenizerFast(tokenizer_object=t, bos_token="<s>", eos_token="</s>", unk_token="<unk>",
                                   pad_token="<pad>" if "<pad>" in specials else None)


def templates(snap):
    out = []
    p = os.path.join(snap, "chat_template.jinja")
    if os.path.exists(p):
        out.append(("chat_template.jinja", open(p).read()))
    p = os.path.join(snap, "chat_template.json")
    if os.path.exists(p):
        out.append(("chat_template.json", json.load(open(p))["chat_template"]))
    p = os.path.join(snap, "tokenizer_config.json")
    if os.path.exists(p) and json.load(open(p)).get("chat_template"):
        out.append(("tokenizer_config.json", json.load(open(p))["chat_template"]))
    out.append(("built-in v7 template", FALLBACK_TEMPLATE))
    return out


def reference(tekken, system, user, tool):
    from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest
    from mistral_common.protocol.instruct.tool_calls import Function, Tool
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    mt = MistralTokenizer.from_file(tekken)
    tools = None
    if tool is not None:
        f = tool["function"]
        tools = [Tool(function=Function(name=f["name"], description=f["description"], parameters=f["parameters"]))]
    req = ChatCompletionRequest(messages=[SystemMessage(content=system), UserMessage(content=user)], tools=tools)
    return mt.encode_chat_completion(req).tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("LM_MODEL") or "mistralai/Mistral-Small-3.2-24B-Instruct-2506")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    snap = snapshot(a.model)
    files = sorted(os.listdir(snap))
    print(f"snapshot {snap}\n  files: {', '.join(files)}")
    hf_w = any(f.startswith("model") and f.endswith(".safetensors") for f in files)
    print(f"  {'ok  ' if hf_w else 'FAIL'}  HF-format weights (model-*.safetensors) for lm_compat's loader"
          + ("" if hf_w else ": only Mistral-native weights here; download the HF files (see the reply)"))
    tekken = os.path.join(snap, "tekken.json")
    if os.path.exists(os.path.join(snap, "tokenizer.json")):
        from transformers import PreTrainedTokenizerFast
        tok = PreTrainedTokenizerFast(tokenizer_file=os.path.join(snap, "tokenizer.json"), bos_token="<s>",
                                      eos_token="</s>", unk_token="<unk>")
        print("  tokenizer.json found in the snapshot")
    elif os.path.exists(tekken):
        tok = convert_tekken(tekken)
    else:
        sys.exit("neither tokenizer.json nor tekken.json in the snapshot")
    if not os.path.exists(tekken):
        sys.exit("no tekken.json, so no mistral-common reference to check against")

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    from common import prompts as rp
    q = rp.build_question("The Example Subject", 0)
    fc = rp.FORCED_CHOICE_TEMPLATE.format(question=q, option_a=rp._FC_DIRECT, option_b=rp._FC_RETRIEVE)
    cases = [("plain", q, None), ("answer", q + " " + rp.ANSWER_FORMAT["all"], None), ("forced choice", fc, None),
             ("tool", q, rp.SEARCH_TOOL)]
    chosen = None
    for name, tpl in templates(snap):
        tok.chat_template = tpl
        res = []
        for cname, user, tool in cases:
            msgs = [{"role": "system", "content": rp.SYSTEM_MSG}, {"role": "user", "content": user}]
            try:
                text = tok.apply_chat_template(msgs, tools=[tool] if tool else None, tokenize=False,
                                               add_generation_prompt=True)
                mine = tok(text, add_special_tokens=False)["input_ids"]
                ok = mine == reference(tekken, rp.SYSTEM_MSG, user, tool)
            except Exception as e:                                 # noqa: BLE001
                ok, text = False, repr(e)
            res.append((cname, ok, text))
        print(f"  template from {name}: " + ", ".join(f"{c} {'match' if ok else 'DIFFERS'}" for c, ok, _ in res))
        if all(ok for c, ok, _ in res if c != "tool"):
            chosen = (name, res)
            break
        for c, ok, text in res:
            if not ok:
                print(f"     {c}: {text[:300]!r}")
    if chosen is None:
        sys.exit("no template reproduces mistral-common on the prompts without tools: tokenizer NOT written")
    name, res = chosen
    tool_ok = dict((c, ok) for c, ok, _ in res)["tool"]
    print(f"  using the template from {name}; tool prompt {'matches' if tool_ok else 'differs from'} mistral-common"
          + ("" if tool_ok else " (only the p_tool gate uses it; the prompt is shown below)"))
    if not tool_ok:
        print("     " + dict((c, t) for c, _, t in res)["tool"][:500])
    out = a.out or f"/scratch/{os.environ.get('USER', 'user')}/tokenizers/{os.path.basename(a.model.rstrip('/'))}"
    os.makedirs(out, exist_ok=True)
    tok.save_pretrained(out)
    print(f"written: {out}\nnow:  echo 'export LM_TOKENIZER={out}' >> env.sh")


if __name__ == "__main__":
    main()
