"""Hart test, the items and the GPU step.

items  the papers answered wrongly (merged.csv) with 1 to 6 authors. Four options, each an author list ("A, B, C"):
       the paper's own and the author lists of three other papers of the same field with the same number of
       authors, from the same citation bin first (else any bin of the field), no author shared with this paper or
       with another option. If <run_dir>/rjr/items.csv exists (the reported runs), its options are used for these
       papers, so those runs are reproduced.
run    the multiple-choice prompt (the question, the four options as (A)..(D), "Answer with A, B, C or D only."),
       built as the model's base run builds its prompts (common.builder), in the four cyclic orders (the right option
       once in each place); P(right letter) among the four letters, averaged over the orders. Prompts are left-padded
       in batches, with position ids that skip the padding, so a paper's result does not depend on the other prompts
       of its batch. (The reported runs passed no position ids: their probabilities moved slightly with the batch.
       For Mistral they built the prompt with the converted tokenizer's chat template; here it is written as
       V7-Tekken ids, as in the base run.) Resumable.
Writes <run_dir>/hart: items.csv, results.csv (paper_id, p_real, hit_real, mass_real)."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd

from common.builder import Builder
from common.probes import load_table
from common.scoring import normalize

LETTERS = ["A", "B", "C", "D"]
SEED = 3
MAX_AUTHORS = 6


def hdir(a, *p):
    return os.path.join(a.run_dir, "hart", *p)


def build_items(d, seed=SEED):
    """The reported runs' paper branch of rjr.build_items (n_known 0), without the control paper."""
    rng = np.random.default_rng(seed)
    d = d.copy()
    d["names"] = d.authors.map(json.loads)
    d["k"] = d.names.map(len)
    rows = []
    for i, r in d[d.R_any == 0].iterrows():
        if not 1 <= r.k <= MAX_AUTHORS:
            continue
        mine = {normalize(x) for x in r.names}
        cand = d[(d.field == r.field) & (d.k == len(mine)) & (d.index != i)]
        near = cand[cand.citation_bin == r.citation_bin]
        opts, used = [], set(mine)
        for pool in (near, cand):
            for j in rng.permutation(pool.index.to_numpy().copy()):      # a copy: newer pandas returns a read-only view
                nm = {normalize(x) for x in d.names[j]}
                if not (nm & used):
                    opts.append(", ".join(d.names[j]))
                    used |= nm
                if len(opts) == 3:
                    break
            if len(opts) == 3:
                break
        if len(opts) < 3:
            continue
        # the reported runs drew a control paper here (one rng.integers call); the draw is kept so the options match
        ctl = d[(d.field == r.field) & (d.citation_bin == r.citation_bin) & (d.index != i)]
        ctl = ctl[ctl.names.map(lambda n: not ({normalize(x) for x in n} & used))]
        if not len(ctl):
            continue
        rng.integers(len(ctl))
        rows.append(dict(paper_id=r.paper_id, title=r.title, year=r.year, options=json.dumps([", ".join(r.names)] + opts)))
    return pd.DataFrame(rows)


def items(a):
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    os.makedirs(hdir(a), exist_ok=True)
    old = os.path.join(a.run_dir, "rjr", "items.csv")
    if os.path.exists(old):
        it = pd.read_csv(old)
        it = it[it.paper_id.astype(str).isin(set(d.paper_id[d.R_any == 0].astype(str)))][["paper_id", "title", "year", "options"]]
        src = f"options of {old}"
    else:
        it = build_items(d)
        src = "options drawn here"
    it.to_csv(hdir(a, "items.csv"), index=False)
    print(f"{len(it)} papers answered wrongly with options ({int((d.R_any == 0).sum())} answered wrongly in merged.csv), {src}")


def rotations(options):
    """The four cyclic orders -> (ordered options, index of the right one), the right one being options[0]."""
    out = []
    for k in range(4):
        o = options[-k:] + options[:-k] if k else list(options)
        out.append((o, o.index(options[0])))
    return out


def run(a):
    import torch
    from common import models as M
    M.setup(a)
    it = pd.read_csv(hdir(a, "items.csv"))
    rpath = hdir(a, "results.csv")
    done = set(pd.read_csv(rpath).paper_id.astype(str)) if os.path.exists(rpath) else set()
    todo = it[~it.paper_id.astype(str).isin(done)]
    print(f"{len(it)} papers ({len(done)} done)", flush=True)
    tok = M.load_tokenizer(a)
    bld = Builder(tok, a.model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    lab = bld.label_ids(LETTERS)
    lid = [lab[L] for L in LETTERS]
    model = M.load_model(a).eval()
    dev = model.get_input_embeddings().weight.device
    t0 = time.time()
    for s0 in range(0, len(todo), a.items_per_batch):
        chunk = todo.iloc[s0:s0 + a.items_per_batch]
        prompts, meta = [], []
        for r in chunk.itertuples():
            for o, k in rotations(json.loads(r.options)):
                prompts.append(bld.multiple_choice(r.title, r.year, o)[0])
                meta.append((r.paper_id, k))
        probs = []
        for b in range(0, len(prompts), a.batch):
            seqs = prompts[b:b + a.batch]
            T = max(map(len, seqs))
            ids = np.full((len(seqs), T), pad, dtype=np.int64)
            am = np.zeros((len(seqs), T), dtype=np.int64)
            for j, q in enumerate(seqs):
                ids[j, T - len(q):] = q
                am[j, T - len(q):] = 1
            pos = np.maximum(np.cumsum(am, -1) - 1, 0)                          # positions that skip the left padding
            with torch.no_grad():
                h = model.model(input_ids=torch.tensor(ids, device=dev), attention_mask=torch.tensor(am, device=dev),
                                position_ids=torch.tensor(pos, device=dev)).last_hidden_state
                lg = model.lm_head(h[:, -1, :].to(model.lm_head.weight.device)).float()
            four = torch.softmax(lg, -1)[:, lid]
            probs += list(zip((four / four.sum(-1, keepdim=True)).cpu().numpy(), four.sum(-1).cpu().numpy()))
        rows = {}
        for (pid, k), (p, mass) in zip(meta, probs):
            r = rows.setdefault(pid, dict(paper_id=pid, p=[], hit=[], mass=[]))
            r["p"].append(float(p[k]))
            r["hit"].append(int(np.argmax(p) == k))
            r["mass"].append(float(mass))
        res = pd.DataFrame([dict(paper_id=v["paper_id"], p_real=np.mean(v["p"]), hit_real=np.mean(v["hit"]), mass_real=np.mean(v["mass"]))
                            for v in rows.values()])
        res.to_csv(rpath, mode="a", header=not os.path.exists(rpath), index=False)
        n = s0 + len(chunk)
        print(f"  {len(done) + n}/{len(it)}  ~{(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left", flush=True)
    print("run finished")
