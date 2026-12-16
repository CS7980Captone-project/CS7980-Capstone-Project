"""LoRA readout repair, training and evaluation: can the decision be taught to use what '?' already holds, by changing
nothing but how '?' is read?

The model is frozen. Low-rank additions (LoRA, rank 16) are trained on attention weights of the blocks in which the decision
reads '?' (the window that read_layers measured on this dataset: locate/window.json). Three variants:
    vq    MAIN       the value of '?' only: what the later positions carry over from '?' (the direction in which '?' is
                     read). The addition exists at the position of '?' alone; nothing read from another position changes.
    vo    appendix   value and output weights at any position: what is carried over from every position that is looked at.
                     Not restricted to '?': the upper bound of a repair of the readout.
    kq    appendix   the key of '?' only: how much the later positions look at '?'; what they carry over is unchanged.
THE STATES UP TO '?' NEVER CHANGE. Every pass with the additions is preceded by a pass of the unchanged model; in the pass
with the additions the output of every block at the positions up to and including '?' is set to that pass's states. So
the '?' state, its K and P readings and the model's own answer are those of the unchanged model, and the additions can only
change how the positions AFTER '?' read the positions up to '?' (and each other). The self-test checks it.

Training: the probes' training questions (never the random sample, never the pairs); 4000 of
them, both option orders, one epoch; loss = cross-entropy of "answered right" given the signed logit difference
answer - search. Hyper-parameters are fixed here and are the same for the variants and the three models; nothing is tuned.

Measured for the unchanged model ("base") and for each variant, on questions not trained on:
    1. the random sample: AUROC of Tz for answered right (all questions; within field)
    2. the K pairs and P pairs of Read layers, one reading swapped at '?' in every layer with the other reading held:
           beta_P, beta_K  (Tz logits per sd of the reading)   rho_held = beta_K / beta_P

Reads <run_dir>/rewire and <run_dir>/interchange (made by read_layers). Writes <run_dir>/readout.
"""

from __future__ import annotations

import json
import math
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common.probes import load_table

from read_layers import base as ix

rw = ix                            # the names the code below uses: ix for the swap experiment's helpers, rw for the rewire fit's
L = None                           # decoder blocks of the model; set by setup()
VARIANTS = {"vq": ("v_proj",), "vo": ("v_proj", "o_proj"), "kq": ("k_proj",)}
QONLY = ("vq", "kq")        # these act at the position of '?' only: its key (how much it is looked at) and its value
                                   # (what is carried over from it); nothing read from any other position changes
PROJ = ("q_proj", "k_proj", "v_proj", "o_proj")
RANK, ALPHA = 16, 32.0
LR = 1e-4
N_TRAIN, N_VAL = 4000, 400         # training questions; further training questions used only to print a validation AUROC
BS = 16                            # sequences per optimiser step (--bs is the number per backward pass)
SEED = 31
N_BOOT = 1000
CONDS = ["base", "vq", "vo", "kq"]
NAME = {"base": "unchanged model", "vq": "value of '?' only", "vo": "value + output (appendix)", "kq": "key of '?' only (appendix)"}
SEED_ID = {"vo": 2, "kq": 4, "vq": 5}      # a variant's place among v1.3's conditions: its first additions are drawn as there
# used by the self-test only (random additions, never trained): all four projections; key and value of '?'
_TEST = {"all": ("q_proj", "k_proj", "v_proj", "o_proj"), "kvq": ("k_proj", "v_proj")}
_TEST_QONLY = ("kvq",)

odir = lambda a, *p: os.path.join(a.run_dir, "readout", *p)


def auc(y, s):
    y = np.asarray(y, bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else np.nan


def auc_within(y, s, g):
    num = den = 0.0
    for k in np.unique(g):
        m = g == k
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        if n1 and n0:
            num += auc(y[m], s[m]) * n1 * n0
            den += n1 * n0
    return num / den if den else np.nan


def setup(a):
    """The constants of the model --model."""
    global L
    ix.setup(a.model, a.run_dir)
    L = ix.N_LAYERS


def questions(a):
    """The question table, the rewire fit's evaluated questions and probes, and the rows of the training and validation questions."""
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    it, z, read_fit = rw.load_fit(a)
    with open(rw.rdir(a, "design.json")) as f:
        des = json.load(f)
    design = set(pd.read_csv(ix.xdir(a, "items.csv")).title)
    train = ~d.title.isin(design | set(it.title)).to_numpy()
    if int(train.sum()) != int(des["n_train"]):
        raise RuntimeError(f"the training questions here ({int(train.sum())}) are not those of rewire's fit ({des['n_train']})")
    if set(d.paper_id[train].astype(str)) & set(it.index.astype(str)):
        raise RuntimeError("a question to evaluate is among the training questions")
    rows = np.random.default_rng(SEED).permutation(np.flatnonzero(train))
    n_val = min(N_VAL, len(rows) // 10)
    va, tr = rows[:n_val], rows[n_val:n_val + N_TRAIN]
    return d, it, z, tr, va, read_fit[:, rw.MAIN]


def swap_targets(RD, sets, pairs, roles, layers):
    """Readings (question, layer, [K, P]) each question of a pair is set to: its own, except in `layers` the reading of its
    pair's type (K pair: the K reading, P pair: the P reading), which becomes its partner's. -> targets, rows of the pairs."""
    T = RD.astype(np.float64).copy()
    where = {(s, p, r): j for j, (s, p, r) in enumerate(zip(sets, pairs, roles)) if s in ("K", "P")}
    rows = []
    for (s, p, r), j in where.items():
        o = where.get((s, p, "lo" if r == "hi" else "hi"))
        if o is None:
            raise RuntimeError(f"pair {p} of type {s} has no partner")
        v = 0 if s == "K" else 1
        T[j, layers, v] = RD[o, layers, v]
        rows.append(j)
    return T, np.array(sorted(rows))


def schedule(tr_ids, seed):
    """Every training question in both option orders, in random order."""
    ex = [(i, o) for i in tr_ids for o in (0, 1)]
    return [ex[j] for j in np.random.default_rng(seed).permutation(len(ex))]


# ================================================================ run (GPU)

def run(a):
    import torch
    nn, F = torch.nn, torch.nn.functional
    setup(a)
    rw.check_design(a)
    d, it, z, tr, va, read_fit = questions(a)
    os.makedirs(odir(a), exist_ok=True)
    want = [v for v in a.variants.split(",") if v]
    if any(v not in VARIANTS for v in want):
        raise RuntimeError(f"--variants: choose from {list(VARIANTS)}")
    tok, model = ix.load_model(a)
    dev = model.get_input_embeddings().weight.device
    head = model.lm_head.weight.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ab = ix.builder(tok).label_ids()
    PR = {k: torch.tensor(z[k]).to(dev) for k in ("G", "c", "E_pat")}
    T32 = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)
    if rw.WINDOW is None:
        raise RuntimeError("no window: run  python -m read_layers analyze  first (it writes locate/window.json)")
    lo, hi = rw.WINDOW
    if hi >= L - 1:
        raise RuntimeError("the window reaches the top block: the check that the states up to '?' are unchanged needs a block above it")
    blocks = list(range(lo, hi + 1))                 # block l reads hidden_states[l]: the layers of the window
    scale = ALPHA / RANK

    # ---- the additions: every attention projection of the window's blocks gets one; a variant switches some of them on
    class LoRALinear(nn.Module):
        def __init__(self, base):
            super().__init__()
            self.base = base
            dv = base.weight.device
            self.A = nn.Parameter(torch.empty((RANK, base.in_features), device=dv, dtype=torch.float32))
            self.B = nn.Parameter(torch.zeros((base.out_features, RANK), device=dv, dtype=torch.float32))
            self.on = False
            self.only_q = False

        def forward(self, x):
            y = self.base(x)
            if not self.on:
                return y
            delta = (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype) * scale
            if self.only_q:                                  # the addition exists at the position of '?' and nowhere else
                delta = delta * AT["isq"].to(delta.device).to(delta.dtype)
            return y + delta

    AT = {}
    LORA = {}
    for l in blocks:
        att = model.model.layers[l].self_attn
        for nme in PROJ:
            base = getattr(att, nme)
            if not hasattr(base, "in_features"):
                raise RuntimeError(f"block {l}: {nme} is not a plain linear layer; this file does not know this model")
            LORA[(l, nme)] = LoRALinear(base)
            setattr(att, nme, LORA[(l, nme)])
    ACTIVE = []

    def set_on(flag):
        for m in ACTIVE:
            m.on = flag

    def reset(variant, seed):
        """Fresh additions (B = 0: the model is unchanged until trained); only the variant's projections take part."""
        torch.manual_seed(seed)
        for m in LORA.values():
            m.on = False
            with torch.no_grad():
                nn.init.kaiming_uniform_(m.A, a=math.sqrt(5))
                m.B.zero_()
        ACTIVE[:] = [LORA[(l, nme)] for l in blocks for nme in {**VARIANTS, **_TEST}[variant]]
        for m in LORA.values():
            m.only_q = variant in QONLY + _TEST_QONLY

    def state():
        return {f"{l}.{nme}.{w}": getattr(LORA[(l, nme)], w).detach().cpu() for (l, nme) in LORA for w in ("A", "B")}

    def load_state(variant, st):
        reset(variant, 0)
        with torch.no_grad():
            for (l, nme), m in LORA.items():
                for w in ("A", "B"):
                    p = getattr(m, w)
                    p.copy_(st[f"{l}.{nme}.{w}"].to(p.device))

    # ---- hooks on the decoder blocks; block i writes hidden_states[i + 1]
    EDIT, PATCH = {}, {}

    def make_hook(l):
        def hook(module, args, out):
            hs = out[0] if isinstance(out, tuple) else out
            if PATCH:                                        # pass with the additions: the positions up to '?' are set
                if l > L - 1:                                # to the states of the pass without them
                    return None
                new = torch.where(PATCH["keep"].to(hs.device), PATCH["h"][l].to(hs.device), hs)
                return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
            if not EDIT or l not in EDIT["layers"]:
                return None
            d_ = hs.device                                   # the swap experiment's swap, as in the rewire experiment
            pos = EDIT["pos"].to(d_)
            rows = torch.arange(hs.shape[0], device=d_)
            x = hs[rows, pos].float()
            G, E = PR["G"][l].to(d_), PR["E_pat"][l].to(d_)
            new = x + (EDIT["target"][:, l].to(d_) - (x @ G.T + PR["c"][l].to(d_))) @ E
            hs[rows, pos] = new.to(hs.dtype)
            return None
        return hook
    for i, block in enumerate(model.model.layers):
        block.register_forward_hook(make_hook(i + 1))

    def base_pass(seqs, pos, edit=None):
        """The unchanged model (with the swap experiment's edit at '?', if one is given), all hidden states kept."""
        x, am = ix.pad_batch(torch, seqs, pad, dev)
        set_on(False)
        PATCH.clear()
        EDIT.clear()
        if edit is not None:
            EDIT.update(layers=set(edit["layers"]), target=T32(edit["target"]).to(dev), pos=torch.as_tensor(pos, device=dev))
        with torch.no_grad():
            out = model.model(input_ids=x, attention_mask=am, output_hidden_states=True)
        EDIT.clear()
        return x, am, out

    def adapter_pass(x, am, pos, outA, hidden=False):
        """The same batch with the additions on; positions up to '?' keep the states of `outA` in every block."""
        ar, p_ = torch.arange(x.shape[1], device=dev)[None, :], torch.as_tensor(pos, device=dev)[:, None]
        keep = (ar <= p_)[:, :, None]
        AT["isq"] = ((ar <= p_) & (ar >= p_))[:, :, None]
        if AT.get("off"):                                    # self-test only: additions on, but at no position
            AT["isq"] = AT["isq"] & (ar < 0)[:, :, None]
        PATCH.update(keep=keep, h=outA.hidden_states)
        set_on(True)
        try:
            return model.model(input_ids=x, attention_mask=am, output_hidden_states=hidden, use_cache=False)
        finally:
            PATCH.clear()
            set_on(False)

    def zdiff(last, lens):
        """logit('answer directly') - logit('search') at the end of each prompt (option order 0)."""
        lg = torch.stack([model.lm_head(last[b, n - 1].to(head)).float() for b, n in enumerate(lens)])
        return lg[:, ab["A"]] - lg[:, ab["B"]]

    def prefix_diff(outA, outB, pos):
        """Largest relative distance between the two passes' states at the positions up to '?':
          [0] as the model RECORDS them in the layers below the top. Not a test: this version of transformers records a
              block's output before the hook of this file replaces it, so this shows what the additions would have done
              to these positions in one block, had they not been set back;
          [1] in the top layer, which is computed from the states the blocks really passed on: must be 0;
        and [2] after '?' (changes if the additions act)."""
        e_pre = e_top = e_post = 0.0
        for b, p in enumerate(pos):
            for l in range(1, L + 1):
                u, v = outA.hidden_states[l][b, :p + 1].float(), outB.hidden_states[l][b, :p + 1].float().to(outA.hidden_states[l].device)
                e = float((u - v).norm() / u.norm())
                if l < L:
                    e_pre = max(e_pre, e)
                else:
                    e_top = max(e_top, e)
            u = outA.hidden_states[hi + 1][b, p + 1:].float()
            v = outB.hidden_states[hi + 1][b, p + 1:].float().to(u.device)
            e_post = max(e_post, float((u - v).norm() / u.norm()))
        return e_pre, e_top, e_post

    def tz(ids, edit=None, adapter=False, check=False):
        """Both option orders of a batch -> (signed z of each order, '?' states and readings of the pass without additions,
        prefix_diff if asked)."""
        pos, zz, keep, chk = [Q[i]["q"] for i in ids], [], None, None
        for o in (0, 1):
            seqs = [Q[i]["fc"][o] for i in ids]
            lens = [len(s) for s in seqs]
            x, am, outA = base_pass(seqs, pos, edit)
            if o == 0:
                S = ix.q_states(torch, outA.hidden_states, pos, dev)
                keep = (S, (torch.einsum("bld,lkd->blk", S, PR["G"]) + PR["c"]).cpu().numpy())
            with torch.no_grad():
                if adapter:
                    outB = adapter_pass(x, am, pos, outA, hidden=check)
                    zv = zdiff(outB.last_hidden_state, lens)
                    if check and o == 0:
                        chk = prefix_diff(outA, outB, pos)
                else:
                    zv = zdiff(outA.last_hidden_state, lens)
            zv = zv.cpu().numpy().astype(np.float64)
            zz.append(-zv if o else zv)
        return zz, keep[0], keep[1], chk

    def loss_of(mb, n_all, backward):
        """Cross-entropy of answered right given the signed z, for sequences (question, order); its share of a step of
        n_all sequences. With backward: gradients are added to the additions."""
        seqs = [Q[i]["fc"][o] for i, o in mb]
        pos, lens = [Q[i]["q"] for i, _ in mb], [len(s) for s in seqs]
        x, am, outA = base_pass(seqs, pos)
        y = torch.tensor([float(R[i]) for i, _ in mb], dtype=torch.float32, device=head)
        sg = torch.tensor([-1.0 if o else 1.0 for _, o in mb], dtype=torch.float32, device=head)
        if not backward:
            with torch.no_grad():
                return float(F.binary_cross_entropy_with_logits(zdiff(adapter_pass(x, am, pos, outA).last_hidden_state, lens) * sg, y)) * len(mb) / n_all
        with torch.enable_grad():
            outB = adapter_pass(x, am, pos, outA)
            loss = F.binary_cross_entropy_with_logits(zdiff(outB.last_hidden_state, lens) * sg, y) * (len(mb) / n_all)
            loss.backward()
        return float(loss.detach())

    # ---- prompts: the evaluated questions, the training and the validation questions
    by = d.set_index(d.paper_id.astype(str))
    R = by.R_any.astype(int).to_dict()
    items = [str(i) for i in it.index]
    tr_ids, va_ids = [str(i) for i in d.paper_id.to_numpy()[tr]], [str(i) for i in d.paper_id.to_numpy()[va]]
    Q = {}
    src = {str(r.Index): (r.title, r.year) for r in it.itertuples()}          # the evaluated questions exactly as the rewire fit builds them
    for i in items + tr_ids + va_ids:
        t_, y_ = src[i] if i in src else (by.title[i], by.year[i])
        ids0, q = ix.fc_prefix(tok, t_, y_)
        ids1, q1 = ix.fc_prefix(tok, t_, y_, True)
        if q1 != q or ids1[:q + 1] != ids0[:q + 1]:
            raise RuntimeError(f"{i}: the prompt before '?' depends on the option order")
        Q[i] = dict(fc=(ids0, ids1), q=q)
    n = len(items)
    sets, nat = it.set.to_numpy(), (it.set == "nat").to_numpy()
    y_nat = it.R_any.to_numpy()[nat]
    ly = rw.edit_layers("all")
    print(f"{len(tr_ids)} training questions ({np.mean([R[i] for i in tr_ids]):.0%} answered right), {len(va_ids)} validation; evaluated: "
          f"{int(nat.sum())} random, {int((sets == 'K').sum()) // 2} K pairs, {int((sets == 'P').sum()) // 2} P pairs; additions of rank "
          f"{RANK} in blocks {lo}..{hi}", flush=True)

    # ---- self-test, or the step stops
    t4 = [items[j] for j in np.flatnonzero(nat)[:4]]
    t8 = [(i, o) for i in tr_ids[:8] for o in (0, 1)]
    reset("all", 0)
    z0, S0, r0, _ = tz(t4)
    z0b, _, _, _ = tz(t4)
    zA, _, _, c0 = tz(t4, adapter=True, check=True)                    # additions are zero
    e_zero = float(np.abs(np.stack(zA) - np.stack(z0)).max())
    with torch.no_grad():
        for m in ACTIVE:
            m.B.normal_(0.0, 0.02)
    zB, _, _, c1 = tz(t4, adapter=True, check=True)                    # random additions
    e_rand = float(np.abs(np.stack(zB) - np.stack(z0)).max())
    own = dict(layers=ly, target=r0)                                   # an edit to the readings the questions have
    zE, _, rE, _ = tz(t4, edit=own, adapter=True)
    e_edit = float(np.abs(np.stack(zE) - np.stack(zB)).max())
    reset("all", 0)
    l_0 = sum(loss_of(t8[j:j + a.bs], len(t8), True) for j in range(0, len(t8), a.bs))
    gB = {k_: m.B.grad for k_, m in LORA.items() if m in ACTIVE and m.B.grad is not None}
    gA = max((float(m.A.grad.abs().max()) for m in ACTIVE if m.A.grad is not None), default=0.0)
    g2 = float(sum(float((g.float() * g.float()).sum()) for g in gB.values()))
    fin = all(bool(torch.isfinite(g).all()) for g in gB.values()) and math.isfinite(g2)
    delta = min(0.25 * l_0, 0.2)
    with torch.no_grad():
        for k_, g in gB.items():
            LORA[k_].B.copy_((-(delta / max(g2, 1e-30)) * g.float()).to(LORA[k_].B.dtype))
    l_1 = sum(loss_of(t8[j:j + a.bs], len(t8), False) for j in range(0, len(t8), a.bs))
    ratio = (l_0 - l_1) / delta
    for m in LORA.values():
        m.A.grad = None
        m.B.grad = None
    reset("all", 0)
    tests = {
        "the pass without additions repeats": float(np.abs(np.stack(z0) - np.stack(z0b)).max()) < 1e-3,
        f"additions that are zero change nothing (largest change of a logit difference {e_zero:.3f})": e_zero < 0.3,
        f"random additions: the states up to '?' that the blocks pass on are those of the unchanged model (top layer, which "
        f"is computed from them: largest relative distance {c1[1]:.1e}; before being set back, one block moved them by up to "
        f"{c1[0]:.1e}), the states after '?' change (relative {c1[2]:.1e}) and so does the logit difference (by up to "
        f"{e_rand:.2f})": c1[1] < 1e-3 and c1[2] > 1e-4 and c0[1] < 1e-3,
        f"with additions on, an edit of '?' to the readings it has changes nothing (largest change {e_edit:.3f}; bf16 logits "
        f"come in steps of about 0.06 to 0.13)": e_edit < 0.5,
        f"gradients: finite, non-zero for B ({len(gB)} of {len(ACTIVE)} matrices, squared norm {g2:.2e}) and zero for A while "
        f"B is zero (largest {gA:.1e})": fin and len(gB) == len(ACTIVE) and g2 > 0 and gA < 1e-6,
        f"a step against the gradient lowers the loss as predicted (loss {l_0:.3f} -> {l_1:.3f}; measured / predicted "
        f"{ratio:.2f}; bf16 logits are coarse)": ratio > 0,
    }
    if any(v in QONLY for v in want):                               # additions that act at '?' only
        reset("kvq", 0)
        with torch.no_grad():
            for m in ACTIVE:
                m.B.normal_(0.0, 0.02)
        zQ, _, _, cQ = tz(t4, adapter=True, check=True)
        AT["off"] = True
        zN, _, _, _ = tz(t4, adapter=True)
        AT.pop("off")
        e_q, e_n = float(np.abs(np.stack(zQ) - np.stack(z0)).max()), float(np.abs(np.stack(zN) - np.stack(z0)).max())
        tests[f"additions at '?' only: random ones change the logit difference (by up to {e_q:.2f}) and leave the states up to '?' "
              f"as they were (top layer {cQ[1]:.1e}); the same additions applied at no position change nothing ({e_n:.3f})"] = \
            e_q > 1e-3 and cQ[1] < 1e-3 and e_n < 1e-3
        reset("all", 0)
    for k_, ok in tests.items():
        print(f"self-test  {'ok  ' if ok else 'FAIL'}  {k_}", flush=True)
    if not all(tests.values()):
        raise RuntimeError("self-test failed: the additions do not do what the analysis assumes")

    CUR = {"seed": 0}
    tag = lambda v: v if (v == "base" or CUR["seed"] == 0) else f"{v}_s{CUR['seed']}"       # file name of a variant's repetition

    def evaluate(cond):
        """Clean Tz of every evaluated question and Tz under the held swap for the pairs; -> eval_<cond>.csv"""
        path = odir(a, f"eval_{tag(cond)}.csv")
        if os.path.exists(path):
            return
        ad = cond != "base"
        Z0, RD, chk, t0 = np.zeros((n, 2)), np.zeros((n, L + 1, 2)), None, time.time()
        for b0 in range(0, n, a.bs_eval):
            b = items[b0:b0 + a.bs_eval]
            zz, _, rd, c = tz(b, adapter=ad, check=ad and b0 == 0)
            Z0[b0:b0 + len(b), 0], Z0[b0:b0 + len(b), 1], RD[b0:b0 + len(b)] = zz[0], zz[1], rd
            chk = c if c is not None else chk
        if chk is not None:
            print(f"  check  {'ok  ' if chk[1] < 1e-3 else 'FAIL'}  trained additions leave the states up to '?' as they were (top layer "
                  f"{chk[1]:.1e}); the states after '?' differ by {chk[2]:.1e}", flush=True)
            if not chk[1] < 1e-3:
                raise RuntimeError("the states up to '?' changed")
        TG, prow = swap_targets(RD, sets, it.pair.to_numpy(), it.role.to_numpy(), ly)
        ZS, err = np.full((n, 2), np.nan), np.full(n, np.nan)
        for b0 in range(0, len(prow), a.bs_eval):
            jj = prow[b0:b0 + a.bs_eval]
            zz, _, rd, _ = tz([items[j] for j in jj], edit=dict(layers=ly, target=TG[jj]), adapter=ad)
            ZS[jj, 0], ZS[jj, 1] = zz[0], zz[1]
            err[jj] = np.abs(rd[:, ly] - TG[jj][:, ly]).max((1, 2))
        if not (np.isfinite(Z0).all() and np.isfinite(ZS[prow]).all()):
            raise RuntimeError("non-finite Tz")
        if np.nanmax(err) > 3 * ix.TOL_READING:
            raise RuntimeError(f"the swap missed its target readings by {np.nanmax(err):.3f} sd")
        out = pd.DataFrame(dict(item=items, set=sets, pair=it.pair.to_numpy(), role=it.role.to_numpy(), field=it.field.to_numpy(),
                                R=it.R_any.to_numpy(), P=it.P.to_numpy(), z0=Z0[:, 0], z1=Z0[:, 1], Tz=Z0.mean(1),
                                Tz_swap=ZS.mean(1), err=err, K_main=RD[:, rw.MAIN, 0], P_main=RD[:, rw.MAIN, 1]))
        out.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
        print(f"  {tag(cond)}: AUROC of Tz on the random sample {auc(y_nat, Z0[nat].mean(1)):.3f}; largest miss of a swap {np.nanmax(err):.3f} sd "
              f"({time.time() - t0:.0f}s)", flush=True)

    def val_auc(adapter):
        zs = []
        for b0 in range(0, len(va_ids), a.bs_eval):
            zz, _, _, _ = tz(va_ids[b0:b0 + a.bs_eval], adapter=adapter)
            zs.append((zz[0] + zz[1]) / 2)
        return auc([R[i] for i in va_ids], np.concatenate(zs))

    def train(variant):
        reset(variant, SEED + SEED_ID[variant] + 1000 * CUR["seed"])
        params = [p for m in ACTIVE for p in (m.A, m.B)]
        opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
        ex = schedule(tr_ids, SEED + 1000 * CUR["seed"])
        steps = math.ceil(len(ex) / BS)
        warm = max(1, steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (steps - s) / max(1, steps - warm)))
        micro, log, t0 = min(a.bs, BS), [], time.time()
        print(f"== {tag(variant)} ({NAME[variant]}): {len(ACTIVE)} matrices, {sum(int(np.prod(p.shape)) for p in params)} numbers; {steps} steps "
              f"of {BS} sequences", flush=True)
        for st in range(steps):
            batch = ex[st * BS:(st + 1) * BS]
            while True:
                try:
                    tot = sum(loss_of(batch[j:j + micro], len(batch), True) for j in range(0, len(batch), micro))
                    break
                except RuntimeError as e:                          # out of memory: fewer sequences per backward pass
                    if "out of memory" not in str(e).lower() or micro == 1:
                        raise
                    opt.zero_grad(set_to_none=True)
                    PATCH.clear()
                    set_on(False)
                    torch.cuda.empty_cache()
                    micro = max(1, micro // 2)
                    print(f"  out of memory: {micro} sequences per backward pass from here (use --bs {micro})", flush=True)
            if not math.isfinite(tot):
                raise RuntimeError(f"non-finite loss at step {st + 1}")
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            log.append(tot)
            if (st + 1) % 25 == 0 or st + 1 == steps:
                print(f"  step {st + 1}/{steps}  loss {np.mean(log[-25:]):.3f}  ~{(time.time() - t0) / (st + 1) * (steps - st - 1) / 60:.0f} min left",
                      flush=True)
        v = val_auc(True)
        print(f"  validation questions: AUROC of Tz {VAL['base']:.3f} -> {v:.3f}", flush=True)
        torch.save(dict(state=state(), variant=variant, rank=RANK, alpha=ALPHA, window=[lo, hi]), odir(a, f"adapter_{tag(variant)}.pt"))
        with open(odir(a, f"train_{tag(variant)}.json"), "w") as f:
            json.dump(dict(variant=variant, seed=CUR["seed"], steps=steps, lr=LR, rank=RANK, alpha=ALPHA, bs=BS, n_train=len(tr_ids), loss=log,
                           val_base=VAL["base"], val=v, minutes=(time.time() - t0) / 60), f)

    # ---- the unchanged model, then each variant: train (or load), evaluate
    VAL = {"base": val_auc(False)}
    evaluate("base")
    eb = pd.read_csv(odir(a, "eval_base.csv"))
    dfit = float(np.abs(eb[["K_main", "P_main"]].to_numpy() - read_fit).max())
    tol = float(os.environ.get("KS_TOL_FIT", rw.TOL_FIT))                # as in read_layers swap
    print(f"check  {'ok  ' if dfit <= tol else 'FAIL'}  the readings of this run at layer {rw.MAIN} against rewire's fit step (same "
          f"questions): largest difference {dfit:.3f} sd", flush=True)
    if dfit > tol:
        raise RuntimeError("the readings differ from the fit step's: another tokenizer or model? (KS_TOL_FIT=<sd> raises the tolerance)")
    cp = rw.rdir(a, "clean.npz")
    if os.path.exists(cp):                                              # the rewire fit's own clean pass of the same questions
        cz = np.load(cp)
        mine = eb.assign(item=eb.item.astype(str)).set_index("item").Tz.reindex([str(i) for i in cz["item"]]).to_numpy()
        ok_ = np.isfinite(mine)
        print(f"check  the clean Tz of this run against the rewire fit's: r {np.corrcoef(mine[ok_], cz['Tz'][ok_])[0, 1]:.4f}, largest "
              f"difference {np.abs(mine[ok_] - cz['Tz'][ok_]).max():.3f}", flush=True)
    for sd_ in [int(x) for x in a.seeds.split(",") if x != ""]:
        CUR["seed"] = sd_
        for v in want:
            ap = odir(a, f"adapter_{tag(v)}.pt")
            if os.path.exists(odir(a, f"eval_{tag(v)}.csv")):
                print(f"== {tag(v)}: already evaluated", flush=True)
                continue
            if os.path.exists(ap) and os.path.exists(odir(a, f"train_{tag(v)}.json")):
                load_state(v, torch.load(ap, map_location="cpu")["state"])
                print(f"== {tag(v)}: trained additions loaded", flush=True)
            else:
                train(v)
            evaluate(v)
    print("run finished")


# ================================================================ analyze (CPU)

def pair_effects(e):
    """Per pair of a table eval_<cond>.csv: E = change of Tz in the direction of the swap, D = difference of the swapped
    reading at the main probe layer (hi - lo), N = clean Tz difference (hi - lo). -> {type: DataFrame(E, D, N)}"""
    out = {}
    for typ, col in (("K", "K_main"), ("P", "P_main")):
        g = e[e.set == typ]
        w = g.pivot(index="pair", columns="role", values=["Tz", "Tz_swap", col])
        E = ((w["Tz_swap"]["lo"] - w["Tz"]["lo"]) - (w["Tz_swap"]["hi"] - w["Tz"]["hi"])) / 2
        out[typ] = pd.DataFrame(dict(E=E, D=w[col]["hi"] - w[col]["lo"], N=w["Tz"]["hi"] - w["Tz"]["lo"])).dropna()
    return out


def analyze(a):
    setup(a)
    rng = np.random.default_rng(0)
    have = [c for c in CONDS if os.path.exists(odir(a, f"eval_{c}.csv"))]
    if "base" not in have or len(have) < 2:
        raise RuntimeError("needs eval_base.csv and at least one variant; run the step  run  first")
    EV = {c: pd.read_csv(odir(a, f"eval_{c}.csv")) for c in have}
    b = EV["base"]
    for c in have:
        if list(EV[c].item) != list(b.item):
            raise RuntimeError(f"eval_{c}.csv lists other questions than eval_base.csv")
    nat = (b.set == "nat").to_numpy()
    y, g = b.R.to_numpy()[nat].astype(int), b.field.astype(str).to_numpy()[nat]
    f3 = lambda t: f"{t[0]:+.3f} [{t[1]:+.3f}, {t[2]:+.3f}]"
    f2 = lambda t: f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]"
    ci = lambda v0, bb: (v0, float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5)))
    J = rng.integers(0, len(y), (N_BOOT, len(y)))
    J = J[[len(set(y[j])) == 2 for j in J]]
    A = {c: np.array([auc(y[j], EV[c].Tz.to_numpy()[nat][j]) for j in J]) for c in have}
    rows1, rows2 = [], []
    PE = {c: pair_effects(EV[c]) for c in have}
    nK, nP = len(PE["base"]["K"]), len(PE["base"]["P"])
    JK, JP = rng.integers(0, nK, (N_BOOT, nK)), rng.integers(0, nP, (N_BOOT, nP))
    for c in have:
        tzc = EV[c].Tz.to_numpy()[nat]
        a0 = auc(y, tzc)
        tr = json.load(open(odir(a, f"train_{c}.json"))) if c != "base" else None
        rows1.append({"": NAME[c], "AUROC of Tz": f"{a0:.3f} [{np.percentile(A[c], 2.5):.3f}, {np.percentile(A[c], 97.5):.3f}]",
                      "change": "" if c == "base" else f3(ci(a0 - auc(y, b.Tz.to_numpy()[nat]), A[c] - A["base"])),
                      "within field": f"{auc_within(y, tzc, g):.3f}", "mean Tz": f"{tzc.mean():+.2f}", "sd": f"{tzc.std():.2f}",
                      "answers directly": f"{(tzc > 0).mean():.0%}", "r with popularity": f"{np.corrcoef(tzc, b.P.to_numpy()[nat])[0, 1]:+.2f}",
                      "loss: first -> last 25 steps": "" if tr is None else f"{np.mean(tr['loss'][:25]):.3f} -> {np.mean(tr['loss'][-25:]):.3f}",
                      "validation AUROC": "" if tr is None else f"{tr['val_base']:.3f} -> {tr['val']:.3f}"})
        K, P = PE[c]["K"], PE[c]["P"]
        if len(K) != nK or len(P) != nP:
            raise RuntimeError(f"eval_{c}.csv has other pairs than eval_base.csv")
        bK = K.E.to_numpy()[JK].sum(1) / K.D.to_numpy()[JK].sum(1)
        bP = P.E.to_numpy()[JP].sum(1) / P.D.to_numpy()[JP].sum(1)
        bK0, bP0 = K.E.sum() / K.D.sum(), P.E.sum() / P.D.sum()
        rho = f2(ci(bK0 / bP0, bK / bP)) if np.percentile(bP, 2.5) > 0 else "not defined (beta_P not above 0)"
        rows2.append({"": NAME[c], "beta_P (P swap, K held)": f3(ci(bP0, bP)), "beta_K (K swap, P held)": f3(ci(bK0, bK)),
                      "beta_P / sd of Tz": f"{bP0 / tzc.std():+.2f}", "beta_K / sd of Tz": f"{bK0 / tzc.std():+.2f}",
                      "rho_held = beta_K / beta_P": rho, "K pairs: Tz right - wrong": f"{K.N.mean():+.2f}",
                      "right one higher": f"{(K.N > 0).mean():.0%}", "P pairs: Tz popular - unpopular": f"{P.N.mean():+.2f}"})
    kp = auc(y, b.K_main.to_numpy()[nat])
    lines = [f"LoRA READOUT REPAIR   ({rw.MODEL}; additions of rank {RANK} on attention weights of blocks {rw.WINDOW[0]}..{rw.WINDOW[1]}; the states "
             f"up to '?' are those of the unchanged model in every row)", "",
             f"1. THE DECISION ON QUESTIONS NOT TRAINED ON   (the random sample: {int(nat.sum())} questions, {y.mean():.0%} answered right; "
             f"95% intervals by bootstrap over questions)",
             pd.DataFrame(rows1).to_string(index=False),
             f"   for reference: AUROC of the K reading at '?' (layer {rw.MAIN}) on the same questions {kp:.3f}; within field "
             f"{auc_within(y, b.K_main.to_numpy()[nat], g):.3f}", "",
             f"2. WHAT THE DECISION DEPENDS ON AT '?'   (the pairs of Read layers: {nK} K pairs, {nP} P pairs; one reading swapped "
             f"in every layer {rw.edit_layers('all')[0]}..{L - 1}, the other held)",
             "   beta = Tz logits per sd of the swapped reading: how much the decision depends on that reading at '?'. Training changes the scale",
             "   of Tz, so conditions are compared by beta / sd of Tz (sd over the random sample). rho_held = beta_K / beta_P",
             pd.DataFrame(rows2).to_string(index=False), "",
             "How to read: row 1 of each table is the model as it is. A variant that raises the AUROC in table 1 has made the decision",
             "better with the '?' state untouched. Table 2 says whether it did so by reading the K reading at '?': beta_K and rho_held",
             "rise if it did. A higher AUROC with an unchanged beta_K means the gain comes from elsewhere (another direction at '?',",
             "or the subject's tokens). The additions were trained with the correct answers as labels: this shows what a change of",
             "the readout alone can do, not what the model does by itself."]
    # ---- repetitions with other seeds (files eval_<variant>_s<seed>.csv), next to the first run (seed 0)
    import glob
    rep = []
    sd0 = lambda e: float(e.Tz.to_numpy()[nat].std())
    for c in have[1:]:
        seeds = [0] + sorted(int(p.rsplit("_s", 1)[1][:-4]) for p in glob.glob(odir(a, f"eval_{c}_s*.csv")))
        if len(seeds) < 2:
            continue
        vals = {"AUROC": [], "within field": [], "beta_K / sd of Tz": [], "beta_P / sd of Tz": [], "K pairs: right one higher": []}
        for s_ in seeds:
            e = EV[c] if s_ == 0 else pd.read_csv(odir(a, f"eval_{c}_s{s_}.csv"))
            if list(e.item) != list(b.item):
                raise RuntimeError(f"eval_{c}_s{s_}.csv lists other questions")
            pe = pair_effects(e)
            vals["AUROC"].append(auc(y, e.Tz.to_numpy()[nat]))
            vals["within field"].append(auc_within(y, e.Tz.to_numpy()[nat], g))
            vals["beta_K / sd of Tz"].append(pe["K"].E.sum() / pe["K"].D.sum() / sd0(e))
            vals["beta_P / sd of Tz"].append(pe["P"].E.sum() / pe["P"].D.sum() / sd0(e))
            vals["K pairs: right one higher"].append(float((pe["K"].N > 0).mean()))
        row = {"": NAME[c], "seeds": ",".join(map(str, seeds))}
        for k_, v_ in vals.items():
            row[k_] = f"{np.mean(v_):.3f} ({min(v_):.3f} to {max(v_):.3f})"
        rep.append(row)
    if rep:
        pe0 = pair_effects(b)
        lines += ["", "3. REPETITIONS WITH OTHER SEEDS   (other initial additions and another order of the training questions; mean over the seeds, "
                  "smallest to largest in brackets)", pd.DataFrame(rep).to_string(index=False),
                  f"   unchanged model: AUROC {auc(y, b.Tz.to_numpy()[nat]):.3f}, within field {auc_within(y, b.Tz.to_numpy()[nat], g):.3f}, "
                  f"beta_K / sd {pe0['K'].E.sum() / pe0['K'].D.sum() / sd0(b):+.3f}, beta_P / sd {pe0['P'].E.sum() / pe0['P'].D.sum() / sd0(b):+.3f}; "
                  f"K reading: AUROC {kp:.3f}, within field {auc_within(y, b.K_main.to_numpy()[nat], g):.3f}",
                  "   Tables 1 and 2 show the first run (seed 0) only."]
    out_s = "\n".join(lines)
    with open(odir(a, "summary.txt"), "w") as fh:
        fh.write(out_s + "\n")
    print(out_s)
