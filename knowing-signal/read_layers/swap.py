"""Read layers, the GPU step: one-layer swaps (in which layers the decision reads '?'), and the unchanged model's
decision on the random sample (for the regression).

One-layer swap, restored. In ONE layer l the K reading (K pairs) or the P reading (P pairs) of the '?' state is set to
the partner's value with the other reading held (prepare.py: changing a reading; that layer's own probes), and in layer
l + 1 the '?' state is set back to the question's own clean state. Everything above l at '?' is then exactly as in the
clean run, so Tz can change only through what the later tokens read from '?' in layer l. (Without the restore an edit
stays in the residual stream and is also read later: such a swap would show where an edit matters, not where '?' is
read.) Done in every probed layer below the top block, for every pair, in both directions ("up": lo receives hi's
value; "down": hi receives lo's).

Tz = logit("answer directly") - logit("search") at the end of the decision prompt, mean of the two option orders.
Layer l = hidden_states[l] = the residual stream after decoder block l - 1.

Writes locate/clean.npz (the pairs' clean Tz and readings at every layer; the signal-formation measure is computed from
these readings), locate/results.csv, and rewire/clean.npz (clean Tz of the random sample and the pairs, with the readings
of the probes fitted without the sample)."""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from common.probes import auc

from . import base as B


def loc_layers():
    """Every probed layer whose restore layer is a decoder block's output. The top block is left out:
    hidden_states[L] is taken after the final norm, so a clean state stored from it cannot be written back into the
    block's output (and nothing reads '?' above the top block)."""
    return list(range(B.STRIDE, B.L - 1))


def recipients(chunk):
    """Forward passes of a batch of pairs: 'up' = lo receives hi's value, 'down' = hi receives lo's."""
    out = []
    for p in chunk.itertuples():
        out.append(dict(pair=p.pair, role="up", rec=p.lo, don=p.hi))
        out.append(dict(pair=p.pair, role="down", rec=p.hi, don=p.lo))
    return out


def run(a):
    import torch
    B.setup(a.model, a.run_dir)
    B.check_design(a)
    L, MAIN = B.L, B.MAIN
    os.makedirs(B.ldir(a), exist_ok=True)
    it = pd.read_csv(B.xdir(a, "items.csv")).set_index("item")
    pr = pd.read_csv(B.xdir(a, "pairs.csv"))
    pr = pr[pr.type.isin(["K", "P"])]
    it = it.loc[sorted(set(pr.hi) | set(pr.lo))]
    if (it.kind != "real").any():
        raise RuntimeError("K and P pairs must consist of real questions")
    z = np.load(B.xdir(a, "probes_fc.npz"))
    if not all(z["have"][l] for l in set(loc_layers()) | {MAIN}):
        raise RuntimeError("probes_fc.npz has no probe at a layer this step needs; run the fit step")
    its, zs, read_fit = B.load_fit(a)                      # the random sample and its probes
    tok, model = B.load_model(a)
    dev = model.get_input_embeddings().weight.device
    head = model.lm_head.weight.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ab = B.builder(tok).label_ids()
    PR = {k: torch.tensor(z[k]).to(dev) for k in ("G", "c", "E_pat")}
    T = lambda v: torch.as_tensor(np.asarray(v), dtype=torch.float32)

    # ---- the edit: forward hooks on the decoder blocks; block i writes hidden_states[i + 1]
    EDIT = {}

    def make_hook(l):
        def hook(module, args, out):
            if not EDIT or (l != EDIT["layer"] and l != EDIT.get("restore")):
                return None
            hs = out[0] if isinstance(out, tuple) else out
            d_ = hs.device
            pos = EDIT["pos"].to(d_)
            rows = torch.arange(hs.shape[0], device=d_)
            x = hs[rows, pos].float()
            if l == EDIT.get("restore"):                   # the layer above the swap: back to the clean state
                new = EDIT["clean"].to(d_)
            else:                                          # the swap: readings of layer l set to their targets
                G, E = PR["G"][l].to(d_), PR["E_pat"][l].to(d_)
                new = x + (EDIT["target"][:, l].to(d_) - (x @ G.T + PR["c"][l].to(d_))) @ E
            hs[rows, pos] = new.to(hs.dtype)
            return None
        return hook
    for i, block in enumerate(model.model.layers):
        block.register_forward_hook(make_hook(i + 1))

    @torch.no_grad()
    def forward(seqs, pos, edit=None):
        """One batch -> final states (B, T, D), '?' states of all layers (B, L + 1, D)."""
        x, am = B.pad_batch(torch, seqs, pad, dev)
        EDIT.clear()
        if edit is not None:
            EDIT.update(edit)
            EDIT["pos"] = torch.as_tensor(pos, device=dev)
        out = model.model(input_ids=x, attention_mask=am, output_hidden_states=True)
        EDIT.clear()
        return out.last_hidden_state, B.q_states(torch, out.hidden_states, pos, dev)

    def choice(last, lens, swap):
        """logit('answer directly') - logit('search') at the end of each prompt."""
        lg = torch.stack([model.lm_head(last[b, n - 1].to(head)).float() for b, n in enumerate(lens)])
        zz = (lg[:, ab["A"]] - lg[:, ab["B"]]).cpu().numpy()
        return -zz if swap else zz

    def tz(ids, edit=None, probes=PR):
        """Tz of a batch of questions under an edit (each option order), the '?' states and readings of the first order."""
        pos, zz, keep = [Q[i]["q"] for i in ids], [], None
        for o in (0, 1):
            seqs = [Q[i]["fc"][o] for i in ids]
            last, S = forward(seqs, pos, edit)
            zz.append(choice(last, [len(x) for x in seqs], bool(o)))
            if o == 0:
                keep = (S, (torch.einsum("bld,lkd->blk", S, probes["G"]) + probes["c"]).cpu().numpy())
        return zz, keep[0], keep[1]

    # ---- prompts of every question of the pairs and of the sample
    Q = {}
    for src in (it, its):
        for r in src.itertuples():
            ids0, q = B.fc_prefix(tok, r.title, r.year)
            ids1, q1 = B.fc_prefix(tok, r.title, r.year, True)
            if q1 != q or ids1[:q + 1] != ids0[:q + 1]:
                raise RuntimeError(f"{r.Index}: the prompt before '?' depends on the option order")
            Q[r.Index] = dict(fc=(ids0, ids1), q=q)

    # ---- clean passes of the pairs: Tz, readings and '?' states of every question
    items = list(it.index)
    RD, SF, clean = {}, {}, {}
    for s in range(0, len(items), a.bs):
        b = items[s:s + a.bs]
        zz, S, read = tz(b)
        for j, i in enumerate(b):
            RD[i], SF[i] = read[j], S[j].to(torch.float16).cpu()
            clean[i] = float((zz[0][j] + zz[1][j]) / 2)
    Tz0 = np.array([clean[i] for i in items])
    if not np.isfinite(Tz0).all():
        raise RuntimeError("non-finite Tz in the clean pass")
    np.savez(B.ldir(a, "clean.npz"), item=np.array(items), Tz=Tz0, read=np.stack([RD[i] for i in items]))
    print(f"clean pass: {len(items)} questions of the pairs; K reading at layer {MAIN}: AUROC for answered right "
          f"{auc(it.R_any.to_numpy(), np.array([RD[i][MAIN, 0] for i in items])):.3f}", flush=True)

    # ---- clean passes of the random sample (and the pairs) with the probes fitted without the sample: for the regression
    cpath = B.rdir(a, "clean.npz")
    if os.path.exists(cpath):
        print(f"{cpath} is there: the sample's clean pass is not repeated")
    else:
        PS = {k: torch.tensor(zs[k]).to(dev) for k in ("G", "c")}
        sitems, n = list(its.index), len(its)
        RS, Z0 = np.zeros((n, L + 1, 2)), np.zeros((n, 2))
        for b0 in range(0, n, a.bs):
            b = sitems[b0:b0 + a.bs]
            zz, _, rd = tz(b, probes=PS)
            RS[b0:b0 + len(b)], Z0[b0:b0 + len(b), 0], Z0[b0:b0 + len(b), 1] = rd, zz[0], zz[1]
        if not (np.isfinite(RS).all() and np.isfinite(Z0).all()):
            raise RuntimeError("non-finite values in the sample's clean pass")
        used = sorted(set(B.edit_layers("all")) | {MAIN})
        dfit = float(np.abs(RS[:, used] - read_fit[:, used]).max())
        nat = (its.set == "nat").to_numpy()
        print(f"clean pass: {n} questions of the sample and the pairs. Readings here against the fit step's (states stored as "
              f"float16): largest difference {dfit:.3f} sd" + ("" if dfit < B.TOL_READING else "   <-- larger than rounding explains"))
        if dfit >= B.TOL_READING:                          # where the differences are: per layer and reading, and which questions
            D = np.abs(RS - read_fit)
            rows = [dict(layer=l, reading=nm, max=D[:, l, k].max(), p99=np.quantile(D[:, l, k], 0.99),
                         median=np.median(D[:, l, k]), n_over_tol=int((D[:, l, k] > B.TOL_FIT).sum()))
                    for l in used for k, nm in enumerate(("K", "P"))]
            chk = pd.DataFrame(rows)
            chk.to_csv(B.rdir(a, "clean_check.csv"), index=False)
            worst = D[:, used].max(axis=(1, 2))
            print("   per layer, |clean reading - fit step's reading| in sd (written to rewire/clean_check.csv):")
            print(chk.round(3).to_string(index=False))
            top = np.argsort(-worst)[:5]
            print(f"   questions with a difference > {B.TOL_FIT} sd: {int((worst > B.TOL_FIT).sum())} of {n}; the largest: "
                  + ", ".join(f"{its.index[j]} ({worst[j]:.2f})" for j in top), flush=True)
        tol = float(os.environ.get("KS_TOL_FIT", B.TOL_FIT))
        if dfit > tol:
            raise RuntimeError("the clean readings differ from the fit step's: the model, the prompts or fc_states.npy are not the "
                               "same (see the table above; KS_TOL_FIT=<sd> raises the tolerance once the cause is known)")
        print(f"random sample: AUROC for answered right of clean Tz {auc(its.R_any[nat].to_numpy(), Z0[nat].mean(1)):.3f}, of the K "
              f"reading at layer {MAIN} {auc(its.R_any[nat].to_numpy(), RS[nat, MAIN, 0]):.3f}", flush=True)
        np.savez(cpath, item=np.array(sitems, str), Tz=Z0.mean(1), z=Z0, read=RS)

    def swap(rec, l, v, restore=True, own=False, own_read=None, clean_states=None):
        """Readings of layer l: reading v set to the partner's value (own=True: to the question's own), other held;
        restore=True: the '?' state of layer l + 1 set back to the question's own clean state. own_read: the question's
        own readings to start from, clean_states: the clean '?' states to restore (default: both from the clean pass)."""
        ids = [r["rec"] for r in rec]
        target = (np.stack([RD[r["rec"]] for r in rec]) if own_read is None else np.asarray(own_read)).copy()
        if not own:
            target[:, :, v] = np.stack([RD[r["don"]] for r in rec])[:, :, v]
        ed = dict(layer=l, target=T(target).to(dev))
        if restore:
            cl = torch.stack([SF[i][l + 1] for i in ids]) if clean_states is None else clean_states[:, l + 1]
            ed.update(restore=l + 1, clean=cl.float().to(dev))
        return ed

    def rel(S, ids, l, ref=None):
        """Relative distance of the '?' states of layer l from the clean ones (ref: clean states of the same batch)."""
        own = (torch.stack([SF[j][l] for j in ids]).float() if ref is None else ref[:, l].float()).to(dev)
        return ((S[:, l].float() - own).norm(dim=1) / own.norm(dim=1)).cpu().numpy()

    # ---- self-test at the first layer and at the main probe layer, or the step stops. The references are a clean pass of
    # ---- the same batch: a pass of other batch shapes differs by bf16 rounding, which in early layers (states of large
    # ---- norm) can be as large as the edit itself.
    t = recipients(pr[pr.type == "P"].head(2))
    ids = [r["rec"] for r in t]
    z0, S0, r0 = tz(ids)
    z1, _, _ = tz(ids)
    tests = {"clean pass repeats": float(np.abs(z0[0] - z1[0]).max()) < 1e-3}
    for l in (loc_layers()[0], MAIN):
        z2, _, _ = tz(ids, swap(t, l, 1, own=True, own_read=r0, clean_states=S0))
        _, S3, r3 = tz(ids, swap(t, l, 1, clean_states=S0))
        _, S4, _ = tz(ids, swap(t, l, 1, restore=False))
        tgt = np.array([RD[r["don"]][l, 1] for r in t])
        keep = np.array([RD[r["rec"]][l, 0] for r in t])
        e_r = max(float(np.abs(r3[:, l, 1] - tgt).max()), float(np.abs(r3[:, l, 0] - keep).max()))
        up = max(float(rel(S3, ids, k, S0).max()) for k in sorted({l + 1, min(l + 2, L - 1)}))
        tests.update({
            f"layer {l}: a restored swap to the question's own readings changes nothing": float(np.abs(z0[0] - z2[0]).max()) < 0.05,
            f"layer {l}: P reading at the partner's value, K reading unchanged (max error {e_r:.3f} sd)": e_r < B.TOL_READING,
            f"layer {l}: state below unchanged, state above equal to the clean one (max relative distance {up:.1e}); "
            f"without the restore the edit is still there ({float(rel(S4, ids, l + 1, S0).min()):.1e})":
                float((S3[:, l - 1] - S0[:, l - 1]).abs().max()) < 1e-3 and up < 1e-2 and float(rel(S4, ids, l + 1, S0).min()) > up})
    for k, ok in tests.items():
        print(f"self-test  {'ok  ' if ok else 'FAIL'}  {k}", flush=True)
    if not all(tests.values()):
        raise RuntimeError("self-test failed: the swap does not do what the analysis assumes")

    # ---- every layer, every pair; resumable by batch of pairs
    path = B.ldir(a, "results.csv")
    done = set(pd.read_csv(path).pair) if os.path.exists(path) else set()
    step = max(1, a.bs // 2)
    t0, n_done, n_all = time.time(), 0, int((~pr.pair.isin(done)).sum())
    print(f"{len(loc_layers())} layers ({loc_layers()[0]}..{loc_layers()[-1]}), {n_all} pairs to do", flush=True)
    for ptype in ("K", "P"):
        todo = pr[(pr.type == ptype) & ~pr.pair.isin(done)]
        v = 1 if ptype == "P" else 0
        for s in range(0, len(todo), step):
            rec = recipients(todo.iloc[s:s + step])
            ids, rows = [r["rec"] for r in rec], []
            for l in loc_layers():
                zz, S, read = tz(ids, swap(rec, l, v))
                if not (np.isfinite(zz[0]).all() and np.isfinite(zz[1]).all()):
                    raise RuntimeError(f"non-finite Tz under the swap at layer {l}")
                err = np.abs(read[:, l, v] - np.array([RD[r["don"]][l, v] for r in rec]))
                rst = rel(S, ids, l + 1)
                rows += [dict(pair=r["pair"], type=ptype, role=r["role"], rec=r["rec"], l=l,
                              Tz=float((zz[0][j] + zz[1][j]) / 2), err=float(err[j]), rst=float(rst[j])) for j, r in enumerate(rec)]
            pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
            n_done += len(rec) // 2
            print(f"  {ptype} pairs {min(s + step, len(todo))}/{len(todo)}   ~{(time.time() - t0) / n_done * (n_all - n_done) / 60:.0f} "
                  f"min left", flush=True)
    print("swap finished")
