"""Read layers, preparation: the pairs, the '?' states of the decision prompt, and the two readings.

pairs (CPU)   one question per paper (title); each used once
    K pairs   same field, popularity within 0.10 sd, one answered right ("hi") and one wrong ("lo")
    P pairs   same field, same correctness, popularity at least 1.0 sd apart ("hi" = the popular one)
states (GPU)  the state at the last token of the question ('?') inside the decision prompt (question + "(A) answer
              directly / (B) search"), every layer, every question. The probes of the plain prompt are not
              used here: in the decision prompt '?' can be another token.
fit (CPU)     two linear readings of that state at every layer, in sd of their fitted values:
                  K  knowledge    ridge probe for "the model answers this question right"
                  P  popularity   ridge probe for log(1 + citations)
              and the directions along which a reading is changed (below). Fitted twice:
                  interchange/probes_fc.npz   without the subjects of the pairs      -> the one-layer swaps
                  rewire/probes.npz           also without the subjects of a random sample of questions (one per
                                              subject, outside the pairs) -> the regression of this experiment, and
                                              everything LoRA readout repair measures
              so every reading that is used is out of sample.

Changing a reading. The state is moved so that ONE reading takes a target value while the OTHER keeps its value:
    h' = h + [target - current readings] @ E        E = (G A)^-1 A'      G = the two probes' gradients (2 x D)
A = the "patterns": how the state differs when a reading differs among questions that are otherwise alike,
a_K = Cov(state, K reading | field, true popularity), a_P = Cov(state, P reading | field, answered right). The
edited state then stays in the range of real states, and after the edit the two readings equal their targets exactly.
"""

from __future__ import annotations

import hashlib
import json
import os
import time

import numpy as np
import pandas as pd

from common.probes import auc, load_table, ridge_gcv

from . import base as B


# ================================================================ pairs (CPU)

def match(hi, lo, max_cost=None):
    """One-to-one pairs (index of hi, index of lo, |P difference|) with the smallest summed popularity difference."""
    from scipy.optimize import linear_sum_assignment
    if not len(hi) or not len(lo):
        return []
    cost = np.abs(hi.P.to_numpy()[:, None] - lo.P.to_numpy()[None, :])
    i, j = linear_sum_assignment(cost if max_cost is None else np.where(cost <= max_cost, cost, 1e6))
    return [(hi.index[x], lo.index[y], float(cost[x, y])) for x, y in zip(i, j)
            if max_cost is None or cost[x, y] <= max_cost]


def pairs(a):
    B.setup(a.model, a.run_dir)
    os.makedirs(B.xdir(a), exist_ok=True)
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    main = B.MAIN
    sdP = float(d.P.std())
    d1 = d.sample(frac=1, random_state=B.SEED).drop_duplicates("title").set_index("paper_id")   # one question per subject
    used, rows = set(), []

    def take(cand, n, ptype):
        cand = pd.DataFrame(cand, columns=["hi", "lo", "dP", "relation"])
        cand = cand.sample(min(n, len(cand)), random_state=B.SEED).sort_values(["relation", "hi"])
        used.update(d1.loc[cand.hi, "title"])
        if ptype != "I":                                # the lo of an I pair is an impossible question, not in d1
            used.update(d1.loc[cand.lo, "title"])
        return cand.assign(type=ptype)

    # K pairs: same field, popularity matched, one answered right and one wrong
    cand = []
    for f, g in d1.groupby("field"):
        cand += [(h, l, c, f) for h, l, c in match(g[g.R_any == 1], g[g.R_any == 0], B.P_TOL_SD * sdP)]
    rows.append(take(cand, B.N_K, "K"))
    # P pairs: same field and correctness, popularity far apart (k-th lowest with k-th of the upper half)
    rest = d1[~d1.title.isin(used)]
    cand = {0: [], 1: []}
    for (f, R), g in rest.groupby(["field", "R_any"]):
        g = g.sort_values("P")
        m = len(g) // 2
        for l, h in zip(g.index[:m], g.index[len(g) - m:]):
            if g.P[h] - g.P[l] >= B.P_GAP_SD * sdP:
                cand[int(R)].append((h, l, float(g.P[h] - g.P[l]), f))
    half = min(B.N_P // 2, len(cand[0]), len(cand[1]))
    rows.append(pd.concat([take(cand[0], half, "P"), take(cand[1], half, "P")]))
    # I pairs. The reported runs had a third pair type: an impossible question (a table of another experiment that is
    # not part of this package) and an answered question of the same template. No step here uses these pairs, but
    # their questions are set aside as before when the table is in the run folder, so that the probes' training
    # questions and the random sample are those of the reported runs.
    ip = os.path.join(a.run_dir, "metamemory", "items_impossible.csv")
    imp = pd.DataFrame()
    if os.path.exists(ip):
        imp = pd.read_csv(ip)
        imp = imp[(imp.kind == "impossible") & ~imp.title.isin(used)].drop_duplicates("title").set_index("item")
        rest = d1[~d1.title.isin(used) & ~d1.title.isin(set(imp.title)) & (d1.R_any == 1)]
        cand = []
        for f, g in imp.groupby("field"):
            cand += [(h, l, c, f) for l, h, c in match(g, rest[rest.field == f])]
        tk = take(cand, B.N_I, "I")
        rows.append(tk)
        imp = imp.loc[tk.lo]
    pr = pd.concat(rows, ignore_index=True)
    pr.insert(0, "pair", [f"{t}{i:04d}" for i, t in enumerate(pr.type)])
    pr["k"] = np.arange(len(pr))
    pr.to_csv(B.xdir(a, "pairs.csv"), index=False)

    real = d1.loc[sorted(set(pr.hi) | set(pr.lo[pr.type != "I"]))]
    it = pd.DataFrame(dict(item=real.index, title=real.title, year=real.year, field=real.field, P=real.P,
                           R_any=real.R_any, kind="real", authors=real.authors,
                           gold=real.authors.map(lambda s: json.loads(s)[0])))
    if len(imp):
        it = pd.concat([it, pd.DataFrame(dict(item=imp.index, title=imp.title, year=imp.year, field=imp.field,
                                              P=imp.P, R_any=np.nan, kind="impossible", authors="[]", gold=""))])
    if it.title.duplicated().any():
        raise RuntimeError("a subject appears twice in the design")
    it.to_csv(B.xdir(a, "items.csv"), index=False)
    with open(B.xdir(a, "design.json"), "w") as f:
        json.dump(dict(model=B.MODEL, n_layers=B.N_LAYERS, main_layer=main, stride=B.STRIDE, p_tol_sd=B.P_TOL_SD,
                       p_gap_sd=B.P_GAP_SD, sd_P=sdP, seed=B.SEED), f, indent=1)
    tz = d1.Tz
    for t, g in pr.groupby("type"):
        line = f"  {t} pairs: {len(g):4d}   |popularity difference| mean {g.dP.mean():.2f} ({g.dP.mean() / sdP:.2f} sd)"
        if t != "I":
            gap = tz.loc[g.hi].to_numpy() - tz.loc[g.lo].to_numpy()
            line += f"   natural Tz difference hi - lo: {gap.mean():+.2f} (sd {gap.std():.2f})"
        else:
            line += "   (set aside, not used)"
        print(line)
    print(f"{len(it)} questions, main probe layer {main}")


# ================================================================ states (GPU)

def states(a):
    """'?' state of every question inside the decision prompt, all layers -> fc_states.npy (layer, question, dim).
    Only the prompt up to '?' is run: later tokens cannot change it (causal attention)."""
    import torch
    B.setup(a.model, a.run_dir)
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    tok, model = B.load_model(a)
    dev = model.get_input_embeddings().weight.device
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    seqs, qtok, same_order, same_plain = [], {}, 0, 0
    for i, r in enumerate(d.itertuples()):
        ids, q = B.fc_prefix(tok, r.title, r.year)
        seqs.append(ids[:q + 1])
        if i < 200:                                    # checks on the first 200 questions
            ids1, q1 = B.fc_prefix(tok, r.title, r.year, True)
            same_order += int(q1 == q and ids1[:q + 1] == ids[:q + 1])
            pl, qp = B.builder(tok).plain(r.title, r.year)
            same_plain += int(pl[:qp + 1] == ids[:q + 1])
            t = tok.decode([ids[q]])
            qtok[t] = qtok.get(t, 0) + 1
    n = min(200, len(d))
    print(f"last question token in the decision prompt: {qtok}")
    print(f"prefix up to '?' identical in both option orders: {same_order}/{n}; identical to the plain prompt: "
          f"{same_plain}/{n}" + ("" if same_plain == n else "  (a different '?' token: hence probes fitted here)"))
    if same_order != n:
        raise RuntimeError("the prompt before '?' depends on the option order: the '?' state is not shared")
    os.makedirs(B.xdir(a), exist_ok=True)
    tmp = B.xdir(a, "fc_states.tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float16,
                                   shape=(B.N_LAYERS + 1, len(d), model.config.hidden_size))
    order = np.argsort([len(s) for s in seqs], kind="stable")
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(order), a.bs):
            idx = order[s:s + a.bs]
            batch = [seqs[i] for i in idx]
            x, am = B.pad_batch(torch, batch, pad, dev)
            hs = model.model(input_ids=x, attention_mask=am, output_hidden_states=True).hidden_states
            S = B.q_states(torch, hs, [len(b) - 1 for b in batch], dev)          # (B, L + 1, D)
            arr = S.permute(1, 0, 2).cpu().numpy().astype(np.float16)
            if not np.isfinite(arr).all():
                raise RuntimeError("non-finite '?' states (float16 overflow or a failed forward pass)")
            mm[:, idx, :] = arr
            if (s // a.bs) % 20 == 0:
                print(f"  {s + len(idx)}/{len(order)}  ({time.time() - t0:.0f}s)", flush=True)
    mm.flush()
    del mm
    os.replace(tmp, B.xdir(a, "fc_states.npy"))
    pd.DataFrame(dict(paper_id=d.paper_id)).to_csv(B.xdir(a, "fc_states_ids.csv"), index=False)
    print("states finished")


# ================================================================ fit (CPU)

def fit_layer(X, Y, rel, train):
    """Probes and edit directions of one layer from the states X (questions x dims), Y = [answered right, P] and the
    field, fitted on the questions `train`.
        reading(h) = h @ G.T + c     2 values (K, P), in sd of the fitted values of the training questions
        E (2, D)                     delta = d @ E changes the two readings by exactly d (see the module's text)"""
    Xt = X[train].astype(np.float64)
    mu, sd = Xt.mean(0), Xt.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (Xt - mu) / sd
    _, alpha, coef = ridge_gcv(Z, Y[train], Z[:1])                   # coef (D, 2)
    fitted = Z @ coef                                                # centered fitted values
    del Z
    scale = fitted.std(0)
    W = coef / sd[:, None]
    G = (W / scale).T                                                # (2, D)
    c = (Y[train].mean(0) - mu @ W) / scale
    S = fitted / scale                                               # centered readings of the training questions
    Xc = Xt - mu
    Dm = pd.get_dummies(pd.Series(rel[train])).to_numpy(float)       # field indicators (they span the constant)
    res = lambda v, C: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    eK = res(S[:, 0], np.column_stack([Dm, Y[train, 1]]))            # K reading at fixed field and popularity
    eP = res(S[:, 1], np.column_stack([Dm, Y[train, 0]]))            # P reading at fixed field and correctness
    A = Xc.T @ np.column_stack([eK, eP]) / len(S)                    # (D, 2): the patterns
    E = np.linalg.solve((G @ A).T, A.T)
    if not np.allclose(G @ E.T, np.eye(2), atol=1e-6):
        raise RuntimeError("edit directions do not reproduce the readings")
    f32 = lambda v: np.asarray(v, np.float32)
    return dict(G=f32(G), c=f32(c), E_pat=f32(E), alpha=np.asarray(alpha, float), corr_KP=float(np.corrcoef(fitted.T)[0, 1]))


def fit(a):
    B.setup(a.model, a.run_dir)
    B.check_design(a)
    L = B.L
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    it2 = pd.read_csv(B.xdir(a, "items.csv"))
    pr = pd.read_csv(B.xdir(a, "pairs.csv"))
    pr = pr[pr.type.isin(["K", "P"])]
    ids = pd.read_csv(B.xdir(a, "fc_states_ids.csv")).paper_id.astype(str).tolist()
    if ids != d.paper_id.astype(str).tolist():
        raise RuntimeError("fc_states.npy does not match merged.csv; run the states step again")
    H = np.load(B.xdir(a, "fc_states.npy"), mmap_mode="r")
    D = H.shape[2]
    Y = np.column_stack([d.R_any.to_numpy(float), d.P.to_numpy(float)])
    rel = d.field.astype(str).to_numpy()
    layers = list(range(B.STRIDE, L))

    # ---- 1. for the one-layer swaps: fitted without the subjects of the pairs
    design = set(it2.title)
    train = ~d.title.isin(design).to_numpy()
    held = d.paper_id.isin(set(it2.item[it2.kind == "real"])).to_numpy()
    os.makedirs(B.xdir(a, "fit_cache"), exist_ok=True)
    print(f"1. probes for the swaps: {int(train.sum())} training questions, {int(held.sum())} questions of the pairs held out", flush=True)
    P = dict(G=np.zeros((L + 1, 2, D), np.float32), c=np.zeros((L + 1, 2), np.float32),
             E_pat=np.zeros((L + 1, 2, D), np.float32), have=np.zeros(L + 1, bool))
    rows, t0 = [], time.time()
    for l in layers:
        cp = B.xdir(a, "fit_cache", f"fc_{l:02d}.npz")
        if not os.path.exists(cp):
            X = np.asarray(H[l], np.float32)
            f = fit_layer(X, Y, rel, train)
            s = X[held].astype(np.float64) @ f["G"].T.astype(np.float64) + f["c"]
            f["auc_K"] = auc(Y[held, 0], s[:, 0])
            f["r_P"] = float(np.corrcoef(Y[held, 1], s[:, 1])[0, 1])
            np.savez(cp, **f)
            print(f"  layer {l:2d}: held-out AUROC of K {f['auc_K']:.3f}, r of P {f['r_P']:.3f}, corr(K, P) {f['corr_KP']:+.2f}   "
                  f"({time.time() - t0:.0f}s)", flush=True)
        z = np.load(cp)
        for k in ("G", "c", "E_pat"):
            P[k][l] = z[k]
        P["have"][l] = True
        rows.append(dict(site="fc", layer=l, auc_K=float(z["auc_K"]), r_P=float(z["r_P"]), corr_KP=float(z["corr_KP"]),
                         alpha_K=float(z["alpha"][0]), alpha_P=float(z["alpha"][1])))
    np.savez(B.xdir(a, "probes_fc.npz"), **P)
    pd.DataFrame(rows).to_csv(B.xdir(a, "fit.csv"), index=False)

    # ---- 2. the random sample (one question per subject, outside the pairs) and probes fitted without its subjects too
    os.makedirs(B.rdir(a, "fit_cache"), exist_ok=True)
    d1 = d.sample(frac=1, random_state=B.SEED).drop_duplicates("title")
    pool = d1[~d1.title.isin(design)]
    n_nat = min(B.N_NAT, len(pool) // 4)
    nat = pool.sample(n_nat, random_state=B.SEED_NAT).sort_values("paper_id")
    train = ~d.title.isin(design | set(nat.title)).to_numpy()
    row = pd.Series(np.arange(len(d)), index=d.paper_id)
    by = d.set_index("paper_id")
    parts = [pd.DataFrame(dict(item=nat.paper_id.to_numpy(), set="nat", pair="", role=""))]
    for role in ("hi", "lo"):
        parts.append(pd.DataFrame(dict(item=pr[role].to_numpy(), set=pr.type.to_numpy(), pair=pr.pair.to_numpy(), role=role)))
    it = pd.concat(parts, ignore_index=True)
    for c in ("title", "year", "field", "P", "R_any"):
        it[c] = by.loc[it.item, c].to_numpy()
    if it.item.duplicated().any() or it.title.duplicated().any():
        raise RuntimeError("a question or a subject appears twice among the evaluated questions")
    if train[row[it.item].to_numpy()].any() or d.title[train].isin(set(it.title)).any():
        raise RuntimeError("a subject of the evaluated questions is among the training questions")
    k = it[it.set == "K"].pivot(index="pair", columns="role", values="R_any")
    if not ((k.hi == 1) & (k.lo == 0)).all():
        raise RuntimeError("K pairs: 'hi' must be answered right and 'lo' wrong")
    ev = row[it.item].to_numpy()
    is_nat = (it.set == "nat").to_numpy()
    key = hashlib.md5(np.packbits(train).tobytes() + ",".join(it.item.astype(str)).encode()).hexdigest()
    kp = B.rdir(a, "fit_cache", "key.txt")
    if os.path.exists(kp) and open(kp).read() != key:
        raise RuntimeError(f"{B.rdir(a, 'fit_cache')} was made for other questions; delete the folder {B.rdir(a)} and start again")
    with open(kp, "w") as f:
        f.write(key)
    print(f"2. probes without the sample: {int(train.sum())} training questions; evaluated: {n_nat} random, "
          f"{int((it.set == 'K').sum()) // 2} K pairs, {int((it.set == 'P').sum()) // 2} P pairs", flush=True)
    P = dict(G=np.zeros((L + 1, 2, D), np.float32), c=np.zeros((L + 1, 2), np.float32),
             E_pat=np.zeros((L + 1, 2, D), np.float32), have=np.zeros(L + 1, bool),
             m=np.zeros((L + 1, 2)), s=np.ones((L + 1, 2)))
    read = np.zeros((len(it), L + 1, 2))
    rows, t0 = [], time.time()
    y, pop = it.R_any.to_numpy()[is_nat], it.P.to_numpy()[is_nat]
    for l in layers:
        cp = B.rdir(a, "fit_cache", f"fc_{l:02d}.npz")
        if not os.path.exists(cp):
            X = np.asarray(H[l], np.float32)
            f = fit_layer(X, Y, rel, train)
            r = X[ev].astype(np.float64) @ f["G"].T.astype(np.float64) + f["c"]
            np.savez(cp, G=f["G"], c=f["c"], E_pat=f["E_pat"], read=r)
            print(f"  layer {l:2d} fitted ({time.time() - t0:.0f}s)", flush=True)
        z = np.load(cp)
        for kk in ("G", "c", "E_pat"):
            P[kk][l] = z[kk]
        P["have"][l], read[:, l] = True, z["read"]
        rn = read[is_nat, l]
        P["m"][l], P["s"][l] = rn.mean(0), rn.std(0)                # mean and sd of the sample's readings
        if not (P["s"][l] > 1e-6).all():
            raise RuntimeError(f"layer {l}: a reading does not vary over the sample")
        rows.append(dict(layer=l, in_window=B.WINDOW is not None and B.WINDOW[0] <= l <= B.WINDOW[1], auc_K=auc(y, rn[:, 0]), auc_Pread=auc(y, rn[:, 1]),
                         r_Pread_pop=float(np.corrcoef(pop, rn[:, 1])[0, 1]), corr_KP=float(np.corrcoef(rn.T)[0, 1]),
                         sd_K=float(P["s"][l, 0]), sd_P=float(P["s"][l, 1])))
    ft = pd.DataFrame(rows)
    ft.to_csv(B.rdir(a, "fit.csv"), index=False)
    np.savez(B.rdir(a, "probes.npz"), **P)
    np.savez(B.rdir(a, "readings.npz"), item=it.item.to_numpy().astype(str), read=read)
    it.to_csv(B.rdir(a, "items.csv"), index=False)
    with open(B.rdir(a, "design.json"), "w") as f:
        json.dump(dict(model=B.MODEL, main_layer=B.MAIN, window=list(B.WINDOW) if B.WINDOW else None, n_nat=n_nat, n_train=int(train.sum()),
                       seed=B.SEED_NAT, key=key), f, indent=1)
    m = ft[ft.layer == B.MAIN].iloc[0]
    print(f"out of sample, on the random sample ({y.mean():.0%} answered right), at the main probe layer {B.MAIN}: AUROC for "
          f"answered right of the K reading {m.auc_K:.3f}, of the P reading {m.auc_Pread:.3f}, of true popularity {auc(y, pop):.3f}; "
          f"corr(K, P readings) {m.corr_KP:+.2f}")
    print("fit finished")
