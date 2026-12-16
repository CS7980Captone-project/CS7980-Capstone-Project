"""Probe, the CPU steps.

fit      ridge probes on the '?' states (hidden.h5) for two targets, at every layer (or --layers):
             answered right (R_any)      the knowing signal
             popularity P = log(1 + citations)
         features standardized with training-fold statistics; ridge with the penalty chosen per target by exact
         leave-one-out inside the training fold (common.probes.ridge_gcv); 5 folds, every question scored out of fold.
         Folds (--folds):
             subject   by subject (common.probes.stable_fold): every question about a subject (here: a paper title) in the same fold  [default]
             strata    as the earlier probe_nopca.py: stratified by popularity bin x answered right, seed 42
         The layer is chosen on one half of the questions (by subject, or as probe_nopca.py for strata) and the
         numbers are given for all questions and for the other half, so the reported number is not the best of
         many tries. Control: the R_any probe at the main layer on shuffled labels.
analyze  the summary: at the main probe layer, AUROC of the probe for answered right; its rank partial correlation
         with answered right given citation bin x field ("beyond popularity"); the AUROC of the model's own
         decision Tz for answered right; the layer table; the MLP comparison (mlp.py) if it ran.

The main probe layer is the one in <run_dir>/probe_nopca/best_layers.csv, which every other experiment uses. If that
file is missing (a new model), fit writes it with the layers chosen here.
Writes <run_dir>/probe (folds by subject) or <run_dir>/probe_strata: cache/, layers.csv, scores.npz, summary.txt."""

from __future__ import annotations

import hashlib
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common.probes import K, auc, load_table, ridge_gcv, stable_fold

TARGETS = ["R_any", "P"]
SEED = 42
N_BOOT = 1000


def odir(a, *p):
    return os.path.join(a.run_dir, "probe" if a.folds == "subject" else "probe_strata", *p)


def folds(d, kind):
    """(fold of every question, half: 0 = the half the layer is chosen on, 1 = the other)."""
    if kind == "subject":
        fold = np.array([stable_fold(t) for t in d.title])
        half = np.array([int(hashlib.md5(("half|" + str(t).strip().lower()).encode()).hexdigest(), 16) % 2 for t in d.title])
        return fold, half
    from sklearn.model_selection import StratifiedKFold              # probe_nopca.make_folds, unchanged
    fold = np.empty(len(d), dtype=int)
    strata = d.citation_bin.astype(str) + "_" + d.R_any.astype(str)
    cv = StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED)
    for f, (_, te) in enumerate(cv.split(np.zeros(len(d)), strata)):
        fold[te] = f
    half = np.zeros(len(d), dtype=int)
    rng = np.random.default_rng(SEED)
    for _, g in d.groupby(strata).groups.items():
        g = rng.permutation(np.array(g))                  # a copy: may be read-only
        half[g[len(g) // 2:]] = 1
    return fold, half


def standardize(Xtr, Xte):
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd[sd < 1e-8] = 1.0
    return (Xtr - mu) / sd, (Xte - mu) / sd


def probe_layer(X, Y, fold):
    """Out-of-fold predictions (questions x targets) and the penalties (folds x targets); probe_nopca.probe_layer."""
    oof, alphas = np.zeros(Y.shape), []
    if float(X.std(0).max()) < 1e-6:                    # the same vector for every question (the embedding of '?')
        return np.tile(Y.mean(0), (len(Y), 1)), np.full((len(np.unique(fold)), Y.shape[1]), np.nan)
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        Xtr, Xte = standardize(X[tr], X[te])
        oof[te], al, _ = ridge_gcv(Xtr, Y[tr], Xte)
        alphas.append(al)
    return oof, np.array(alphas)


def r2(y, p):
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def beyond(d, s):
    """Rank partial correlation of the score s with answered right, given citation bin x field."""
    C = np.column_stack([np.ones(len(d)), pd.get_dummies(d.citation_bin.astype(str) + "|" + d.field.astype(str),
                                                         drop_first=True).to_numpy(float)])
    res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
    return float(np.corrcoef(res(rankdata(s)), res(rankdata(d.R_any.to_numpy(float))))[0, 1])


def read_states(run_dir, d, layers):
    """'?' states (questions x layers x dims, float16) of the questions of d, rows matched by paper_id."""
    import h5py
    with h5py.File(os.path.join(run_dir, "hidden.h5"), "r") as h5:
        if "done" in h5 and not h5["done"][:].all():
            raise RuntimeError("hidden.h5 is not complete; finish the step  states")
        pid = [p.decode() if isinstance(p, bytes) else str(p) for p in h5["paper_id"][:]]
        pos = {p: i for i, p in enumerate(pid)}
        idx = np.array([pos[str(p)] for p in d.paper_id])
        nh = h5["H_last_query"].shape[1]
        layers = [l for l in layers if 0 <= l < nh] if layers else list(range(nh))
        H = h5["H_last_query"][:] if len(layers) == nh else h5["H_last_query"][:, sorted(layers), :]
    return H[idx], (list(range(nh)) if len(layers) == nh else sorted(layers))


def main_layers(run_dir):
    p = os.path.join(run_dir, "probe_nopca", "best_layers.csv")
    if not os.path.exists(p):
        return None
    return pd.read_csv(p).set_index("target").layer_chosen_on_A.astype(int).to_dict()


def fit(a):
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    os.makedirs(odir(a, "cache"), exist_ok=True)
    want = [int(x) for x in a.layers.split(",")] if a.layers else None
    t0 = time.time()
    H, layers = read_states(a.run_dir, d, want)
    print(f"{len(d)} papers, {d.title.nunique()} titles; states {H.shape} read in {time.time() - t0:.0f}s; folds by {a.folds}", flush=True)
    fold, half = folds(d, a.folds)
    key = hashlib.md5(fold.tobytes() + half.tobytes() + d.paper_id.astype(str).str.cat().encode()).hexdigest()[:12]
    Y = d[TARGETS].to_numpy(float)
    A, Bh = half == 0, half == 1
    rows, oof_R, oof_P = [], [], []
    for j, l in enumerate(layers):
        cp = odir(a, "cache", f"layer_{l:03d}.npz")
        if os.path.exists(cp) and str(np.load(cp)["key"]) == key:
            z = np.load(cp)
            oof, al = z["oof"], z["alphas"]
        else:
            oof, al = probe_layer(H[:, j, :].astype(np.float32), Y, fold)
            np.savez(cp, oof=oof, alphas=al, key=key)
            print(f"  layer {l:3d}: AUROC {auc(Y[:, 0], oof[:, 0]):.4f}, R2 of P {r2(Y[:, 1], oof[:, 1]):.3f}  ({time.time() - t0:.0f}s)", flush=True)
        oof_R.append(oof[:, 0])
        oof_P.append(oof[:, 1])
        rows.append(dict(layer=l, auroc_all=auc(Y[:, 0], oof[:, 0]), auroc_A=auc(Y[A, 0], oof[A, 0]), auroc_B=auc(Y[Bh, 0], oof[Bh, 0]),
                         beyond_popularity=beyond(d, oof[:, 0]), r2_P_all=r2(Y[:, 1], oof[:, 1]), r2_P_A=r2(Y[A, 1], oof[A, 1]),
                         r2_P_B=r2(Y[Bh, 1], oof[Bh, 1]), alpha_R=float(np.nanmedian(al[:, 0])) if np.isfinite(al).any() else np.nan))
    t = pd.DataFrame(rows)
    t.to_csv(odir(a, "layers.csv"), index=False)
    chosen = {"R_any": int(t.layer[t.auroc_A.idxmax()]), "P": int(t.layer[t.r2_P_A.idxmax()])}
    main = main_layers(a.run_dir)
    if main is None:
        os.makedirs(os.path.join(a.run_dir, "probe_nopca"), exist_ok=True)
        pd.DataFrame(dict(target=list(chosen), layer_chosen_on_A=list(chosen.values()))).to_csv(
            os.path.join(a.run_dir, "probe_nopca", "best_layers.csv"), index=False)
        main = chosen
        print(f"probe_nopca/best_layers.csv written: {chosen}")
    L = main["R_any"]
    if L not in layers:
        raise RuntimeError(f"the main probe layer {L} is not among the fitted layers; add it to --layers")
    j = layers.index(L)
    ysh = np.random.default_rng(SEED).permutation(Y[:, 0])
    sh, _ = probe_layer(H[:, j, :].astype(np.float32), ysh[:, None], fold)
    np.savez(odir(a, "scores.npz"), paper_id=np.array(d.paper_id.astype(str).tolist()), layers=np.array(layers), oof_R=np.array(oof_R),
             oof_P=np.array(oof_P), fold=fold, half=half, chosen_R=chosen["R_any"], chosen_P=chosen["P"], main=L,
             shuffled_auroc=auc(ysh, sh[:, 0]))
    print(f"fit finished ({time.time() - t0:.0f}s)")
    analyze(a)


def analyze(a):
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    z = np.load(odir(a, "scores.npz"))
    if list(z["paper_id"]) != d.paper_id.astype(str).tolist():
        raise RuntimeError("scores.npz lists other questions than merged.csv; run the step  fit  again")
    t = pd.read_csv(odir(a, "layers.csv")).set_index("layer")
    layers, L = list(z["layers"]), int(z["main"])
    j = layers.index(L)
    s = z["oof_R"][j]
    y = d.R_any.to_numpy()
    half = z["half"]
    rng = np.random.default_rng(0)
    J = rng.integers(0, len(d), (N_BOOT, len(d)))
    ci = lambda f: tuple(np.percentile([f(jj) for jj in J], [2.5, 97.5]))
    a_ci = ci(lambda jj: auc(y[jj], s[jj]))
    tz_ci = ci(lambda jj: auc(y[jj], d.Tz.to_numpy()[jj]))
    b_ci = ci(lambda jj: beyond(d.iloc[jj], s[jj]))
    cR, cP = int(z["chosen_R"]), int(z["chosen_P"])
    lines = [f"PROBE   (plain prompt '?'; {len(d)} papers, {y.mean():.0%} answered right; folds by "
             f"{'title (subject)' if a.folds == 'subject' else 'citation bin x answered right (as probe_nopca.py)'}; main probe layer {L})", "",
             "1. The knowing signal at the main probe layer (out-of-fold; 95% CI by bootstrap over papers)",
             f"   AUROC of the probe for answered right            {auc(y, s):.3f} [{a_ci[0]:.3f}, {a_ci[1]:.3f}]   (on the half the layer was not "
             f"chosen on: {auc(y[half == 1], s[half == 1]):.3f})",
             f"   beyond popularity: rank partial correlation       {beyond(d, s):+.3f} [{b_ci[0]:+.3f}, {b_ci[1]:+.3f}]   (given citation bin x field)",
             f"   AUROC of the model's decision Tz                  {auc(y, d.Tz.to_numpy()):.3f} [{tz_ci[0]:.3f}, {tz_ci[1]:.3f}]",
             f"   AUROC of popularity P alone                       {auc(y, d.P.to_numpy()):.3f}",
             f"   control: the probe on shuffled labels              {float(z['shuffled_auroc']):.3f}",
             f"   popularity probe at layer {L}: R2 {t.r2_P_all[L]:.3f}",
             f"   layer chosen here on one half: answered right {cR} (AUROC on the other half {t.auroc_B[cR]:.3f}), popularity {cP} (R2 on the "
             f"other half {t.r2_P_B[cP]:.3f})" + ("" if cR == L else f";  the main layer {L} comes from probe_nopca/best_layers.csv"), "",
             "2. Every layer (out-of-fold, all questions)",
             t[["auroc_all", "auroc_A", "auroc_B", "beyond_popularity", "r2_P_all"]].round(3).to_string()]
    mp = odir(a, "mlp.csv")
    if os.path.exists(mp):
        m = pd.read_csv(mp).iloc[0]
        lines += ["", f"3. MLP against the linear probe at layer {int(m.layer)} (mlp.py; same states and folds)",
                  f"   linear {m.linear:.3f}, MLP {m.mlp:.3f}, MLP - linear {m['diff']:+.4f} [{m.diff_lo:+.4f}, {m.diff_hi:+.4f}] (paired bootstrap); "
                  f"MLP on shuffled labels {m.shuffled:.3f}; weight decays chosen {m.weight_decays}"]
    txt = "\n".join(lines)
    print(txt)
    with open(odir(a, "summary.txt"), "w") as f:
        f.write(txt + "\n")
