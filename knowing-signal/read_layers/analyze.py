"""Read layers, the analysis (CPU): does the decision use the knowing signal, where does it read '?', and has the
signal formed there?

1. USE AGAINST VALIDITY (the random sample, within field; base.use_table)
       validity   answered right ~ K reading + P reading     at the main probe layer of the decision prompt's '?'
       use        Tz             ~ K reading + P reading
   Readings from probes fitted without the sample's subjects. A decision that used the two readings as they deserve
   would weight them as the validity row does. Coefficients describe association: how strongly the decision depends
   on a reading is measured by swapping it (LoRA readout repair's evaluation, and part 2 layer by layer).
2. WHERE '?' IS READ (the one-layer swaps of swap.py)
       bP(l), bK(l) = change of Tz toward the partner when the P (K) reading is swapped in layer l alone, in Tz logits
                      per sd of the pair's reading difference at the main probe layer
       share(l)     = bP(l) / sum of bP over the layers (negative values counted as 0)
       window       = the layers between 10% and 90% of the cumulated share: the middle 80% of the reading of '?'
   One-layer effects need not add up to the effect of changing all layers at once: shares describe where the reading
   happens; the sum of bK against the sum of bP is not a measure of how much knowledge is read.
3. HAS THE SIGNAL FORMED THERE (no model needed: the pairs' clean readings)
       A(l)      = share of K pairs in which the question answered right has the higher K reading at layer l (ties
                   half). The two questions have the same field and popularity, so A(l) is how well layer l's K
                   reading tells known from unknown beyond popularity; 0.5 = not at all.
       formed(l) = (A(l) - 0.5) / (largest A of any layer - 0.5)
       F         = sum over layers of share(l) * formed(l): how far the signal has formed in the layers where '?' is
                   read (1 = the decision reads '?' where the signal is at its best)
Intervals: bootstrap over questions (1) or over pairs (2, 3; K and P pairs drawn independently).
Writes locate/layers.csv, layers_numbers.csv, use.csv, window.json (the window, for LoRA readout repair), summary.txt."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from . import base as B
from .swap import loc_layers


def use(a):
    """Part 1 -> (text lines, table) or (a line saying what is missing, None)."""
    cp = B.rdir(a, "clean.npz")
    if not os.path.exists(cp):
        return [f"   ({cp} not found: made by the step  swap)"], None
    it = pd.read_csv(B.rdir(a, "items.csv")).set_index("item")
    cz = np.load(cp)
    if list(cz["item"]) != [str(i) for i in it.index]:
        raise RuntimeError("rewire/clean.npz and rewire/items.csv do not list the same questions")
    nat = (it.set == "nat").to_numpy()
    K, P = cz["read"][nat, B.MAIN, 0], cz["read"][nat, B.MAIN, 1]
    t, r = B.use_table(it.R_any.to_numpy()[nat], K, P, it.field.to_numpy()[nat], {"use: the decision (Tz)": cz["Tz"][nat]})
    t.to_csv(B.ldir(a, "use.csv"), index=False)
    return [f"   {int(nat.sum())} questions of the random sample in {it.field[nat].nunique()} fields, {it.R_any[nat].mean():.0%} answered "
            f"right; readings at layer {B.MAIN}; within field r(K reading, P reading) = {r:+.2f}",
            B.use_text(t)], t


def analyze(a):
    B.setup(a.model, a.run_dir)
    B.check_design(a)
    MAIN = B.MAIN
    rng = np.random.default_rng(0)
    os.makedirs(B.ldir(a), exist_ok=True)
    pr = pd.read_csv(B.xdir(a, "pairs.csv")).set_index("pair")
    cz = np.load(B.ldir(a, "clean.npz"), allow_pickle=True)
    pos = {i: j for j, i in enumerate(cz["item"])}
    Tz0, RD = pd.Series(cz["Tz"], index=cz["item"]), cz["read"]
    layers = loc_layers()
    r = pd.read_csv(B.ldir(a, "results.csv")).drop_duplicates(["pair", "role", "l"], keep="last")
    r = r[r.l.isin(layers)].copy()
    r["d"] = r.Tz - r.rec.map(Tz0)

    # ---- per pair type: E (pairs x layers) = change of Tz toward the partner; D = the pair's reading difference at the
    #      main layer; cnt = how often each pair is drawn in each bootstrap sample
    X = {}
    for ptype, v in (("K", 0), ("P", 1)):
        w = r[r.type == ptype].pivot_table(index="pair", columns=["l", "role"], values="d")
        E = ((w.xs("up", level="role", axis=1) - w.xs("down", level="role", axis=1)) / 2).dropna()
        if list(E.columns) != layers or len(E) < 20:
            raise RuntimeError(f"results.csv is incomplete for the {ptype} pairs ({len(E)} complete pairs); finish the step  swap")
        hi, lo = np.array([pos[pr.hi[p]] for p in E.index]), np.array([pos[pr.lo[p]] for p in E.index])
        J = rng.integers(0, len(E), (B.N_BOOT, len(E)))
        cnt = np.stack([np.bincount(j, minlength=len(E)) for j in J]).astype(float)
        D = RD[hi, MAIN, v] - RD[lo, MAIN, v]
        X[ptype] = dict(E=E.to_numpy(), D=D, cnt=cnt, hi=hi, lo=lo, n=len(E))
    slope = lambda x: (x["E"].sum(0) / x["D"].sum(), (x["cnt"] @ x["E"]) / (x["cnt"] @ x["D"])[:, None])   # value, draws
    bP, bP_b = slope(X["P"])
    bK, bK_b = slope(X["K"])
    share = lambda b: np.clip(b, 0, None) / np.clip(b, 0, None).sum(-1, keepdims=True)
    sh, sh_b = share(bP), share(bP_b)

    # ---- formation: in how many K pairs the question answered right has the higher K reading at layer l
    k = X["K"]
    gap = RD[k["hi"]][:, layers, 0] - RD[k["lo"]][:, layers, 0]                    # (pair, layer)
    win = (gap > 0) + 0.5 * (gap == 0)
    A, A_b = win.mean(0), (k["cnt"] @ win) / k["cnt"].sum(1, keepdims=True)
    formed = lambda x: (x - 0.5) / (x.max(-1, keepdims=True) - 0.5)
    fm, fm_b = formed(A), formed(A_b)
    gp = RD[X["P"]["hi"]][:, layers, 1] - RD[X["P"]["lo"]][:, layers, 1]            # the same for the P reading on P pairs
    AP = ((gp > 0) + 0.5 * (gp == 0)).mean(0)

    ci = lambda v0, b: (float(v0), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
    f = lambda t, k_=2: f"{t[0]:+.{k_}f} [{t[1]:+.{k_}f}, {t[2]:+.{k_}f}]"
    F = ci((sh * fm).sum(), (sh_b * fm_b).sum(1))                                   # K and P pairs drawn independently
    cum = np.cumsum(sh)
    lo80, hi80 = layers[int(np.searchsorted(cum, 0.10))], layers[int(np.searchsorted(cum, 0.90))]
    centre = float((sh * np.array(layers)).sum())
    best = layers[int(np.argmax(A))]
    at90 = next(l for l, x in zip(layers, fm) if x >= 0.9)
    before = float(sh[np.array(layers) < at90].sum())

    tab = pd.DataFrame({"layer": layers,
                        "bP: Tz per sd, P swap": [f((bP[i], *np.percentile(bP_b[:, i], [2.5, 97.5])), 3) for i in range(len(layers))],
                        "share of reading": [f"{x:.0%}" if x >= 0.005 else "" for x in sh],
                        "bK: Tz per sd, K swap": [f((bK[i], *np.percentile(bK_b[:, i], [2.5, 97.5])), 3) for i in range(len(layers))],
                        "A: K tells right from wrong": [f"{x:.3f}" for x in A], "formed": [f"{x:.2f}" for x in fm],
                        "": ["<- main probe layer" if l == MAIN else ("<- window" if lo80 <= l <= hi80 else "") for l in layers]})
    tab.to_csv(B.ldir(a, "layers.csv"), index=False)
    pd.DataFrame(dict(layer=layers, bP=bP, bP_lo=np.percentile(bP_b, 2.5, 0), bP_hi=np.percentile(bP_b, 97.5, 0), share=sh, bK=bK,
                      bK_lo=np.percentile(bK_b, 2.5, 0), bK_hi=np.percentile(bK_b, 97.5, 0), A=A, formed=fm, A_P=AP)
                 ).to_csv(B.ldir(a, "layers_numbers.csv"), index=False)
    prev = B.WINDOW
    with open(B.ldir(a, "window.json"), "w") as fh:
        json.dump(dict(window=[int(lo80), int(hi80)], centre=centre), fh)
    lines = ["=" * 118,
             f"READ LAYERS   ({B.MODEL}; main probe layer {MAIN})", "",
             "1. Use against validity, within field (coefficients with 95% CI, bootstrap over questions)",
             *use(a)[0], "",
             f"2. Where '?' is read, and 3. whether the knowing signal has formed there   ({X['K']['n']} K pairs, {X['P']['n']} P pairs; "
             f"one-layer swaps, restored in the layer above; slopes with 95% CI, bootstrap over pairs)",
             f"   checks, worst forward pass: reading against its target {r.err.max():.3f} sd; '?' state in the layer above against the "
             f"clean one {r.rst.max():.1e} (relative)",
             tab.to_string(index=False), "",
             f"   where '?' is read      the middle 80% of the reading lies in layers {lo80}..{hi80} (the window, written to "
             f"locate/window.json for LoRA readout repair); its centre (share-weighted mean layer) is {centre:.1f}",
             f"   where the signal forms A is largest at layer {best} ({A.max():.3f}); it reaches 90% of its formation at layer {at90}; "
             f"{before:.0%} of the reading of '?' happens below that layer",
             f"   F = formation of the knowing signal in the layers where '?' is read (share-weighted):  {f(F)}",
             f"       (A of the P reading on P pairs is between {AP.min():.3f} and {AP.max():.3f} over the layers)", "",
             *([f"   (locate/window.json had {prev[0]}..{prev[1]} before this analysis)"] if prev and tuple(prev) != (lo80, hi80) else []),
             "Reading: part 1, a decision that used the readings as they deserve would weight them as the validity row does. Part 2",
             "says in which layers the decision reads '?'; part 3 whether the knowing signal is there in those layers: F near 1 = the",
             "decision reads '?' where the signal is as good as it gets, so a weak use of it is not a matter of reading too early.",
             "One-layer effects need not add up to the effect of changing all layers at once: the table says where things are."]
    txt = "\n".join(lines)
    print(txt)
    with open(B.ldir(a, "summary.txt"), "w") as fh:
        fh.write(txt + "\n")
