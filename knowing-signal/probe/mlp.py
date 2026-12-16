"""Probe, appendix: is a linear probe enough? A one-hidden-layer MLP against the ridge probe at the main probe layer,
on the same '?' states (hidden.h5) and the same folds (fit's scores.npz).

  MLP   states -> 256 (GELU, dropout 0.3) -> 1, AdamW (lr 1e-3, batch 512), class-weighted BCE. Inside each training
        fold 15% of the questions (stratified by the label) are held out to choose the weight decay from
        {1e-3, 1e-2, 1e-1} and the stopping epoch (validation AUROC, patience 20, at most 300 epochs); the outer test
        fold takes part in no choice.
  out   AUROC of both, MLP - linear with a paired bootstrap 95% CI; the MLP on shuffled labels.
GPU: minutes (CPU works, slowly). Writes <run_dir>/probe/mlp.csv, mlp_scores.npz; `analyze` adds them to the summary."""

from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd

from common.probes import auc, load_table

from .fit import odir, read_states, standardize

WEIGHT_DECAYS, HIDDEN, DROPOUT, VAL_FRAC = [1e-3, 1e-2, 1e-1], 256, 0.3, 0.15
LR, BATCH, MAX_EPOCHS, PATIENCE, SEED = 1e-3, 512, 300, 20, 0
N_BOOT = 1000


def inner_split(y, frac, seed):
    """Stratified hold-out inside a training fold (for the weight decay and the stopping epoch)."""
    rng = np.random.default_rng(seed)
    val = np.zeros(len(y), bool)
    for c in (0, 1):
        idx = np.where(y == c)[0]
        val[rng.choice(idx, max(2, int(round(len(idx) * frac))), replace=False)] = True
    return val


def fit_predict(Xtr, ytr, Xte, wd, device, seed, val):
    """Train on Xtr[~val]; after every epoch the AUROC on Xtr[val]; -> test scores at the best epoch, that AUROC."""
    import torch
    from torch import nn
    torch.manual_seed(seed)
    T = lambda v: torch.as_tensor(np.asarray(v, np.float32), device=device)
    Xa, ya, Xv, Xt = T(Xtr[~val]), T(ytr[~val]), T(Xtr[val]), T(Xte)
    net = nn.Sequential(nn.Linear(Xtr.shape[1], HIDDEN), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(HIDDEN, 1)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=wd)
    pos = float((ytr[~val] == 0).sum() / max(1, (ytr[~val] == 1).sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos, device=device))
    g = torch.Generator(device="cpu").manual_seed(seed)
    best, best_te, bad = -1.0, None, 0
    for _ in range(MAX_EPOCHS):
        net.train()
        perm = torch.randperm(len(Xa), generator=g).to(device)
        for b in range(0, len(perm), BATCH):
            j = perm[b:b + BATCH]
            opt.zero_grad()
            loss_fn(net(Xa[j]).squeeze(1), ya[j]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = auc(ytr[val], net(Xv).squeeze(1).cpu().numpy())
            if v > best:
                best, best_te, bad = v, net(Xt).squeeze(1).cpu().numpy(), 0
            else:
                bad += 1
        if bad >= PATIENCE:
            break
    return best_te, best


def mlp_oof(X, y, fold, device, tag=""):
    oof, wds, t0 = np.zeros(len(y)), [], time.time()
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        Xtr, Xte = standardize(X[tr], X[te])
        val = inner_split(y[tr], VAL_FRAC, SEED + int(f))
        res = [fit_predict(Xtr, y[tr], Xte, wd, device, SEED + int(f), val) for wd in WEIGHT_DECAYS]
        k = int(np.argmax([r[1] for r in res]))
        oof[te] = res[k][0]
        wds.append(WEIGHT_DECAYS[k])
        print(f"  {tag} fold {f}: weight decay {WEIGHT_DECAYS[k]}, validation AUROC {res[k][1]:.4f}  ({time.time() - t0:.0f}s)", flush=True)
    return oof, wds


def mlp(a):
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    z = np.load(odir(a, "scores.npz"))
    if list(z["paper_id"]) != d.paper_id.astype(str).tolist():
        raise RuntimeError("scores.npz lists other questions than merged.csv; run the step  fit  again")
    L = int(z["main"])
    lin = z["oof_R"][list(z["layers"]).index(L)]
    fold = z["fold"]
    X = read_states(a.run_dir, d, [L])[0][:, 0, :].astype(np.float32)
    y = d.R_any.to_numpy(float)
    m, wds = mlp_oof(X, y, fold, device, "MLP")
    ys = np.random.default_rng(1).permutation(y)
    sh, _ = mlp_oof(X, ys, fold, device, "shuffled")
    J = np.random.default_rng(0).integers(0, len(y), (N_BOOT, len(y)))
    db = np.array([auc(y[j], m[j]) - auc(y[j], lin[j]) for j in J])
    out = dict(layer=L, linear=auc(y, lin), mlp=auc(y, m), diff=auc(y, m) - auc(y, lin), diff_lo=np.percentile(db, 2.5),
               diff_hi=np.percentile(db, 97.5), shuffled=auc(ys, sh), weight_decays=",".join(map(str, wds)), device=device)
    pd.DataFrame([out]).to_csv(odir(a, "mlp.csv"), index=False)
    np.savez(odir(a, "mlp_scores.npz"), paper_id=z["paper_id"], mlp=m, linear=lin, fold=fold)
    print(f"layer {L}: linear {out['linear']:.4f}, MLP {out['mlp']:.4f}, MLP - linear {out['diff']:+.4f} [{out['diff_lo']:+.4f}, "
          f"{out['diff_hi']:+.4f}]; shuffled {out['shuffled']:.4f}")
