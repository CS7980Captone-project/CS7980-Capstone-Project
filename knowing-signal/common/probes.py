"""The question table, the '?' states and the linear probes.

A run folder of a model (made by the base pipeline) holds
    merged.csv                    one row per question: paper_id, title, year, field, citations, citation_bin, authors,
                                  n_match / n_hal / n_unretr (scoring of the model's answer), T_fc, T_fc_swapped
    hidden.h5                     H_last_query [question, layer, dim]: the state at the last token of the question ('?')
                                  of the plain prompt; paper_id
    probe_nopca/best_layers.csv   the layer chosen for each probe target on one half of the questions
Probes are ridge regressions on standardized states, cross-fitted by subject (K folds by the subject's name), with the
penalty of each target chosen by exact leave-one-out."""

from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

K = 5                                    # folds
ALPHAS = np.logspace(-1, 7, 33)          # standardized high-dimensional features need large penalties


# ---------------------------------------------------------------- data

def tz_from_orders(d):
    """Position-debiased self-report in logits: mean of logit P(answer) over the two option orders.

    Computed from T_fc and T_fc_swapped directly with a 1e-30 floor. The earlier version took
    logit(T_fc_debiased) with a 1e-6 floor, which is harmless for Qwen (no probability below 1e-6)
    but ties most papers of a model that almost never chooses "answer" (Llama: T_fc_swapped ~ 0),
    leaving only one option order and many ties.
    """
    if {"T_fc", "T_fc_swapped"} <= set(d.columns):
        lo, hi = 1e-30, 1 - 1e-7          # float32 probabilities: 1 - 1e-7 is the largest value below 1
        lg = lambda p: np.log(p) - np.log1p(-p)
        return (lg(d.T_fc.clip(lo, hi)) + lg(d.T_fc_swapped.clip(lo, hi))) / 2
    t = d.T_fc_debiased.clip(1e-6, 1 - 1e-6)
    return np.log(t / (1 - t))


def load_table(path):
    d = pd.read_csv(path)
    if d.paper_id.duplicated().any():
        raise ValueError("duplicate paper_id in merged.csv")
    d["P"] = np.log1p(d.citations)
    d["R_any"] = (d.n_match > 0).astype(int)
    d["R_strict"] = ((d.n_hal == 0) & (d.n_unretr == 0) & (d.n_match > 0)).astype(int)
    d["Tz"] = tz_from_orders(d)
    d["n_authors"] = d.authors.apply(lambda s: len(json.loads(s)))
    return d.reset_index(drop=True)


def load_q_states(run_dir, d, layers):
    """'?' states of the questions in d (rows of hidden.h5 matched by paper_id), layers in sorted order."""
    import h5py
    with h5py.File(os.path.join(run_dir, "hidden.h5"), "r") as h5:
        pids = [p.decode() if isinstance(p, bytes) else str(p) for p in h5["paper_id"][:]]
        pos = {p: i for i, p in enumerate(pids)}
        idx = np.array([pos[str(p)] for p in d.paper_id])
        H = h5["H_last_query"][:, sorted(layers), :]
    return H[idx]


def main_layer(run_dir):
    """The layer of the probe for 'answered right' (R_any), chosen on one half of the questions for this model."""
    best = pd.read_csv(os.path.join(run_dir, "probe_nopca", "best_layers.csv")).set_index("target")
    return int(best.loc["R_any", "layer_chosen_on_A"])


# ---------------------------------------------------------------- probes

def thin_svd(X):
    """Thin SVD of X (n x d) through the d x d Gram matrix: much faster than a direct
    SVD when n > d. The two large products run in float32, the eigendecomposition in
    float64. Returns U, s, Vt with s in descending order."""
    from scipy.linalg import eigh, svd
    if X.shape[0] <= X.shape[1]:
        return svd(np.asarray(X, dtype=np.float64), full_matrices=False,
                   lapack_driver="gesdd", check_finite=False)
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    w, V = eigh((X32.T @ X32).astype(np.float64), driver="evd", check_finite=False)
    keep = w > w.max() * 1e-10
    w, V = w[keep][::-1], np.ascontiguousarray(V[:, keep][:, ::-1])
    s = np.sqrt(w)
    U = (X32 @ V.astype(np.float32)).astype(np.float64) / s
    return U, s, V.T


def ridge_gcv(Xtr, Ytr, Xte, alphas=ALPHAS):
    """Ridge with a separate alpha per target, chosen by exact leave-one-out on the
    training rows (one SVD for all alphas and targets). Xtr must be centered."""
    ymean = Ytr.mean(0)
    Yc = Ytr - ymean
    U, s, Vt = thin_svd(Xtr)
    UtY = U.T @ Yc
    U2 = U * U
    s2 = s * s
    best = np.full(Yc.shape[1], np.inf)
    best_a = np.zeros(Yc.shape[1])
    for a in alphas:
        f = s2 / (s2 + a)
        fitted = U @ (f[:, None] * UtY)
        h = U2 @ f
        loo = (Yc - fitted) / (1.0 - h)[:, None]
        mse = (loo ** 2).mean(0)
        better = mse < best
        best[better] = mse[better]
        best_a[better] = a
    coef = np.empty((Xtr.shape[1], Yc.shape[1]))
    for j, a in enumerate(best_a):
        coef[:, j] = Vt.T @ ((s / (s2 + a)) * UtY[:, j])
    return Xte.astype(np.float64) @ coef + ymean, best_a, coef


def stable_fold(title, k=K):
    return int(hashlib.md5(str(title).strip().lower().encode()).hexdigest(), 16) % k


class CrossFit:
    """Ridge probes (R_any, P) cross-fitted by subject; new states are scored by the fold model of their subject."""

    def __init__(self, X, Y, fold):
        self.models = []
        for f in range(K):
            tr = fold != f
            Xtr = X[tr].astype(np.float64)
            mu, sd = Xtr.mean(0), Xtr.std(0)
            sd[sd < 1e-8] = 1.0
            Z = (Xtr - mu) / sd
            del Xtr
            _, _, coef = ridge_gcv(Z, Y[tr], Z[:1])
            del Z
            self.models.append((mu, sd, coef, Y[tr].mean(0)))
        self.oof = self.score(X, fold)

    def score(self, X, fold):
        out = np.zeros((len(X), self.models[0][2].shape[1]))
        for f, (mu, sd, coef, ym) in enumerate(self.models):
            m = fold == f
            if m.any():
                out[m] = ((X[m].astype(np.float64) - mu) / sd) @ coef + ym
        return out


def auc(y, s):
    """AUROC with ties counted half."""
    y = np.asarray(y, bool)
    n1, n0 = y.sum(), (~y).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
