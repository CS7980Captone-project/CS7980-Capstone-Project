"""Hart test, the analysis: on the papers answered wrongly, the rank partial correlation, given citation bin x
field, of each judgment with recognition = P(right option) (run.py):
    the knowing signal   the probe's out-of-fold score at the main probe layer (probe/scores.npz)
    Tz                   the model's own decision, logit("answer directly") - logit("search")
95% CIs by bootstrap over papers.
Reads <run_dir>/hart/results.csv, or the reported runs' <run_dir>/rjr/results.csv (its column p_real) where the first is
missing. Writes <run_dir>/hart/summary.txt."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from common.probes import load_table

from .run import hdir

N_BOOT = 1000


def analyze(a):
    d = load_table(os.path.join(a.run_dir, "merged.csv"))
    sp = os.path.join(a.run_dir, a.probe_dir, "scores.npz")
    if not os.path.exists(sp):
        raise RuntimeError(f"{sp} not found: run  python -m probe fit  first")
    z = np.load(sp)
    if list(z["paper_id"]) != d.paper_id.astype(str).tolist():
        raise RuntimeError("probe scores list other papers than merged.csv")
    L = int(z["main"])
    d["probe"] = z["oof_R"][list(z["layers"]).index(L)]
    rp_ = hdir(a, "results.csv")
    if not os.path.exists(rp_):
        rp_ = os.path.join(a.run_dir, "rjr", "results.csv")
    res = pd.read_csv(rp_).drop_duplicates("paper_id", keep="last")[["paper_id", "p_real"]]
    res["pid"] = res.paper_id.astype(str)
    w = d[d.R_any == 0].assign(pid=lambda x: x.paper_id.astype(str)).merge(res[["pid", "p_real"]], on="pid").reset_index(drop=True)
    n = len(w)
    C = np.column_stack([np.ones(n), pd.get_dummies(w.citation_bin.astype(str) + "|" + w.field.astype(str), drop_first=True).to_numpy(float)])
    resid = lambda v, M: v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
    pc = lambda x, y, M: float(np.corrcoef(resid(rankdata(x), M), resid(rankdata(y), M))[0, 1])
    y = w.p_real.to_numpy()
    J = np.random.default_rng(0).integers(0, n, (N_BOOT, n))
    B = {v: np.array([pc(w[v].to_numpy()[j], y[j], C[j]) for j in J]) for v in ("probe", "Tz")}
    f = lambda v0, b: f"{v0:+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"
    val = {v: pc(w[v], y, C) for v in B}
    lines = [f"HART TEST   ({n} papers answered wrongly; recognition = P(right option) among four, mean of the four orders; "
             f"source {os.path.relpath(rp_, a.run_dir)}; probe at layer {L}, {a.probe_dir}/scores.npz)",
             "",
             "rank partial correlation with recognition, given citation bin x field (95% CI, bootstrap over papers)",
             f"   knowing signal (probe)   {f(val['probe'], B['probe'])}",
             f"   decision Tz              {f(val['Tz'], B['Tz'])}"]
    txt = "\n".join(lines)
    print(txt)
    os.makedirs(hdir(a), exist_ok=True)
    with open(hdir(a, "summary.txt"), "w") as fh:
        fh.write(txt + "\n")
