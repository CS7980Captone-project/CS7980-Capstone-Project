"""CPU test of the probe fit and the Hart analysis on synthetic data (no model, no data): states in which one layer
carries the knowing latent, recognition that follows the latent on the questions answered wrongly, and a decision that
follows popularity only. fit must pick that layer and score it out of fold; the Hart analysis must return the known
partial correlations (checked against an independent computation).      python tests/test_probe_hart_synthetic.py"""
import json
import os
import sys
import tempfile
import types

import h5py
import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from common.probes import auc                      # noqa: E402
from hart_test.analyze import analyze as hart      # noqa: E402
from probe import fit as PF                         # noqa: E402

rng = np.random.default_rng(0)
C = tempfile.mkdtemp()
n, nl, D, GOOD = 1500, 6, 24, 3
subj = rng.integers(0, 1100, n)                     # some subjects with several questions
pop = rng.standard_normal(1100)[subj]
k = 0.8 * rng.standard_normal(1100)[subj] + 0.5 * pop
R = (k + 0.6 * rng.standard_normal(n) > 0.3).astype(int)
bins = pd.cut(pop, [-9, -0.5, 0.5, 9], labels=["low", "mid", "high"]).astype(str)
d = pd.DataFrame(dict(paper_id=[f"q{i}" for i in range(n)], title=[f"subject {s}" for s in subj], year=rng.integers(0, 4, n),
                      field=[f"rel{x}" for x in rng.integers(0, 4, n)], citations=np.exp(3 + pop), citation_bin=bins,
                      authors=json.dumps(["x"]), n_match=R, n_hal=0, n_unretr=0,
                      T_fc=1 / (1 + np.exp(-(1.5 * pop + rng.standard_normal(n)))), T_fc_swapped=0.5))
d.to_csv(os.path.join(C, "merged.csv"), index=False)
H = rng.standard_normal((n, nl, D)).astype(np.float32)
H[:, GOOD, 0] += 2 * k
H[:, :, 1] += pop[:, None]
with h5py.File(os.path.join(C, "hidden.h5"), "w") as h5:
    h5["H_last_query"] = H.astype(np.float16)
    h5["paper_id"] = np.array(d.paper_id.values, dtype="S40")
a = types.SimpleNamespace(run_dir=C, model="mistral", folds="subject", layers="", probe_dir="probe")
PF.N_BOOT = 200
PF.fit(a)
z = np.load(os.path.join(C, "probe", "scores.npz"))
best = pd.read_csv(os.path.join(C, "probe_nopca", "best_layers.csv")).set_index("target").layer_chosen_on_A
assert int(best["R_any"]) == GOOD and int(z["main"]) == GOOD, "the layer that carries the latent must be chosen"
assert (pd.Series(z["fold"]).groupby(d.title).nunique() == 1).all(), "folds by subject"
assert 0.45 < float(z["shuffled_auroc"]) < 0.55
s = z["oof_R"][GOOD]
assert auc(R, s) > auc(R, z["oof_R"][0]) + 0.1
# Hart: recognition follows the latent among the questions answered wrongly
os.makedirs(os.path.join(C, "rjr"))
wrong = np.flatnonzero(R == 0)
p_real = 1 / (1 + np.exp(-(0.8 * k[wrong] + rng.standard_normal(len(wrong)))))
pd.DataFrame(dict(paper_id=d.paper_id[wrong], p_real=p_real)).to_csv(os.path.join(C, "rjr", "results.csv"), index=False)
hart(a)
dd = PF.load_table(os.path.join(C, "merged.csv")).iloc[wrong].reset_index(drop=True)
dd["probe"], dd["y"] = s[wrong], p_real
M = np.column_stack([np.ones(len(dd)), pd.get_dummies(dd.citation_bin.astype(str) + "|" + dd.field, drop_first=True).to_numpy(float)])
res = lambda v: v - M @ np.linalg.lstsq(M, v, rcond=None)[0]
pc = {v: float(np.corrcoef(res(rankdata(dd[v])), res(rankdata(dd.y)))[0, 1]) for v in ("probe", "Tz")}
txt = open(os.path.join(C, "hart", "summary.txt")).read()
for v, lab in (("probe", "knowing signal (probe)"), ("Tz", "decision Tz")):
    shown = float(txt.split(lab)[1].split()[0])
    assert abs(shown - round(pc[v], 3)) < 1e-9, (v, shown, pc[v])
assert "popularity P " not in txt and "signal - Tz" not in txt
assert pc["probe"] > 0.15 and abs(pc["Tz"]) < 0.1, pc
print(f"\nprobe and Hart synthetic test passed (layer {GOOD} chosen; Hart: signal {pc['probe']:+.3f}, Tz {pc['Tz']:+.3f})")
