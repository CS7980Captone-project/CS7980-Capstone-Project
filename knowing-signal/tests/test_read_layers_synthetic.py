"""CPU test of the Read-layers analysis on made-up files (no model, no data): a run folder is written in which the
truth is known, and `analyze` must find it.
    the decision reads '?' in layers 11..19, equally in each          -> shares of 1/9 there, the window 11..19
    the K reading separates right from wrong more with every layer up to 20 -> A(l), formed(l), F
    answered right = 0.6 K reading + noise; Tz = 0.1 K + 0.5 P + a field effect + noise  -> the two regression rows
    python tests/test_read_layers_synthetic.py"""
import json
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from read_layers import analyze as AN, base as B          # noqa: E402

rng = np.random.default_rng(0)
C = tempfile.mkdtemp()
a = types.SimpleNamespace(run_dir=C, model="mistral")
MAIN, WIN = 20, (11, 19)
for d in ("interchange", "locate", "rewire", "probe_nopca"):
    os.makedirs(os.path.join(C, d))
pd.DataFrame(dict(target=["R_any"], layer_chosen_on_A=[MAIN])).to_csv(os.path.join(C, "probe_nopca", "best_layers.csv"), index=False)
B.setup("mistral", C)
L = B.L
assert B.MAIN == MAIN and B.WINDOW is None
json.dump(dict(model=B.MODEL, n_layers=L, main_layer=MAIN), open(B.xdir(a, "design.json"), "w"))

# ---- pairs, their clean readings and the one-layer swaps
N = 60
layers = list(range(B.STRIDE, L - 1))
pr = pd.DataFrame(dict(pair=[f"K{i:04d}" for i in range(N)] + [f"P{i:04d}" for i in range(N, 2 * N)], type=["K"] * N + ["P"] * N,
                       hi=[f"h{i}" for i in range(2 * N)], lo=[f"l{i}" for i in range(2 * N)]))
pr.to_csv(B.xdir(a, "pairs.csv"), index=False)
items = list(pr.hi) + list(pr.lo)
read = np.zeros((len(items), L + 1, 2))
n_right = lambda l: N // 2 + round(N // 2 * min(1.0, l / 20))          # K pairs in which the right one reads higher at layer l
for i in range(N):                                                    # K pairs: the K reading of hi against lo
    for l in range(L + 1):
        read[i, l, 0] = 1.0 if i < n_right(l) else -1.0
for i in range(N, 2 * N):                                             # P pairs: the popular one always reads higher
    read[i, :, 1] = 1.0 + rng.random()
Tz0 = rng.standard_normal(len(items))
np.savez(B.ldir(a, "clean.npz"), item=np.array(items), Tz=Tz0, read=read)
D = {"K": read[:N, MAIN, 0] - read[2 * N:3 * N, MAIN, 0], "P": read[N:2 * N, MAIN, 1] - read[3 * N:, MAIN, 1]}
wP = {l: 1.0 if WIN[0] <= l <= WIN[1] else 0.0 for l in layers}       # Tz per sd of the P reading, by layer
wK = {l: 0.2 if WIN[0] <= l <= WIN[1] else 0.0 for l in layers}
rows = []
for j, p in enumerate(pr.itertuples()):
    w, dgap = (wK, D["K"][j]) if p.type == "K" else (wP, D["P"][j - N])
    for l in layers:
        for role, rec, sgn in (("up", p.lo, 1), ("down", p.hi, -1)):
            rows.append(dict(pair=p.pair, type=p.type, role=role, rec=rec, l=l, Tz=Tz0[items.index(rec)] + sgn * w[l] * dgap, err=0.0, rst=0.0))
pd.DataFrame(rows).to_csv(B.ldir(a, "results.csv"), index=False)

# ---- the random sample
n = 800
g = rng.integers(0, 4, n)
K = rng.standard_normal(n) + 0.5 * g
P = 0.5 * K + rng.standard_normal(n) + 0.3 * g
R = (0.6 * K + rng.standard_normal(n) > 0.5 * g).astype(float)
Tz = 0.1 * K + 0.5 * P + 3.0 * g + 0.3 * rng.standard_normal(n)
it = pd.DataFrame(dict(item=[f"q{i}" for i in range(n)], set="nat", pair="", role="", title=[f"s{i}" for i in range(n)], year=g,
                       field=[f"rel{x}" for x in g], P=P, R_any=R))
it.to_csv(B.rdir(a, "items.csv"), index=False)
json.dump(dict(model=B.MODEL, main_layer=MAIN, window=None), open(B.rdir(a, "design.json"), "w"))
rd = np.zeros((n, L + 1, 2))
rd[:, MAIN, 0], rd[:, MAIN, 1] = K, P
np.savez(B.rdir(a, "probes.npz"), have=np.ones(L + 1, bool))
np.savez(B.rdir(a, "readings.npz"), item=it.item.to_numpy().astype(str), read=rd)
np.savez(B.rdir(a, "clean.npz"), item=it.item.to_numpy().astype(str), Tz=Tz, z=np.column_stack([Tz, Tz]), read=rd)

AN.analyze(a)

t = pd.read_csv(B.ldir(a, "layers_numbers.csv")).set_index("layer")
inside = [l for l in layers if WIN[0] <= l <= WIN[1]]
assert np.allclose(t.bP[inside], 1.0) and np.allclose(t.bP.drop(inside), 0.0), "bP"
assert np.allclose(t.bK[inside], 0.2) and np.allclose(t.share[inside], 1 / len(inside)), "bK, shares"
A = np.array([n_right(l) / N for l in layers])
assert np.allclose(t.A, A) and np.allclose(t.formed, (A - 0.5) / (A.max() - 0.5)), "formation"
F = float(np.mean([(n_right(l) / N - 0.5) / (A.max() - 0.5) for l in inside]))
txt = open(B.ldir(a, "summary.txt")).read()
assert f"lies in layers {WIN[0]}..{WIN[1]}" in txt and f"{F:+.2f} [" in txt.split("F = formation")[1], "window, F"
# the regression: against the closed form on the same within-relation variables, and against the truth
u = pd.read_csv(B.ldir(a, "use.csv"))
df = pd.DataFrame(dict(g=g, R=R, K=K, P=P, T=Tz))
for c in "RKPT":
    df[c] = (df[c] - df[c].mean()) / df[c].std(ddof=0)
dm = df[list("RKPT")] - df.groupby("g")[list("RKPT")].transform("mean")
X = dm[["K", "P"]].to_numpy()
for row, yv in ((0, "R"), (1, "T")):
    c = np.linalg.solve(X.T @ X, X.T @ dm[yv].to_numpy())
    assert abs(u.K[row] - c[0]) < 1e-9 and abs(u.P[row] - c[1]) < 1e-9, "regression"
assert u.K[0] > 0.3 and abs(u.P[0]) < 0.08, "validity: the K reading tells, the P reading does not"
assert u.P[1] > 3 * u.K[1] > 0, "use: the decision goes with the P reading"
assert u.K_lo[1] < u.K[1] < u.K_hi[1] and u.ratio_lo[1] < u.ratio[1] < u.ratio_hi[1], "intervals"
# the window measured here goes to locate/window.json, where LoRA readout repair reads it
assert json.load(open(B.ldir(a, "window.json")))["window"] == list(WIN), "window.json"
B.setup("mistral", C)
assert B.WINDOW == WIN and B.edit_layers("win") == list(range(WIN[0], WIN[1] + 1))
print("\nread_layers synthetic test passed")
