"""Constants, file locations and helpers shared by the Read-layers steps and by LoRA readout repair.

Files, all inside a model's run folder (the folder names are those of the scripts the reported results were produced
with, so that those results can be read as they are):
    interchange/   the pairs and the probes of the decision prompt
                   pairs.csv, items.csv, design.json, fc_states.npy, fc_states_ids.csv, probes_fc.npz, fit.csv
    locate/        the one-layer swaps: clean.npz, results.csv, layers.csv, layers_numbers.csv, summary.txt
    rewire/        the random sample: items.csv (sample + pairs), probes.npz (probes fitted without the sample's subjects),
                   readings.npz, design.json, fit.csv, clean.npz (the unchanged model's decision on these questions)
LoRA readout repair reads interchange/, rewire/ and locate/window.json.
Paper data: "relation" in PopQA's version is the research field here (the column `field`); popularity P is
log(1 + citations)."""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from common.models import MODELS
from common.probes import main_layer

# per model: the first layer with a probe (every layer from there up). The main probe layer is read from the run folder
# (probe_nopca/best_layers.csv); the window (the middle 80% of the decision's reading of '?') is measured on this dataset
# by the one-layer swaps: `analyze` writes it to locate/window.json, and LoRA readout repair reads it from there.
SETTINGS = {"llama": dict(stride=5), "mistral": dict(stride=2), "qwen": dict(stride=4)}
# ---- design, fixed before running
N_K, N_P, N_I = 300, 300, 200   # pairs of each type (fewer if the data give fewer)
P_TOL_SD = 0.10                 # K pairs: |popularity difference| <= this many sd of P
P_GAP_SD = 1.0                  # P pairs: popularity difference >= this many sd of P
SEED = 0                        # choice of one question per subject, and of the pairs
N_NAT = 2000                    # questions of the random sample (at most a quarter of the questions outside the pairs)
SEED_NAT = 7
N_BOOT = 2000
TOL_READING = 0.10              # a clamped reading must be within this many sd of its target (bf16 rounding)
TOL_FIT = 0.30                  # the clean readings of a run must agree with the fit step's within this many sd
MODEL = N_LAYERS = L = STRIDE = MAIN = WINDOW = KEY = None        # set by setup()


def setup(key, run_dir):
    """The constants of model `key` (qwen, llama, mistral) and of its run folder."""
    global MODEL, N_LAYERS, L, STRIDE, MAIN, WINDOW, KEY
    KEY = key
    MODEL, N_LAYERS, STRIDE = MODELS[key]["hf"], MODELS[key]["layers"], SETTINGS[key]["stride"]
    L = N_LAYERS
    MAIN = main_layer(run_dir)
    p = os.path.join(run_dir, "locate", "window.json")
    WINDOW = tuple(json.load(open(p))["window"]) if os.path.exists(p) else None


def ldir(a, *p):
    return os.path.join(a.run_dir, "locate", *p)


def xdir(a, *p):
    return os.path.join(a.run_dir, "interchange", *p)


def rdir(a, *p):
    return os.path.join(a.run_dir, "rewire", *p)


def edit_layers(where):
    """hidden_states indices in which the edit is applied (index l = the output of decoder block l - 1)."""
    if where == "win" and WINDOW is None:
        raise RuntimeError("no window yet: run  python -m read_layers analyze  first (it writes locate/window.json)")
    return list(range(WINDOW[0], WINDOW[1] + 1)) if where == "win" else list(range(STRIDE, L))


def check_design(a):
    """The folder, the pairs step and these constants must describe the same model and main probe layer."""
    with open(xdir(a, "design.json")) as f:
        des = json.load(f)
    m = main_layer(a.run_dir)
    if des["model"] != MODEL or des["n_layers"] != L:
        raise RuntimeError(f"model mismatch: --model is {MODEL} ({L} layers), interchange/design.json {des['model']} ({des['n_layers']})")
    if des["main_layer"] != m:
        raise RuntimeError(f"main probe layer: run folder {m}, interchange/design.json {des['main_layer']}")
    if not STRIDE <= MAIN <= L - 1 or (WINDOW is not None and not STRIDE <= WINDOW[0] <= WINDOW[1] <= L - 1):
        raise RuntimeError(f"window {WINDOW} or main layer {MAIN} outside the probed layers {STRIDE}..{L - 1}")


def load_fit(a):
    with open(rdir(a, "design.json")) as f:
        des = json.load(f)
    if des["model"] != MODEL or des["main_layer"] != MAIN:
        raise RuntimeError("rewire/design.json was written for another model or main layer")
    it = pd.read_csv(rdir(a, "items.csv")).set_index("item")
    it[["pair", "role"]] = it[["pair", "role"]].fillna("")
    z = np.load(rdir(a, "probes.npz"))
    rd = np.load(rdir(a, "readings.npz"))
    if list(rd["item"]) != [str(i) for i in it.index]:
        raise RuntimeError("readings.npz and items.csv do not list the same questions")
    need = set(edit_layers("all")) | {MAIN}
    if not all(z["have"][l] for l in need):
        raise RuntimeError("probes.npz has no probe at a layer this experiment needs")
    return it, z, rd["read"]


_BUILDERS = {}


def builder(tok):
    """The prompt builder of this model (common.builder): the prompts as its base run built them."""
    from common.builder import Builder
    if id(tok) not in _BUILDERS:
        _BUILDERS[id(tok)] = Builder(tok, KEY)
    return _BUILDERS[id(tok)]


def fc_prefix(tok, title, year, swap=False):
    """Token ids of the forced-choice prompt and the index of the question's last token ('?')."""
    return builder(tok).forced_choice(title, year, swap)


def load_model(a):
    """Tokenizer and model in eval mode, without gradients by default (training switches them on where it needs them)."""
    import torch
    from common import models as M
    M.setup(a)
    tok = M.load_tokenizer(a)
    model = M.load_model(a).eval()
    model.requires_grad_(False)
    torch.set_grad_enabled(False)
    if model.config.num_hidden_layers != N_LAYERS:
        raise RuntimeError(f"the model has {model.config.num_hidden_layers} layers; --model {a.model} expects {N_LAYERS}")
    return tok, model


def pad_batch(torch, seqs, pad, dev, left=False):
    B, T = len(seqs), max(map(len, seqs))
    x = torch.full((B, T), pad, dtype=torch.long, device=dev)
    am = torch.zeros((B, T), dtype=torch.long, device=dev)
    for b, s in enumerate(seqs):
        sl = slice(T - len(s), T) if left else slice(0, len(s))
        x[b, sl] = torch.tensor(s, device=dev)
        am[b, sl] = 1
    return x, am


def q_states(torch, hidden_states, pos, dev):
    """'?' states of every layer, (B, N_LAYERS + 1, D) float32 on dev."""
    out = []
    for h in hidden_states:
        rows = torch.arange(h.shape[0], device=h.device)
        out.append(h[rows, torch.as_tensor(pos, device=h.device)].float().to(dev))
    return torch.stack(out, 1)


def use_table(R, K, P, rel, decisions, n_boot=N_BOOT):
    """Cue validity and cue use within field. R (answered right), the K and P readings and every decision (name -> Tz)
    are put in sd over the questions, then each question's field mean is subtracted. Rows:
        validity   R  ~ K reading + P reading      how much each reading tells about the answer being right
        use        Tz ~ K reading + P reading      how much the decision goes with each reading
    -> DataFrame(row, K, K_lo, K_hi, P, P_lo, P_hi, R2, ratio, ratio_lo, ratio_hi); ratio = K / P (use rows only);
    95% intervals by bootstrap over questions. Coefficients describe association, not what the decision reads."""
    g = np.asarray(rel).astype(str)
    z = lambda v: (v - v.mean()) / v.std()
    w = lambda v: v - pd.Series(v).groupby(g).transform("mean").to_numpy()
    K, P, R = (w(z(np.asarray(v, float))) for v in (K, P, R))
    J = np.random.default_rng(0).integers(0, len(R), (n_boot, len(R)))

    def coef(y, j=slice(None)):
        X = np.column_stack([np.ones(len(y[j])), K[j], P[j]])
        c = np.linalg.lstsq(X, y[j], rcond=None)[0]
        return c[1], c[2], 1 - ((y[j] - X @ c) ** 2).sum() / ((y[j] - y[j].mean()) ** 2).sum()
    rows = []
    for name, y, use in [("validity: answered right", R, False)] + [(k, w(z(np.asarray(v, float))), True) for k, v in decisions.items()]:
        c = coef(y)
        b = np.array([coef(y, j)[:2] for j in J])
        q = lambda v: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
        r = dict(row=name, K=c[0], K_lo=q(b[:, 0])[0], K_hi=q(b[:, 0])[1], P=c[1], P_lo=q(b[:, 1])[0], P_hi=q(b[:, 1])[1], R2=c[2])
        if use:
            r.update(ratio=c[0] / c[1], ratio_lo=q(b[:, 0] / b[:, 1])[0], ratio_hi=q(b[:, 0] / b[:, 1])[1])
        rows.append(r)
    return pd.DataFrame(rows), float(np.corrcoef(K, P)[0, 1])


def use_text(t):
    """The table of use_table as text."""
    ci = lambda r, k: f"{r[k]:+.2f} [{r[k + '_lo']:+.2f}, {r[k + '_hi']:+.2f}]"
    return pd.DataFrame([{"": r["row"], "K reading": ci(r, "K"), "P reading": ci(r, "P"), "R2": f"{r['R2']:.2f}",
                          "K / P": ci(r, "ratio") if np.isfinite(r.get("ratio", np.nan)) else ""} for r in t.to_dict("records")]
                        ).to_string(index=False)
