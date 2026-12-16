"""Draw the result figures in results/figures from the tables in results/data.

    python results/make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, FIG = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
MODELS = ["Llama-3.3-70B", "Mistral-Small-3.2-24B", "Qwen3-32B"]
SHORT = {"Llama-3.3-70B": "Llama", "Mistral-Small-3.2-24B": "Mistral", "Qwen3-32B": "Qwen"}
COL = {"Llama-3.3-70B": "#2f6fa8", "Mistral-Small-3.2-24B": "#e08b2c", "Qwen3-32B": "#3a9a5b"}
GREY, BLUE, ORANGE = "#b9b9b9", "#2f6fa8", "#e08b2c"
plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})


def save(fig, name):
    fig.savefig(os.path.join(FIG, name + ".png"), dpi=200, bbox_inches="tight")
    fig.savefig(os.path.join(FIG, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def probe_layers():
    d = pd.read_csv(os.path.join(DATA, "probe_layers_authorship.csv"))
    main = {"Llama-3.3-70B": 78, "Mistral-Small-3.2-24B": 36, "Qwen3-32B": 50}
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6))
    for m in MODELS:
        x = d[d.model == m]
        depth = x.layer / x.n_layers
        axes[0].plot(depth, x.auroc_all, color=COL[m], label=SHORT[m], lw=1.4)
        axes[1].plot(depth, x.beyond_popularity, color=COL[m], lw=1.4)
        r = x[x.layer == main[m]].iloc[0]
        axes[0].plot(r.layer / r.n_layers, r.auroc_all, "o", color=COL[m], ms=4)
        axes[1].plot(r.layer / r.n_layers, r.beyond_popularity, "o", color=COL[m], ms=4)
    axes[0].set(xlabel="relative depth (layer / number of layers)", ylabel="AUROC for a correct answer", ylim=(0.5, 0.85))
    axes[1].set(xlabel="relative depth (layer / number of layers)", ylabel="partial correlation beyond popularity")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].set_title("Knowledge signal by layer (authorship)", fontsize=9)
    axes[1].set_title("Beyond popularity (citation bin x field)", fontsize=9)
    fig.tight_layout()
    save(fig, "probe_layers")


def hart():
    d = pd.read_csv(os.path.join(DATA, "hart.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), sharey=True)
    x = np.arange(3); w = 0.36
    for ax, ds, title in zip(axes, ["PopQA", "authorship"], ["PopQA", "Authorship"]):
        for k, (score, col, lab) in enumerate([("K", BLUE, "knowledge signal K"), ("Tz", GREY, "model's decision Tz")]):
            s = d[(d.dataset == ds) & (d.score == score)].set_index("model").loc[MODELS]
            err = np.vstack([s.partial_r - s.ci_lo, s.ci_hi - s.partial_r])
            ax.bar(x + (k - 0.5) * w, s.partial_r, w, yerr=err, color=col, label=lab, capsize=2, ecolor="#444", error_kw={"lw": 0.8})
        ax.axhline(0, color="black", lw=0.6)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MODELS]); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("rank partial correlation\nwith recognition")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("Hart test: among wrongly answered questions, which score predicts recognizing the answer?", fontsize=9, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "hart_test")


def teaching():
    d = pd.read_csv(os.path.join(DATA, "teaching_popqa.csv"))
    order = [("exposure B (subject only)", GREY, "exposure (subject only)"),
             ("knowledge A (taught)", BLUE, "knowledge, taught question A"),
             ("knowledge B (untaught)", ORANGE, "knowledge, untaught question B")]
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    x = np.arange(3); w = 0.26
    for k, (c, col, lab) in enumerate(order):
        s = d[d.contrast == c].set_index("model").loc[MODELS]
        err = np.vstack([s.estimate - s.ci_lo, s.ci_hi - s.estimate])
        ax.bar(x + (k - 1) * w, s.estimate, w, yerr=err, color=col, label=lab, capsize=2, ecolor="#444", error_kw={"lw": 0.8})
    ax.axhline(0, color="black", lw=0.6)
    ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MODELS])
    ax.set_ylabel("change in K (sd)")
    ax.set_title("LoRA teaching in rotation (PopQA)", fontsize=9)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    save(fig, "teaching")


def read_layers():
    d = pd.read_csv(os.path.join(DATA, "read_layers_authorship.csv"))
    fig, axes = plt.subplots(3, 1, figsize=(7.2, 6.4))
    for ax, m in zip(axes, MODELS):
        x = d[d.model == m]
        lo, hi = x.window_lo.iloc[0], x.window_hi.iloc[0]
        ax.axvspan(lo - 0.5, hi + 0.5, color="#eeeeee", zorder=0)
        ax.bar(x.layer, x.bP, color=GREY, label="P swap: change of Tz per sd", width=0.8)
        ax.errorbar(x.layer, x.bK, yerr=[x.bK - x.bK_lo, x.bK_hi - x.bK], fmt="o", ms=2.5, color=BLUE, lw=0.6,
                    label="K swap: change of Tz per sd")
        ax.axhline(0, color="black", lw=0.5)
        ax.set_ylabel("Tz per sd")
        ax2 = ax.twinx()
        ax2.plot(x.layer, x.A_right_higher, color=ORANGE, lw=1.2, label="K pairs: right one higher (A)")
        ax2.set_ylim(0.45, 0.8); ax2.set_ylabel("A", color=ORANGE); ax2.spines["right"].set_visible(True)
        ax.set_title(f"{m}: '?' is read in layers {lo}-{hi} (shaded); main probe layer {x.main_probe_layer.iloc[0]}",
                     fontsize=8.5)
        if m == MODELS[0]:
            h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, frameon=False, fontsize=7, loc="upper left", ncol=3)
    axes[-1].set_xlabel("layer of the one-layer swap (restored in the layer above)")
    fig.tight_layout()
    save(fig, "read_layers")


def readout_repair():
    d = pd.read_csv(os.path.join(DATA, "readout_repair.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    x = np.arange(3); w = 0.26
    for ax, ds, title in zip(axes, ["PopQA", "authorship"], ["PopQA", "Authorship"]):
        s = d[d.dataset == ds].set_index("model").loc[MODELS]
        for k, (col_name, col, lab) in enumerate([("auroc_unchanged", GREY, "decision, unchanged"),
                                                  ("auroc_vq", BLUE, "decision, repaired (vq)"),
                                                  ("auroc_K", ORANGE, "knowledge signal K")]):
            ax.bar(x + (k - 1) * w, s[col_name], w, color=col, label=lab)
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in MODELS]); ax.set_ylim(0.5, 0.95); ax.set_title(title, fontsize=9)
    axes[0].set_ylabel("AUROC for a correct answer")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.97))
    fig.suptitle("LoRA readout repair: changing only how later tokens read '?'", fontsize=9, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, "readout_repair")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    probe_layers(); hart(); teaching(); read_layers(); readout_repair()
    print("figures written to", FIG)
