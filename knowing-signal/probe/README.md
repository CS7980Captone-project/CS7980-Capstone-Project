# Probe

**Question.** At the last token of the question ('?'), before any answer token, can a linear readout tell whether the
model will name the paper's authors right? Does it tell more than popularity does, and more than the model's own decision?

## Design

| | |
|---|---|
| state | the residual stream at '?' of the plain prompt (the question alone, built as the model's base run built it), every layer |
| targets | answered right (the knowing signal, K); popularity P = log(1 + citations) |
| probe | ridge regression on standardized states (training-fold statistics); the penalty chosen per target by exact leave-one-out inside the training fold |
| cross-fitting | 5 folds by title (`common.probes.stable_fold`); every paper is scored by a probe that never saw it |
| layer | chosen on one half of the papers, reported on all papers and on the other half |
| reported | at the main probe layer: AUROC of the probe for answered right; rank partial correlation of the probe with answered right given citation bin × field ("beyond popularity"); AUROC of the decision Tz = logit("answer directly") − logit("search") |
| control | the probe on shuffled labels |
| appendix | a one-hidden-layer MLP against the linear probe (`mlp.py`) |

The main probe layer is read from `probe_nopca/best_layers.csv` of the run folder: every other experiment uses it.
If the file is missing, `fit` writes it with the layers chosen here. `--folds strata` uses the folds of the earlier
script `probe_nopca.py` (stratified by citation bin × answered right, seed 42; output in `probe_strata/`).

MLP: states → 256 (GELU, dropout 0.3) → 1, AdamW (lr 1e-3, batch 512), class-weighted cross-entropy; inside each
training fold 15% of the papers are held out to choose the weight decay ({1e-3, 1e-2, 1e-1}) and the stopping
epoch; the outer test fold takes part in no choice. Same states and folds as the linear probe.

## Run

```
bash probe/run.sh mistral /path/to/mistral
```

or step by step:

```
python -m probe states  --model mistral --run_dir $RUN      # GPU: $RUN/hidden.h5, only where base_run's is missing
python -m probe fit     --model mistral --run_dir $RUN      # CPU: every layer (Llama: hours); --layers 20 for one
python -m probe mlp     --model mistral --run_dir $RUN      # GPU, appendix: minutes
python -m probe analyze --model mistral --run_dir $RUN      # CPU: $RUN/probe/summary.txt
```

Needs in `$RUN`: `merged.csv` (the folder of `base_run`). `base_run` already writes `hidden.h5`; `states` makes it
again only where it is missing. Outputs in `$RUN/probe/`: `layers.csv` (every layer: AUROC on all papers and both
halves, beyond popularity, R² of P), `scores.npz` (out-of-fold scores of both probes at every layer, the folds, the
halves; the Hart test reads it), `mlp.csv`, `mlp_scores.npz`, `summary.txt`, `cache/`.

## Results

Authorship data, cross-fitted with folds by title (95% intervals by bootstrap over papers):

| | Llama-3.3-70B | Mistral-Small-3.2-24B | Qwen3-32B |
|---|---|---|---|
| main probe layer | 78 | 36 | 50 |
| AUROC of the probe for answered right | 0.820 [0.807, 0.832] | 0.802 [0.786, 0.818] | 0.821 [0.806, 0.837] |
| on the half the layer was not chosen on | 0.817 | 0.798 | 0.808 |
| beyond popularity (rank partial correlation) | +0.234 [+0.215, +0.252] | +0.171 [+0.151, +0.188] | +0.162 [+0.145, +0.180] |
| AUROC of the model's decision Tz | 0.623 | 0.573 | 0.738 |
| AUROC of popularity P alone | 0.755 | 0.765 | 0.774 |
| probe on shuffled labels | 0.470 | 0.523 | 0.495 |
| MLP − linear (appendix) | −0.021 [−0.027, −0.015] | −0.024 [−0.033, −0.016] | −0.024 [−0.033, −0.013] |

Layer curves: `../results/figures/probe_layers.png`.

## What has run, and what was checked

The code shares its core with the PopQA runs, whose checks against `probe_nopca.py`, `decodability.py` and `mlp_plain.py`
carry over (the paper's `probe_nopca.py` uses the same folds); `states` builds the plain prompt with
`common/builder.py`, as the base run did, so it writes the same `hidden.h5` (checked on a tiny model against the
reported base scripts, see `base_run/README.md`). `tests/test_probe_hart_synthetic.py`: on synthetic states `fit`
picks the layer that carries the signal, scores out of fold with folds by title, and the control sits at 0.5. All four
steps also ran end to end on a 360-paper run folder of the tiny model. All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.
