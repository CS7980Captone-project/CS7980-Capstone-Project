# LoRA readout repair

**Question.** The knowing signal sits at the last token of the question ('?'), and the model's decision to answer
directly or to search under-uses it. Is that a matter of how the later positions read '?', and nothing else?

**Test.** Freeze the model. Train only small low-rank additions (LoRA) to attention weights, in the blocks where the
decision reads '?'. Keep every state up to and including '?' exactly as the unchanged model has it. If the decision
then reaches the level of the probe at '?', the signal was usable all along and only its reading was at fault.

## Design

| condition | what is trained | where it acts | role |
|---|---|---|---|
| `base` | nothing | | the model as it is |
| `vq` | the value weights | at '?' only | **main**: what the later positions carry over from '?', i.e. the direction in which '?' is read |
| `vo` | value + output weights | any position | appendix: the upper bound of a repair of the readout; it may also read the title's tokens, so it does not show that '?' is enough |
| `kq` | the key weights | at '?' only | appendix: how much '?' is looked at, with what is carried over unchanged |
| K probe | | | reference: the linear probe for "answered right" at '?' on the same questions |

How attention reads: the key of a position decides how much it is looked at, the value decides what is carried over
from it. An addition "at '?' only" is multiplied by a mask that is 1 at the position of '?' and 0 elsewhere.

*The states up to '?' never change.* Every pass with the additions follows a pass of the unchanged model on the same
batch; in the pass with the additions the output of every block at the positions up to and including '?' is set to
that pass's states. The additions therefore act only on what the positions after '?' compute. A self-test checks this
before training (random additions leave the states up to '?' as they were, at '?'-only additions applied at no
position change nothing, the gradient is finite and a step against it lowers the loss), and a check after each training
repeats it for the trained additions.

*Training.* 4000 of the probes' training questions (so never the random sample or the pairs), both option orders, one epoch, 16 sequences per step, AdamW 1e-4
with warm-up and linear decay, gradient clipped at 1, rank 16 (scale 32). Loss: cross-entropy of "the model answers
this question right" given the signed logit difference answer − search. The settings are fixed in `train.py`, the same
for the variants and the three models; nothing is tuned.

The blocks with additions are the window that `read_layers analyze` measured on this dataset (`locate/window.json`):
the middle 80% of the decision's reading of '?'. `run` stops if the file is missing.

*Measured* for `base` and every variant, on questions not trained on:

1. **How good the decision is.** The random sample of Read layers: AUROC of Tz (the logit difference answer − search,
   mean of the two option orders) for "answered right", over all questions and within field.
2. **What the decision depends on at '?'.** The K pairs and P pairs of Read layers: one reading (K or P) is swapped at
   '?' in every layer while the other is held. beta_K, beta_P = change of Tz per sd of the swapped reading, reported per
   sd of Tz. The method is in the appendix below.

## Run

From the repository root:

```
bash readout_repair/run.sh mistral /path/to/mistral
RR_ARGS="--variants vq,vo --seeds 1,2" bash readout_repair/run.sh mistral /path/to/mistral    # repetitions
```

or step by step:

```
python -m readout_repair run           --model mistral --run_dir $RUN     # GPU: self-test, training, evaluation
python -m readout_repair analyze       --model mistral --run_dir $RUN     # CPU: $RUN/readout/summary.txt
```

Needs in `$RUN`: `merged.csv`, `probe_nopca/best_layers.csv`, and the folders `interchange/`, `rewire/` and
`locate/window.json` that `read_layers` leaves there.
A trained and evaluated variant is kept; a variant whose training was cut off starts again. Options: `--variants vq`,
`--seeds 1,2`, `--bs 4` (sequences per backward pass; halved by itself when memory runs out).

Outputs in `$RUN/readout/`: `adapter_<variant>.pt`, `train_<variant>.json`, `eval_<variant>.csv` (with `_s<seed>` for
repetitions), `eval_base.csv`, `summary.txt`.

`summary.txt`: (1) per condition the AUROC with interval, its change against `base`, within field, mean and sd of
Tz, training loss; below it the K probe; (2) beta_P, beta_K, each also per sd of Tz, and rho_held; (3) repetitions with other
seeds: mean (smallest to largest).

## Results

Authorship data (random sample of 1,977 papers; one seed per variant):

| | Llama-3.3-70B | Mistral-Small-3.2-24B | Qwen3-32B |
|---|---|---|---|
| blocks with additions (the window) | 13–72 | 6–32 | 11–48 |
| AUROC of Tz, unchanged | 0.596 [0.551, 0.648] | 0.590 [0.517, 0.653] | 0.816 [0.752, 0.876] |
| AUROC of Tz, vq | 0.789 [0.755, 0.822] | 0.774 [0.714, 0.824] | 0.844 [0.782, 0.897] |
| AUROC of Tz, vo / kq (appendix) | 0.814 / 0.760 | 0.807 / 0.754 | 0.846 / 0.836 |
| AUROC of the K reading, same papers | 0.821 | 0.798 | 0.852 |
| dependence on K (β_K / sd of Tz): unchanged → vq | +0.11 → +0.20 | +0.04 → +0.12 | +0.06 → +0.06 |
| dependence on P (β_P / sd of Tz): unchanged → vq | +0.02 → −0.01 | −0.02 → +0.13 | +0.06 → +0.04 |

Figure (with the PopQA runs): `../results/figures/readout_repair.png`.

## Appendix

### How the dependence on a reading is measured (the swap in every layer)

*Pairs* (made by `read_layers`): K pairs have the same field and popularity (within 0.10 sd), one paper answered
right and one wrong; P pairs have the same field and correctness and popularities at least 1 sd apart. One question
per title; the probes are fitted without the papers of the pairs and of the random sample.

*The swap.* In a clean pass the K and P readings of every question's '?' state are taken at every probed layer. Then,
in a second pass, at '?' in every probed layer (Llama 5–79, Mistral 2–39, Qwen 4–63), the state is moved so that the
swapped reading has the value the partner question has at that layer, and the other reading keeps the question's own
clean value: `h' = h + [target − current readings] @ E`, with E built from the two readings' patterns
(`read_layers/prepare.py`), so both readings equal their targets exactly. Holding the reading in every layer means
the result does not depend on where the decision reads '?'. K pairs get the K swap, P pairs the P swap, each in both
directions (the question answered wrong receives the right one's value, and the reverse).

*The number.* E = half the difference of the two questions' changes of Tz, in the direction of the swap;
beta = sum of E over the pairs / sum of the pairs' reading differences at the main probe layer: Tz logits per sd of
the reading. Training changes the scale of Tz, so conditions are compared by beta / sd of Tz over the random sample.
rho_held = beta_K / beta_P. Intervals by bootstrap over pairs.

*Controls and checks.* The other reading is held, so a K swap does not carry popularity along. The P swap is the
positive control: on PopQA popularity moves this decision, and beta_P of `base` was above 0 in every model. Every
forward pass's readings are compared with their targets, and the evaluation stops when one misses by more than
0.3 sd. For the repaired model the states up to '?' are those of the unchanged model, so the readings, the targets and
the edit are the same in every condition; only what the later positions do with '?' differs. The first run of this
swap on the unchanged models (the script `interchange.py`, not in this package) also had an edit of the same size
along a random direction that changes neither reading, and a swap of the whole '?' state.

*Limits.* The swap changes the reading of a linear probe along one pattern direction; knowledge that reaches the
decision from the title's tokens, or through another direction of '?', is not measured.

### The other variants

`vo` (value + output, any position) and `kq` (key of '?' only) are in `summary.txt` beside `vq`, with the same
measurements.

## What has run, and what was checked

The code shares its core with the PopQA runs (whose checks against the earlier script carry over to the shared code), with
the paper prompts (`common/builder.py`; A/B label ids from the model's tokenizer), field in place of relation, and the
window read from `locate/window.json`.

Checked here: on a 360-paper run folder of a tiny model with the Llama architecture (random weights, Mistral's Tekken
prompts, CPU), `run` with the three variants passes its self-test and the checks after training (the states up to
'?' unchanged), and `analyze` writes the summary. All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.
