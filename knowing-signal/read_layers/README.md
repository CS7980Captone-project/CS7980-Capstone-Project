# Read layers

**Question.** A linear probe at the last token of the question ('?') tells whether the model will answer right. Does
the model's decision to answer directly or to search use that signal? If not: is the decision reading '?' in layers
where the signal has not formed yet?

**Three measurements**, all on the decision prompt (the paper question + "(A) answer directly / (B) search"):

1. *Use against validity* (regression, a random sample of questions). Two readings of the '?' state at the main probe
   layer: K (probe for "answered right") and P (probe for log(1 + citations)). Within field,
   `answered right ~ K + P` says what each reading is worth, `Tz ~ K + P` says how the decision goes with each.
2. *Where '?' is read* (one-layer swaps). In one layer the P reading of '?' is set to the value of a partner question
   and the K reading is held (and the reverse on other pairs); in the next layer the '?' state is set back to the
   clean one. Tz can then change only through what later tokens read from '?' in that layer. The share of the P
   swaps' effect per layer says where the decision reads '?'; the middle 80% is the *window*.
3. *Signal formation*. In the pairs matched on field and popularity (one answered right, one wrong): the share of
   pairs in which the question answered right has the higher K reading at a layer, A(l), rescaled to 0..1 over the
   layers (`formed`). F = the share-weighted mean of `formed` over the layers where '?' is read.

Tz = logit("answer directly") − logit("search"), mean of the two option orders.

How strongly the decision *depends* on a reading (not only goes with it) is measured by swapping the reading in every
layer at once. That measurement is part of LoRA readout repair's evaluation, for the unchanged model and for the
repaired one; its method is described in `readout_repair/README.md`.

## Design

| | |
|---|---|
| K pairs | same field, popularity within 0.10 sd, one answered right ("hi") and one wrong ("lo"); up to 300 |
| P pairs | same field, same correctness, popularity at least 1.0 sd apart; up to 300 |
| random sample | 2000 papers, one per title, outside the pairs (at most a quarter of the papers outside the pairs) |
| readings | ridge probes on the '?' state of the decision prompt, every layer from the first probed one; in sd of their fitted values; fitted without the papers they are used on |
| a swap | the state is moved along the "patterns" of the two readings so that one reading takes its target and the other keeps its value exactly (`prepare.py`) |

The swap step starts with a self-test, or it stops: a clean pass repeats; a restored swap to the question's own
readings changes nothing; after a swap the P reading is the partner's and the K reading unchanged; the state below is
untouched and the state above equals the clean one.

The main probe layer is read from the run folder (`probe_nopca/best_layers.csv`). The window is not fixed in advance:
it is measured on this dataset by `analyze` (the middle 80% of the P swaps' effect) and written to
`locate/window.json`, from where LoRA readout repair reads it. (`base.py` keeps per model only the first probed layer:
`llama` 5, `mistral` 2, `qwen` 4.)

## Run

From the repository root:

```
bash read_layers/run.sh mistral /path/to/mistral
```

or step by step:

```
python -m read_layers pairs   --model mistral --run_dir $RUN     # CPU, seconds
python -m read_layers states  --model mistral --run_dir $RUN     # GPU: '?' states of the decision prompt, every question
python -m read_layers fit     --model mistral --run_dir $RUN     # CPU: the readings
python -m read_layers swap    --model mistral --run_dir $RUN     # GPU: one-layer swaps (continues where it stopped)
python -m read_layers analyze --model mistral --run_dir $RUN     # CPU: $RUN/locate/summary.txt
```

Needs in `$RUN`: `merged.csv`, `probe_nopca/best_layers.csv`.

Outputs, in three folders of `$RUN` whose names are kept from the scripts the reported results were produced with:

| folder | files |
|---|---|
| `interchange/` | `pairs.csv`, `items.csv`, `design.json`; `fc_states.npy` (large), `fc_states_ids.csv`; `probes_fc.npz`, `fit.csv` |
| `rewire/` | the random sample: `items.csv`, `probes.npz`, `readings.npz`, `design.json`, `fit.csv`; `clean.npz` (the decision of the unchanged model) |
| `locate/` | `clean.npz`, `results.csv`; `layers.csv`, `layers_numbers.csv`, `use.csv`, `window.json`, `summary.txt` |

`summary.txt`: (1) the two regression rows; (2, 3) per layer the effect of the P swap with its share, the effect of
the K swap, A and `formed`; the window; F.

## Results

Authorship data (random sample of 1,977 papers; 300 K pairs, 300 P pairs):

| | Llama-3.3-70B | Mistral-Small-3.2-24B | Qwen3-32B |
|---|---|---|---|
| main probe layer | 78 | 36 | 50 |
| validity within field: K / P reading | +0.36 / +0.05 | +0.27 / +0.02 | +0.39 / −0.03 |
| use by Tz within field: K / P reading | +0.45 / −0.07 | +0.17 / +0.14 | +0.32 / +0.42 |
| layers where '?' is read (middle 80%, `locate/window.json`) | 13–72 | 6–32 | 11–48 |
| centre of the reading | 37.9 | 15.9 | 32.6 |
| A largest at layer (value); 90% formed at layer | 56 (0.727); 41 | 33 (0.660); 19 | 52 (0.690); 28 |
| F (signal formed where '?' is read) | +0.76 [+0.57, +0.83] | +0.64 [+0.40, +0.74] | +0.74 [+0.55, +0.80] |

Per-layer swaps: `../results/figures/read_layers.png`, data `../results/data/read_layers_authorship.csv`.

## What has run, and what was checked

The code shares its core with the PopQA runs, with the authorship prompts (`common/builder.py`: the decision prompt
as each model's base run built it, so the '?' states are those of the reported runs) and field in place of relation.
The PopQA checks against the earlier scripts (`interchange.py`, `locate.py`, `rewire.py`) carry over to the code
that is shared.

Checked here: the five steps run end to end on a 360-paper run folder of a tiny model with the Llama architecture
(random weights, Mistral's Tekken prompts, CPU): the self-test of the swap step passes, the window is written and read
back by LoRA readout repair. `tests/test_read_layers_synthetic.py`: on made-up files with a known truth, `analyze`
finds the window, the shares, A, F and the regression (against an independent computation), and writes
`window.json`. All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.

If the run folder holds `metamemory/items_impossible.csv` of the reported runs, `pairs` sets its questions aside as
those runs did (no step uses them).
