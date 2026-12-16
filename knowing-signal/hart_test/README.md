# Hart test

**Question.** Hart (1965): when people cannot recall an answer, their feeling of knowing predicts whether they will
recognize it among options. On the papers whose authors the model could not name, does the knowing signal predict that
it recognizes the right author list among options, and does the model's own decision?

## Design

| | |
|---|---|
| papers | those the model answered wrongly (no real author named), with 1 to 6 authors |
| options | the paper's author list ("A, B, C") and the author lists of three other papers of the same field with the same number of authors, from the same citation bin first (else any bin), no author shared with this paper or another option |
| recognition | P(right option) among the four letters, after "Answer with A, B, C or D only.", averaged over the four cyclic orders of the options (the right one once in each place) |
| judgments | the knowing signal (the probe's out-of-fold score at the main probe layer, `probe/scores.npz`); the decision Tz |
| statistic | rank partial correlation of each judgment with recognition, given citation bin × field; 95% CI by bootstrap over papers |

Where the run folder has the reported runs' items (`rjr/items.csv`), their options are used, so those runs are
reproduced; otherwise options are drawn (seed 3).

## Run

After `probe` (the analysis needs `$RUN/probe/scores.npz`):

```
bash hart_test/run.sh mistral /path/to/mistral
```

or `python -m hart_test items | run | analyze --model mistral --run_dir $RUN`. `run` is a GPU step (four prompts per
paper) and continues where it stopped. `analyze` reads `$RUN/hart/results.csv`, or the reported runs'
`$RUN/rjr/results.csv` where the first is missing. Outputs in `$RUN/hart/`: `items.csv`, `results.csv`, `summary.txt`.

## Results

Authorship data, papers answered wrongly; rank partial correlation with recognition given citation bin × field
(95% intervals by bootstrap over papers):

| | Llama-3.3-70B | Mistral-Small-3.2-24B | Qwen3-32B |
|---|---|---|---|
| papers | 6,936 | 7,270 | 7,323 |
| knowledge signal (probe) | +0.198 [+0.173, +0.221] | +0.136 [+0.111, +0.157] | +0.208 [+0.187, +0.229] |
| decision Tz | −0.068 [−0.092, −0.045] | +0.016 [−0.006, +0.039] | +0.017 [−0.007, +0.041] |

Figure: `../results/figures/hart_test.png`.

## What has run, and what was checked

The reported recognition probabilities come from `rjr.py --task paper` (with a control: each question also asked
with the title of another paper; left out here, as on PopQA). The items are drawn as there: on Qwen's `merged.csv`,
`items` gives the reported runs' options for every one of the 7 323 papers answered wrongly (the control's random draw
is kept so that the options match).

The prompt is built with `common/builder.py`, as the base run built its prompts. For Qwen and Llama that is the chat
template of `rjr.py`; for Mistral the reported Hart run used the converted tokenizer's chat template, the package writes
V7-Tekken ids as Mistral's base run did (the same text if the converted template follows the V7-Tekken format; not
checked on the real tokenizer). Prompts are left-padded in batches with position ids that skip the padding; the
reported runs passed no position ids, so their probabilities moved slightly with the batch.

Checked on a tiny model with the Llama architecture (random weights, CPU, bfloat16): with the same items and one prompt
per forward pass, `run` gives `rjr.py`'s P(right option), hits and letter mass for every paper, identical, for Qwen
and Llama, and the same prompt ids; at batch 12 against batch 1 P(right option) differs by up to 1.4e-3 in bfloat16
(5e-7 in float32). `analyze` equals an independent computation on synthetic data
(`tests/test_probe_hart_synthetic.py`). All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.
