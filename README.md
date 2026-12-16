# Known but Unread: A Feeling-of-Knowing Signal in Language Models and Its Use for Retrieval

CS7980 Research Capstone, Northeastern University (Seattle).
Ziqun Liu, Xinyu Wu, Aditya Pandita. Advisor: Professor Yifan Hu.

**[Final report (PDF)](docs/Research_Capstone_Final_Report.pdf)** · **[Poster (PDF)](docs/poster.pdf)**

## Overview

Before a language model answers a factual question, does it know whether it knows the answer, and does it use that
knowledge? People do: in the *feeling of knowing*, a person who cannot recall an answer can still judge that they know
it, and the judgment predicts later recognition (Hart, 1965). We look for a comparable signal inside three open models
(Qwen3-32B, Llama-3.3-70B-Instruct, Mistral-Small-3.2-24B-Instruct) on two tasks, PopQA and academic authorship
("Who are the authors of the paper titled '…' published in …?"). The *knowledge signal* K is a linear readout of the
hidden state at the question's final token ('?'), before any answer is generated. We compare it with the model's own
decision to answer directly or to search, T_z (the logit of "answer directly" minus "search", averaged over both option
orders).

**Main findings**

- **The signal exists and is linear.** K predicts whether the unaided answer will be correct (AUROC 0.87–0.90 on
  PopQA, 0.80–0.82 on authorship), beyond the subject's popularity, and better than the model's own decision. A
  nonlinear probe reads no more.
- **It behaves like a feeling of knowing.** Among questions the model answered wrongly, K predicts recognizing the
  right answer among four options (rank partial correlation 0.14–0.27); the model's decision does not (−0.17 to +0.02).
- **It tracks subject-level stored knowledge.** Teaching one fact about a subject with LoRA raises K as much for an
  untaught fact about the same subject, whose answer does not become more accessible; exposure to the subject alone
  does not raise it.
- **The decision under-uses it.** Interchange interventions show that the decision reads '?' in layers where the signal
  has largely formed, yet (on PopQA) weights the popularity reading beyond its validity. Retraining only how later
  tokens read '?', with its state unchanged, closes 78–92% of the gap between the decision and the signal.
- **Retrieval.** Pre-answer probe gates select questions for retrieval better than random and within about 2 points of
  the model's own preference; predicting a wrong answer is not predicting that retrieval will fix it (see the report,
  Section 8).

## Results

Main numbers (Llama-3.3-70B / Mistral-Small-3.2-24B / Qwen3-32B); full tables in
[`results/data`](results/data) and in the report.

| | PopQA | Authorship |
|---|---|---|
| AUROC of K for a correct answer | 0.870 / 0.883 / 0.900 | 0.820 / 0.802 / 0.821 |
| K beyond popularity (partial correlation) | 0.49 / 0.39 / 0.30 | 0.23 / 0.17 / 0.16 |
| AUROC of the model's decision T_z | 0.62 / 0.70 / 0.67 | 0.62 / 0.57 / 0.74 |
| MLP − linear probe (AUROC) | −0.009 / −0.005 / −0.005 | −0.021 / −0.024 / −0.024 |
| Hart test: K and recognition | +0.27 / +0.26 / +0.24 | +0.20 / +0.14 / +0.21 |
| Hart test: T_z and recognition | −0.17 / −0.09 / +0.01 | −0.07 / +0.02 / +0.02 |
| Layers where '?' is read | 17–30 / 11–19 / 24–46 | 13–72 / 6–32 / 11–48 |
| Signal formed where '?' is read (F) | 0.78 / 0.90 / 0.84 | 0.76 / 0.64 / 0.74 |
| Decision AUROC: unchanged → repaired (vq) | 0.663→0.862 / 0.750→0.885 / 0.887→0.928 | 0.596→0.789 / 0.590→0.774 / 0.816→0.844 |
| AUROC of K on the same questions | 0.884 / 0.897 / 0.936 | 0.821 / 0.798 / 0.852 |

Readout-repair and read-layers rows use a held-out random sample (PopQA 1,655 questions, authorship 1,977).

**The knowledge signal by layer (authorship).** Dots mark the main probe layer.

![Probe by layer](results/figures/probe_layers.png)

**Hart test.** Among wrongly answered questions, the knowledge signal predicts recognition; the model's decision does
not.

![Hart test](results/figures/hart_test.png)

**LoRA teaching in rotation (PopQA).** Learning raises K equally on the taught question A and the untaught question B
about the same subject; exposure alone does not.

![Teaching](results/figures/teaching.png)

**Read layers (authorship).** One-layer swaps of the popularity reading (bars) and the knowledge reading (dots) at '?',
restored in the layer above; the shaded window is where the decision reads '?'; the orange line is how often the right
question of a matched pair has the higher K reading.

![Read layers](results/figures/read_layers.png)

**LoRA readout repair.** Changing only how later tokens read '?' brings the decision close to the knowledge signal.

![Readout repair](results/figures/readout_repair.png)

Redraw all figures from the tables with `python results/make_figures.py`.

## Repository

```
docs/                     final report and poster
knowing-signal/           code for the knowledge-signal experiments (authorship dataset; three models)
  common/                 models, prompts, prompt builder, scoring, ridge probes
  base_run/               answers, decisions, tool prompts and '?' states for every question (+ data)
  probe/                  knowledge signal at '?' (ridge, cross-fitted by subject) and the MLP check
  hart_test/              recognition after failed recall
  read_layers/            use against validity, one-layer swaps, signal formation
  readout_repair/         LoRA readout repair and the all-layer swap
  tests/                  CPU tests on synthetic data
  tools/                  Mistral tokenizer conversion helper
results/
  data/                   result tables (CSV)
  figures/                figures (PNG and PDF)
  make_figures.py
```

Each experiment is a package with its own README, a command line
(`python -m <package> <step> --model {qwen,llama,mistral} --run_dir <folder>`) and a `run.sh`.

## Running the code

```bash
cd knowing-signal
pip install -r requirements.txt
python tests/test_read_layers_synthetic.py      # CPU, seconds
python tests/test_probe_hart_synthetic.py

RUN=/path/to/qwen
bash base_run/run.sh       qwen $RUN    # GPU: answers, decisions, '?' states
bash probe/run.sh          qwen $RUN    # knowledge signal (+ MLP check)
bash hart_test/run.sh      qwen $RUN    # Hart test
bash read_layers/run.sh    qwen $RUN    # writes locate/window.json
bash readout_repair/run.sh qwen $RUN    # uses the window from read_layers
```

Order: `base_run` first; `probe` before `hart_test`; `read_layers` before `readout_repair`. GPU steps load the model in
bfloat16 on one device (weights from the Hugging Face hub or `KS_MODEL_PATH`). See `knowing-signal/README.md` and each
module's README for details and the checks that were run.

The retrieval-gate evaluation (report Section 8) and the PopQA runs are described in the report.

## Citation

```
Ziqun Liu, Xinyu Wu, and Aditya Pandita. Known but Unread: A Feeling-of-Knowing Signal in Language Models and Its
Use for Retrieval. CS7980 Research Capstone report, Northeastern University, 2026.
```
