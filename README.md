# pre-answer-signal-probes

Linear and non-linear probes that read three signals from **Qwen3-32B's hidden states before it answers**:

| Signal | What the probe predicts | Papers task | PopQA task |
|---|---|---|---|
| **P** prevalence | how popular the subject is | log1p(citation count) | log1p(subject's Wikipedia page views) |
| **R** knowledge | whether the model's own answer will be correct | `R_any`: at least one generated author is a true author | `correct`: an answer alias appears in the reply |
| **T** self-assessment | the model's own "Do you know …?" answer | logit T of the Yes/No question | same, PopQA wording |

Each signal is probed on two tasks (9,108 papers, "Who are the authors of …?"; 14,267 PopQA questions) with four
estimators (Ridge or L2 logistic, OLS or unpenalized logistic, MLP, XGBoost), and every probe is evaluated across
domains in a 2×2 transfer matrix. All selections were frozen on validation before test was read once.

This repository holds the code, the frozen run records and probes, and a one-command check of every number.
Large files (full layer × candidate grids, hidden-state HDF5) are in the public Hugging Face dataset
[`Zzzqn/pre-answer-signal-probes`](https://huggingface.co/datasets/Zzzqn/pre-answer-signal-probes); `data/MANIFEST.tsv`
lists every file there with its size and sha256.

## Main results

Main linear probes, test split (full tables for all 24 probes and 12 transfer matrices: [docs/RESULTS.md](docs/RESULTS.md)):

| | Papers (test n = 1,367) | PopQA (test n = 2,140) |
|---|---|---|
| P, Ridge | layer 51: R² 0.621, ρ 0.780 | layer 47: R² 0.632, ρ 0.748 |
| R, L2 logistic | layer 62: AUROC 0.816 (citation-only baseline 0.743) | layer 51: AUROC 0.903 (page-view baseline 0.653) |
| T, Ridge | layer 49: R² 0.927, ρ 0.954 | layer 48: R² 0.914, ρ 0.957 |

Cross-domain transfer (compare within a column):

| Probe | papers→papers | PopQA→papers | PopQA→PopQA | papers→PopQA |
|---|---|---|---|---|
| R (AUROC) | 0.816 | 0.785 | 0.903 | 0.794 |
| P (Spearman with popularity) | 0.780 | 0.515 | 0.748 | 0.484 |
| T (Spearman with logit T) | 0.954 | 0.869 | 0.957 | 0.705 |

The knowledge signal carries over between domains; the prevalence direction mostly does not. MLP and XGBoost
never beat the linear probes in-domain, and no estimator beats them in both transfer directions.

Asked directly ("Do you know …? Answer Yes or No"), the model's own T ranks its correctness less well than the
R probe (AUROC 0.744 on papers, 0.773 on PopQA test) and is badly calibrated with the pre-registered wording
(it says Yes to over 99% of questions); two paraphrases rank similarly but calibrate very differently.
A shuffled-label null puts the paper R probe far above chance (null test AUROC 0.48 ± 0.06, p = 0.0099).

## Replication levels

| Level | Starts from | Reproduces | Needs |
|---|---|---|---|
| **1** | saved predictions in `results/` | every number in this README and in `docs/RESULTS.md` (except PopQA→papers and the shuffled-null refits) | CPU, minutes, this repo only |
| **2** | released hidden states (HF) | probe training, layer selection, test evaluation, all four transfer cells | CPU; 1.5–40 core-hours per grid, about 217 core-hours for all 24 (measured) |
| **3** | PopQA + paper sample + model weights | answers, scoring, self-assessment, hidden-state extraction, then level 2 | one GPU that holds Qwen3-32B in bf16 (the runs used an NVIDIA RTX PRO 6000 Blackwell Server Edition) |

### Level 1 — check every number (minutes)

```bash
python -m venv .venv && .venv/bin/pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1
.venv/bin/python scripts/verify.py      # recomputes all metrics from results/ and compares with the run records
.venv/bin/python scripts/make_tables.py # regenerates docs/RESULTS.md from the run records
```

### Level 2 — retrain probes from the released hidden states

```bash
.venv/bin/pip install -r requirements.txt            # CPU env used for all probes (torch CPU, xgboost-cpu, h5py)
export WS=/path/to/workspace                          # inputs are read from $WS/runs and $WS/artifacts
python scripts/fetch_hf.py --out "$WS" --pattern 'artifacts/*' --pattern 'runs/qwen32-popqa-full-20261104/*' \
    --pattern 'runs/qwen32-popqa-split-20261112/*' --pattern 'runs/qwen32-score-full*/*' \
    --pattern 'runs/qwen32-*self-assess-fp32-20261105/*'          # add --ipv4 if IPv6 routes hang
cp configs/sites/example.yaml configs/sites/mine.local.yaml   # fill in workspace_root, python and Slurm fields
python scripts/prevalence_pipeline.py freeze --config configs/experiments/qwen32_popqa_t_ols.yaml \
    --site configs/sites/mine.local.yaml --run-dir "$WS/runs/my-popqa-t-ols" \
    --artifact "$WS/artifacts/qwen32-full-9108-20261029/hidden_states.h5"
python scripts/prevalence_pipeline.py job --run "$WS/runs/my-popqa-t-ols" --job-stage stage9 --selection-only  # writes stage9.sbatch
sbatch "$WS/runs/my-popqa-t-ols/stage9.sbatch"                                                                 # selection, test untouched
mv "$WS/runs/my-popqa-t-ols/stage9.sbatch" "$WS/runs/my-popqa-t-ols/stage9.selection.sbatch"                   # keep the selection script
python scripts/prevalence_pipeline.py job --run "$WS/runs/my-popqa-t-ols" --job-stage stage9 --evaluate-test   # then the single test read
sbatch "$WS/runs/my-popqa-t-ols/stage9.sbatch"
```

Compare the new `grid/selection.json` and `grid/predictions_*.csv` with `results/runs/<same run>/`. This exact sequence
was tested from a fresh clone and a workspace filled only by `fetch_hf.py` (82 files): the re-run reproduced the
released selection, test metrics and a byte-identical `predictions_T_popqa.csv`.
`freeze` snapshots the config, site and code version into `run.json`; a frozen run refuses later edits.

### Level 3 — from raw data

1. Inputs: `data/eval_sample_9108.csv.gz` (in this repo), PopQA via `scripts/download_popqa.py DATASETS_DIR 098765c79ea10a2cb19c828324e33281b8336ec0`,
   Qwen3-32B weights via `scripts/prepare_model_cache.py` (revision `9216db5781bf21249d130ec9da846c4624c16137`).
2. GPU environment: `configs/requirements-gpu-cu128.txt` (install torch from the CUDA 12.8 wheel index,
   `--extra-index-url https://download.pytorch.org/whl/cu128`).
3. Rebuild the 40 runs in the order of [docs/RUNS.md](docs/RUNS.md), which lists each run's config, stages and inputs.
   Each released run's `config.json` is its exact frozen configuration.

Generation and extraction run in bf16 on a GPU, so regenerated answers and hidden states can differ slightly from the
released ones (other GPU, driver or kernel); expect close but not byte-identical probe metrics. Levels 1 and 2 are exact.

**Without Slurm.** `job` only writes an sbatch file around one command; on a workstation, run that command directly:
`python scripts/prevalence_pipeline.py STAGE --run RUN [--selection-only | --evaluate-test]`. Set `name` in the site
file to anything other than `aicr` (the `aicr` name requires a Slurm job).

## Using a probe directly

`probes/linear/` holds the six main linear probes as plain arrays (`mean`, `scale`, `coefficient`, `intercept`),
a numpy-only `apply_probe.py` and self-test states:

```bash
python probes/linear/apply_probe.py selftest
python probes/linear/apply_probe.py score --probe probes/linear/probes/R_popqa_correct.npz --states states.npy --out scores.csv
```

Every frozen fit of all 24 runs (including MLP and XGBoost seeds) is under `results/runs/<run>/grid/fits/…` or
`results/runs/<run>/probes/…`.

## Conventions

- **Layers** are 0-based transformer blocks: layer `L` is HF `output_hidden_states[L + 1]` (index 0 is the embeddings).
- **Position**: the last prompt token after `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`,
  i.e. the `"\n\n"` after the empty think block; one sequence per forward pass, no padding. bf16 forward pass, float16 storage.
- **Prompts** are in `src/prevalence_guided_rag/prompts.py`; rendered PopQA examples in `probes/linear/prompts/`.
- **Splits**: papers 6,375 / 1,366 / 1,367 (upstream split); PopQA 9,987 / 2,140 / 2,140, grouped by shared subject
  text or identical question (union-find), seed 42.
- **Selection**: validation only, rule max(AUROC, AUPRC, −layer) or max(R², Spearman, −layer); test read once after freezing.

## Repository layout

```
src/prevalence_guided_rag/   pipeline package (stages, probing engine, scoring, prompts)
scripts/                     prevalence_pipeline.py (CLI), verify.py, make_tables.py, fetch_hf.py, download helpers
configs/                     experiments/ (one file per run), sites/example.yaml, pinned requirements
results/runs/<run>/          small files of each frozen run + its frozen probe fits (byte-identical to the originals)
results/artifacts/           manifests of the paper hidden-state artifact
probes/linear/               six main linear probes, apply script, self-test
data/                        eval_sample_9108.csv.gz (paper sample), MANIFEST.tsv (every file on HF, sha256)
release/                     how this repository and the HF dataset were assembled
docs/RESULTS.md, docs/RUNS.md  generated result tables and run map (config, stages, inputs per run)
tests/                       CPU-only tests
```

## Provenance

The runs were produced on the AICR cluster between 2026-10-29 and 2026-11-13 by the research repository
`ziqun-liu/prevalence-guided-rag`; each `run.json` records its exact code commit, config and input hashes, and its
`logs/` hold the Slurm job receipts. The code here is copied unchanged from that repository at commit `f776cda`,
reduced to the modules the pipeline imports. Run records keep their original absolute paths so that their hashes
stay valid.

Out of scope: the Hart recall–judgment–recognition test, priming / teaching interventions and retrieval gating
belong to teammates' parts of the project and are not included.

## License

Code: MIT (`LICENSE`). Third-party code and data terms, including the open redistribution question for the paper
metadata: [THIRD_PARTY.md](THIRD_PARTY.md).
