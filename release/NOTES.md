# How this repository was assembled

- **Source.** Research repository `ziqun-liu/prevalence-guided-rag`, branch `codex/prevalence-pipeline`, commit
  `f776cda9f9e1868d332f08a717af3dcd57d3e18a` (2026-11-29). The frozen runs themselves were produced by earlier
  commits; each run's `run.json` records its own `code_commit`.
- **Code.** The modules reachable from `scripts/prevalence_pipeline.py` (static import closure), plus `telemetry.py`
  (started by the Slurm job script), `probe_ols.py` (import shim), the probe export/apply helpers and the page-view
  baseline module. Copied byte for byte. Dashboards, monitors, GPU diagnostics, report and slide builders, CV
  continuation and budget-preflight tooling were left out.
- **Changes to copied files** (the only ones):
  - `configs/sites/example.yaml` (from `aicr.example.yaml`): name, host and user replaced by placeholders.
  - `scripts/download_popqa.py`: the output directory is now a required argument instead of a fixed cluster path.
  - Tests: `test_cv_continuation.py` and `test_mlp_report.py` dropped (they test excluded tooling);
    `test_stage8.py` lost its live-monitor test; `test_site_runtime.py` uses `example.yaml` and no longer loads
    the CV config; the functions below were removed because they test excluded GPU-preflight, budgeted-run,
    CV or shell-wrapper tooling:
    - `tests/test_prevalence_smoke.py::test_both_cli_smoke`
    - `tests/test_probe_cv.py::test_cpu_templates_and_cv_config_are_separate`
    - `tests/test_probe_cv.py::test_benchmark_total_cap_survives_resume_and_has_separate_acceptance`
    - `tests/test_stages.py::test_cli_priority_and_explicit_budget_are_forwarded`
    - `tests/test_stages.py::test_resource_templates_and_fixed_models`
    - `tests/test_stages.py::test_cli_safe_stop_returns_75_not_success`
    - `tests/test_stages.py::test_unexpected_gpu_rejected_before_weight_load`
    - `tests/test_stages.py::test_flexible_gpu_rejects_unverified_node`
    - `tests/test_stages.py::test_flexible_gpu_checks_actual_type_and_memory`
    - `tests/test_stages.py::test_batch_candidates_check_every_partition`
    - `tests/test_workflow_checks.py::test_training_wrapper_stops_before_training_on_bad_artifact`
    - `tests/test_workflow_checks.py::test_real_full_and_training_wrappers_with_local_tiny_model`
- **Results.** `release/build_release.py` (lists in `runs.txt`, `artifacts.txt`): every file of the 40 runs and of
  the paper hidden-state artifact goes to the HF dataset unchanged (hard-linked staging, then
  `release/upload_hf.py`). The repository copy keeps each run's small files and its frozen fits; files under
  `grid/fits/`, `probes/checkpoints/`, `probes/evaluation/`, per-layer engine fits, `*.h5`, `telemetry.jsonl` and
  any file over 20 MB stay on HF only, except the frozen (selected) fits, which are copied without their
  resume checkpoints (`epoch-*.pt`). `data/MANIFEST.tsv` lists all HF files with sha256 (21,441 after the 2026-12-16 addition below).
- **Checks at assembly time (2026-12-16).** `scripts/verify.py`: 190 checks, 0 failures. `pytest`: 203 passed
  (CPU env `requirements.txt`). Repository copies re-hashed against the originals. No file over 20 MB; no
  credentials found by a pattern scan.
- **HF dataset** (`Zzzqn/pre-answer-signal-probes`, uploaded private at commit `de7eed669d`, made public by the owner on 2026-12-16): all 21,380 manifest files
  present with matching sizes; the 9,776 LFS files also match their manifest sha256.
- **Round trip.** Both hidden-state HDF5 files downloaded with `scripts/fetch_hf.py` matched their sha256; the six
  linear probes in `probes/linear/` re-scored every row of the downloaded states and matched the saved predictions
  (max |diff| 4e-16 for logistic, 2e-6 for Ridge, which ran in float32).
- **Level 2 spot check.** `qwen32-popqa-t-ols` re-run from this repository's code (freeze → selection → test):
  same frozen layer and candidate table, identical test metrics, and a byte-identical `predictions_T_popqa.csv`.
- **Addition (2026-12-16).** Five more runs: direct self-assessment T evaluation on papers and PopQA
  (`qwen32-t-eval-20261105`, `qwen32-popqa-t-eval-20261105` with its input `qwen32-popqa-transfer-main-20261105`),
  the three-prompt comparison `qwen32-t-variants-20261112`, and the shuffled-label null
  `qwen32-r-shuffle-null-20261105`. `scripts/verify.py` now runs 280 checks (0 failures); uploaded to the
  (public) HF dataset with `--allow-public`.
- **Level 2 from scratch (2026-12-16).** Fresh clone of `40e61b5`, workspace filled only by `scripts/fetch_hf.py`
  with the README patterns (82 files, all sha256-verified), site file written from `configs/sites/example.yaml`,
  then freeze → selection (Slurm job 2220531) → test (2221164) for `qwen32_popqa_t_ols.yaml`: same frozen choice
  and candidate table, identical test metrics, byte-identical `predictions_T_popqa.csv`.
