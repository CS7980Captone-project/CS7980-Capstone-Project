# Base pipeline

Every experiment starts from a model's run folder, which this pipeline makes: for every one of the 9 108 papers,
whether the model can name its authors, its decision to answer directly or to search in both option orders, the tool
prompts, and the state at the last token of the question.

## What it does

`run` (GPU), per paper, one branch per model, each as the reported run of that model did it:

1. plain prompt (the question alone) → the state at the question's last token ('?') at every layer → `hidden.h5`
2. the decision prompt ("(A) answer directly / (B) search") in both option orders → `T_fc`, `T_fc_swapped`
   (probability of "answer directly"); Tz = the mean of their logits
3. answer prompt + the true author list (teacher forcing) → `gold_lp_all`, `gold_lp_first`
4. two tool prompts (paper search, web search) → `p_tool_main`, `p_tool_v2_web` and their logits

Whether the model names the authors (`n_match`, `n_hal`, `n_unretr`; R_any = `n_match > 0`):

| model | reported script | answers |
|---|---|---|
| `qwen` | `full_run.py` | the released scores of Qwen3-32B's answers (`data/qwen_scored.tsv.gz`) |
| `mistral` | `mistral_run.py` | the released scores of Mistral's answers (in `data/papers_9108.csv.gz`); prompts written out as V7-Tekken ids |
| `llama` | `llama_run.py` | generated here (the release's prompt, greedy, 96 tokens) and scored with the released scorer (`common/scholar_utils.py`) |

Model details kept from the reported runs: Qwen's and Mistral's tool probability is that of the tool-call token
(`<tool_call>`, `[TOOL_CALLS]`) against the rest; Llama's sums the first tokens a tool call can start with; Llama's
system header has the date fixed ("26 Jul 2024", the template's default) and the tools listed in the system block;
Mistral keeps the A/B probability mass (`ab_mass`). `merge` (CPU, also called at the end of `run`) writes
`merged.csv` with the columns of the reported runs' `merged.csv` files.

`results.csv` is the commit log: a paper counts as done once its row is in it; a rerun continues.

The papers: `data/papers_9108.csv.gz` (title, year, field, citations, citation bin, authors; Qwen's released counts
as `qwen_n_*`, Mistral's as `n_*`), the same file for the three models.

## Run

```
bash base_run/run.sh mistral /path/to/mistral          # GPU, hours; continues when called again
BASE_ARGS="--limit 50" bash base_run/run.sh mistral /path/to/smoke    # a smoke test
python -m base_run validate_scorer --model llama                      # CPU, seconds: the scorer against the released counts
```

or `python -m base_run run | merge --model mistral --out_dir $OUT`. The experiments use `$OUT` as their `--run_dir`.
Llama's scorer needs `nameparser<2` and `unidecode` (in `requirements.txt`).

## What was checked

On tiny models with the Llama architecture, random weights and a byte-level tokenizer (real torch 2 and transformers
4.57, CPU), 25 papers, against the reported scripts:

| | `results.csv` | `hidden.h5` | `merged.csv` |
|---|---|---|---|
| `qwen` vs `full_run.py` | every shared column identical; tool probability within 7e-17 (the script's other formula) | identical | the 26 columns of the run on record |
| `mistral` vs `mistral_run.py` | identical (the second tool is new) | identical | the 32 columns of the run on record |
| `llama` vs `llama_run.py` | identical | identical | identical, 35 columns |

`validate_scorer` rescoring the 9 108 released Qwen answers gives the released `n_match`, `n_hal`, `n_unretr` for
every paper. All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.
