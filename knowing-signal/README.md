# The Knowing Signal: code

Code for the experiments on the *knowing signal* of three instruction-tuned language models on the academic
authorship dataset (9,108 papers, "Dreaming Up Authors"): a linear readout, at the last token of a question ("Who are the
authors of the paper titled '...' which was published in ...?"), of whether the model will name the authors
correctly, and its relation to the model's decision to answer directly or to search.

| key | model | decoder layers |
|---|---|---|
| `qwen` | Qwen/Qwen3-32B | 64 |
| `llama` | meta-llama/Llama-3.3-70B-Instruct | 80 |
| `mistral` | mistralai/Mistral-Small-3.2-24B-Instruct-2506 | 40 |

## Layout

```
common/               shared by every experiment
  models.py           the three models, loading
  prompts.py          the paper question and the prompts built from it (retrieval_prompts.py of the reported runs)
  builder.py          the prompts as token ids, per model as its base run built them, with the index of '?'
  scoring.py          scoring of generated author lists (scholar_utils.py); normalize
  scholar_utils.py    author-name matching of the reported runs, unchanged
  probes.py           the question table, the '?' states, cross-fitted ridge probes
base_run/             the base pipeline: answers, decision, tool prompts, '?' states of every paper
probe/                Probe: whether the model will answer right is linearly readable at '?' (an MLP reads no more)
hart_test/            Hart test: on papers answered wrongly, the signal predicts recognizing the right author list
read_layers/          Read layers: does the decision use the signal, in which layers does it read '?', has the signal formed there
readout_repair/       LoRA readout repair: changing only how the last question token is read repairs the decision
tests/                CPU tests on synthetic data (no model, no data)
```

An experiment is a package next to `common/` with its own README, a command line
(`python -m <package> <step> --model <key> --run_dir <folder>`) and a `run.sh`. It reads a model's run folder and
writes into a subfolder of it.

## Dataset-specific choices (compared with PopQA)

| | PopQA | authorship |
|---|---|---|
| question | one template per relation | one template: "Who are the authors of the paper titled '{title}' which was published in {year}?" |
| group used for "within" | relation | research field (`field`, 8 fields) |
| popularity P | log(1 + monthly page views) | log(1 + citations) |
| answered right | an accepted answer in the greedy answer | `n_match > 0`: at least one real author named (Qwen, Mistral: the reported counts; Llama: scored here) |
| system message, tool | Wikipedia search | "You are a helpful academic assistant."; `search_papers` |
| run folder | `core/` (relations with a stock answer dropped) | the base run folder itself (no subset) |
| Read-layers window | fixed per model in `read_layers/base.py` | measured on this dataset by `read_layers analyze` → `locate/window.json`, then used by `readout_repair` |
| Hart options | other questions' canonical answers | author lists of other papers of the same field with the same number of authors (1-6 authors) |
| Mistral prompts | chat template | V7-Tekken token ids written out, as the reported base run did (`common/builder.py`) |

## Setup

```
pip install -r requirements.txt
python tests/test_read_layers_synthetic.py              # CPU, seconds
python tests/test_probe_hart_synthetic.py               # CPU, seconds
```

Order: `base_run` first (its output folder is the `--run_dir` of every experiment); then `probe` (`hart_test` reads
its scores); `read_layers` before `readout_repair`, which starts from the folders `read_layers` leaves and reads the
window it measured.

GPU steps load a model in bfloat16 on one device. Weights are taken from the Hugging Face hub, or from a local copy
named by `--model_path` / `KS_MODEL_PATH`; `--tokenizer` / `KS_TOKENIZER` names a tokenizer kept in another folder
(not for Mistral: its prompts use the model's own tokenizer, see `common/models.py`).

## The run folder of a model

| file | content |
|---|---|
| `merged.csv` | one row per paper: `paper_id`, `title`, `year`, `field`, `citations`, `citation_bin`, `authors` (JSON), `n_match`, `n_hal`, `n_unretr` (scoring of the model's answer), `T_fc`, `T_fc_swapped` (probability of "answer directly" in the two option orders), tool probabilities |
| `hidden.h5` | `H_last_query` [paper, layer, dimension]: the state at the last token of the question in the plain prompt; `paper_id` |
| `probe_nopca/best_layers.csv` | the layer chosen for each probe target on one half of the papers (written by `probe fit` if missing) |

## What was checked

On tiny models with the Llama architecture, random weights and a byte-level tokenizer (real torch and transformers,
CPU): `base_run` against the reported scripts (`full_run.py`, `mistral_run.py`, `llama_run.py`), `hart_test run`
against `rjr.py`; every experiment run end to end on a 360-paper run folder of the tiny model; the analyses on
synthetic data with known answers. See each README. All steps have since run on the three models (Qwen3-32B, Llama-3.3-70B, Mistral-Small-3.2-24B) on a GPU cluster; the numbers are in Results and in `../results`.
