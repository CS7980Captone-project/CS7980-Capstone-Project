# Third-party material

| Material | Where | Origin | Terms |
|---|---|---|---|
| Author-name matcher (`NameMatcher`, `score_authors`), answer cleaning | `src/prevalence_guided_rag/scoring.py` (copied verbatim, marked in the file) | Dreaming Up Authors code release (Zhong, Yirga, Ma, Le, Hu, 2026) | MIT, see `THIRD_PARTY_LICENSE_DUA.txt` |
| Prompt wording, sample field mapping, HF loading pattern, layer indexing | `src/prevalence_guided_rag/` (see `UPSTREAM_LICENSE.txt`) | same | MIT |
| 9,108-paper evaluation sample (titles, authors, years, citation counts) | `data/eval_sample_9108.csv.gz`, answer and score tables under `results/runs/` | Dreaming Up Authors data release, derived from Microsoft Open Academic Graph v2 and the Semantic Scholar API | The upstream release states that redistribution of this bibliographic metadata is **not yet confirmed** (Semantic Scholar's terms restrict redistributing derived corpora). It is included here and in the public HF dataset (`results/runs/qwen32-score-full*/scored/scored.tsv.gz`, `qwen32-generate-full-20261104/generation/answers.jsonl` and the paper sample). If a rights holder objects, the affected files will be removed. |
| PopQA questions and answers | downloaded by `scripts/download_popqa.py` (`akariasai/PopQA`, revision `098765c79ea10a2cb19c828324e33281b8336ec0`); derived targets in `results/runs/qwen32-popqa-split-20261112/` | Mallen et al., 2023 | No license is declared on the dataset card at that revision; check the original release before redistribution. |
| Qwen3-32B (revision `9216db5781bf21249d130ec9da846c4624c16137`) | weights are not included; hidden states and generated answers are | Qwen team | The model license applies to the weights; the released hidden states and answers are model outputs. |
