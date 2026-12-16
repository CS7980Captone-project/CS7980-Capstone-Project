"""python -m base_run <step> --model {qwen,llama,mistral} --out_dir <run folder of that model>
The experiments then use the same folder as their --run_dir."""

import argparse

from common.models import MODELS

from .run import PAPERS


def main():
    ap = argparse.ArgumentParser(prog="python -m base_run", description=__doc__)
    ap.add_argument("step", choices=["run", "merge", "validate_scorer"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--out_dir", default=None, help="run folder of the model (run, merge)")
    ap.add_argument("--model_path", help="local copy of the weights (default: the Hugging Face id)")
    ap.add_argument("--tokenizer", help="tokenizer kept in another folder (not for Mistral: its prompts use the model's own)")
    ap.add_argument("--papers", default=PAPERS, help="the papers (default: base_run/data/papers_9108.csv.gz)")
    ap.add_argument("--limit", type=int, default=0, help="run: only the first N papers (a smoke test)")
    ap.add_argument("--flush_every", type=int, default=25)
    a = ap.parse_args()
    if a.step != "validate_scorer" and not a.out_dir:
        ap.error("--out_dir is required")
    from . import run
    {"run": run.run, "merge": run.merge, "validate_scorer": run.validate_scorer}[a.step](a)


if __name__ == "__main__":
    main()
