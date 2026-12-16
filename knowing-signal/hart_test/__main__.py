"""python -m hart_test <step> --model {qwen,llama,mistral} --run_dir <run folder of that model>"""

import argparse

from common.models import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m hart_test", description=__doc__)
    ap.add_argument("step", choices=["items", "run", "analyze"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run_dir", required=True, help="run folder of the model: merged.csv; probe/scores.npz for analyze")
    ap.add_argument("--model_path", help="local copy of the weights (default: the Hugging Face id)")
    ap.add_argument("--tokenizer", help="tokenizer kept in another folder (not for Mistral: it uses the model's own)")
    ap.add_argument("--batch", type=int, default=32, help="run: prompts per forward pass")
    ap.add_argument("--items_per_batch", type=int, default=64, help="run: papers written per step")
    ap.add_argument("--probe_dir", default="probe", help="analyze: probe (folds by subject) or probe_strata")
    a = ap.parse_args()
    if a.step == "analyze":
        from .analyze import analyze as step
    else:
        from . import run
        step = run.items if a.step == "items" else run.run
    step(a)


if __name__ == "__main__":
    main()
