"""python -m probe <step> --model {qwen,llama,mistral} --run_dir <run folder of that model>"""

import argparse

from common.models import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m probe", description=__doc__)
    ap.add_argument("step", choices=["states", "fit", "analyze", "mlp"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run_dir", required=True, help="run folder of the model: merged.csv (and hidden.h5 after the step states)")
    ap.add_argument("--model_path", help="local copy of the weights (default: the Hugging Face id)")
    ap.add_argument("--tokenizer", help="tokenizer kept in another folder")
    ap.add_argument("--folds", default="subject", choices=["subject", "strata"],
                    help="fit, analyze, mlp: by subject (default) or as the earlier probe_nopca.py; strata writes to <run_dir>/probe_strata")
    ap.add_argument("--layers", default="", help="fit: comma-separated layers (default: every layer); must include the main probe layer")
    a = ap.parse_args()
    if a.step == "states":
        from .states import states as step
    elif a.step == "mlp":
        from .mlp import mlp as step
    else:
        from . import fit
        step = fit.fit if a.step == "fit" else fit.analyze
    step(a)


if __name__ == "__main__":
    main()
