"""python -m read_layers <step> --model {qwen,llama,mistral} --run_dir <run folder of that model>"""

import argparse

from common.models import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m read_layers", description=__doc__)
    ap.add_argument("step", choices=["pairs", "states", "fit", "swap", "analyze"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run_dir", required=True, help="run folder of the model: merged.csv, probe_nopca/best_layers.csv")
    ap.add_argument("--model_path", help="local copy of the weights (default: the Hugging Face id)")
    ap.add_argument("--tokenizer", help="tokenizer kept in another folder")
    ap.add_argument("--bs", type=int, default=48, help="states, swap: forward passes per batch")
    a = ap.parse_args()
    if a.step in ("pairs", "states", "fit"):
        from . import prepare
        getattr(prepare, a.step)(a)
    elif a.step == "swap":
        from . import swap
        swap.run(a)
    else:
        from . import analyze
        analyze.analyze(a)


if __name__ == "__main__":
    main()
