"""python -m readout_repair <step> --model {qwen,llama,mistral} --run_dir <run folder of that model>"""

import argparse

from common.models import MODELS


def main():
    ap = argparse.ArgumentParser(prog="python -m readout_repair", description=__doc__)
    ap.add_argument("step", choices=["run", "analyze"])
    ap.add_argument("--model", required=True, choices=sorted(MODELS))
    ap.add_argument("--run_dir", required=True, help="run folder of the model, after read_layers has run in it")
    ap.add_argument("--model_path", help="local copy of the weights (default: the Hugging Face id)")
    ap.add_argument("--tokenizer", help="tokenizer kept in another folder")
    ap.add_argument("--variants", default="vq,vo,kq")
    ap.add_argument("--seeds", default="0", help="run: repetitions, e.g. 1,2 (0 is the first run; files of other seeds get _s<seed>)")
    ap.add_argument("--bs", type=int, default=8, help="run: sequences per backward pass (halved automatically when memory runs out)")
    ap.add_argument("--bs_eval", type=int, default=16, help="run: sequences per forward pass of the evaluation")
    a = ap.parse_args()
    from . import train
    (train.run if a.step == "run" else train.analyze)(a)


if __name__ == "__main__":
    main()
