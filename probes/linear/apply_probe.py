"""Apply a hand-off linear probe to Qwen3-32B last-prompt-token hidden states. Needs only numpy.

  python apply_probe.py selftest
      Re-scores the stored self-test states with every probe and compares with the stored expected scores.
  python apply_probe.py score --probe probes/R_popqa_correct.npz --states states.npy [--ids ids.json] --out scores.csv
      states.npy: (n, 65, 5120) in HF output_hidden_states order (index 0 = embeddings),
                  or (n, 5120) already taken at the probe's hf_hidden_states_index.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def load_probe(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def score(states, probe):
    """Probe output for each row: sigmoid score for logistic (R) probes, regression value for Ridge (P, T)."""
    x = np.asarray(states)
    if x.ndim == 3:
        x = x[:, int(probe["hf_hidden_states_index"]), :]
    if x.ndim != 2 or x.shape[1] != probe["mean"].shape[0]:
        raise ValueError(f"expected (n, 65, 5120) or (n, 5120) states, got {np.shape(states)}")
    z = ((x.astype(np.float64) - probe["mean"]) / probe["scale"]) @ probe["coefficient"] + float(probe["intercept"])
    return 1.0 / (1.0 + np.exp(-z)) if str(probe["kind"]) == "logistic" else z


def selftest(root):
    worst = 0.0
    for sample_path in sorted((root / "selftest").glob("selftest_*.npz")):
        with np.load(sample_path, allow_pickle=False) as s:
            sample = {k: s[k] for k in s.files}
        hf = sample["hf_index"].tolist()
        for key in (k for k in sample if k.startswith("expected__")):
            probe = load_probe(root / "probes" / f"{key.split('__', 1)[1]}.npz")
            got = score(sample["states"][:, hf.index(int(probe["hf_hidden_states_index"])), :], probe)
            diff = float(np.max(np.abs(got - sample[key])))
            worst = max(worst, diff)
            print(f"{sample_path.name:22s} {key.split('__', 1)[1]:18s} max |diff| {diff:.1e}")
    print("OK" if worst < 1e-9 else "MISMATCH")
    return worst < 1e-9


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    s = sub.add_parser("score")
    s.add_argument("--probe", required=True)
    s.add_argument("--states", required=True)
    s.add_argument("--ids", help="JSON list of row IDs in the same order as the states")
    s.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.cmd == "selftest":
        raise SystemExit(0 if selftest(HERE) else 1)
    probe = load_probe(args.probe)
    values = score(np.load(args.states, mmap_mode="r"), probe)
    ids = json.loads(Path(args.ids).read_text()) if args.ids else list(range(len(values)))
    if len(ids) != len(values):
        raise ValueError("ids and states differ in length")
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "score"])
        w.writerows((i, repr(float(v))) for i, v in zip(ids, values))
    print(f"{len(values)} rows -> {args.out}")


if __name__ == "__main__":
    main()
