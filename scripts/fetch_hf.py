"""Download released files from the Hugging Face dataset and check them against data/MANIFEST.tsv.

    python scripts/fetch_hf.py --pattern 'artifacts/*/hidden_states.h5' --out hf-download
    python scripts/fetch_hf.py --pattern 'runs/qwen32-popqa-r-l2-20261112/**' --out hf-download --ipv4

--pattern is a glob over the HF paths in the manifest (repeatable). Files keep their HF paths under --out.
Private dataset: log in first (`hf auth login`). --ipv4 forces IPv4 on hosts where IPv6 routes hang.
"""
import argparse
import csv
import fnmatch
import hashlib
import socket
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REPO = "Zzzqn/pre-answer-signal-probes"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pattern", action="append", required=True)
    ap.add_argument("--out", default="hf-download")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=None, help="HF commit to pin (default: latest)")
    ap.add_argument("--ipv4", action="store_true")
    args = ap.parse_args()
    if args.ipv4:
        original = socket.getaddrinfo
        socket.getaddrinfo = lambda host, port, family=0, *a, **k: original(host, port, socket.AF_INET, *a, **k)
    from huggingface_hub import hf_hub_download
    with open(ROOT / "data/MANIFEST.tsv", newline="") as f:
        rows = [r for r in csv.DictReader(f, delimiter="\t") if any(fnmatch.fnmatch(r["hf_path"], p) for p in args.pattern)]
    if not rows:
        sys.exit("no manifest entry matches")
    out, bad = Path(args.out), 0
    for r in rows:
        path = Path(hf_hub_download(args.repo, r["hf_path"], repo_type="dataset", revision=args.revision, local_dir=out))
        ok = path.stat().st_size == int(r["bytes"]) and sha256(path) == r["sha256"]
        bad += not ok
        print(("ok  " if ok else "BAD ") + r["hf_path"])
    print(f"{len(rows) - bad}/{len(rows)} files verified")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
