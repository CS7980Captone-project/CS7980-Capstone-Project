"""Assemble this repository's results/ and the Hugging Face staging tree from frozen AICR runs.

Every file of every listed run (and of the paper hidden-state artifact) goes to the HF dataset, byte for byte.
The GitHub repository receives the small files of each run plus the frozen (selected) probe fits; the full
layer x candidate grids, the hidden-state HDF5 files and other large files stay on HF only. data/MANIFEST.tsv
lists every HF file with its size, sha256 and whether a copy is in this repository.

    python release/build_release.py plan  --workspace WS
    python release/build_release.py build --workspace WS --repo . --staging STAGING_DIR

The source runs are only read. Staging uses hard links (same file system), so originals are never modified.
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GITHUB_MAX_BYTES = 20 * 1024 * 1024
EXCLUDE_NAMES = {"grid.writer.lock", "probes.writer.lock"}
HF_ONLY_DIRS = ("grid/fits/", "probes/checkpoints/", "probes/evaluation/")
HF_ONLY_PATTERNS = (re.compile(r"^probes/layer_\d+\.(npz|parameters\.json)$"), re.compile(r"\.h5$"),
                    re.compile(r"(^|/)telemetry\.jsonl$"), re.compile(r"\.lock$"))


def runs_list():
    return [l.split("#")[0].strip() for l in (HERE / "runs.txt").read_text().splitlines() if l.split("#")[0].strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def selected_paths(run_dir):
    """Relative paths of the frozen fit(s) of one run, by its own selection record."""
    keep = set()
    grid = run_dir / "grid/selection.json"
    if grid.is_file():
        for target, sel in json.loads(grid.read_text())["selections"].items():
            base = run_dir / "grid/fits" / target / f"layer_{sel['selected_layer']}" / sel["selected_candidate"]
            for p in base.rglob("*"):
                if p.is_file() and not p.name.startswith("epoch-"):
                    keep.add(str(p.relative_to(run_dir)))
        return keep
    summary = run_dir / "probes/summary.json"
    if summary.is_file():
        layer = json.loads(summary.read_text())["selected_layer"]
        probes = run_dir / "probes"
        for pattern in (f"layer_{layer}.npz", f"layer_{layer}.parameters.json", f"evaluation/layer_{layer}.*",
                        f"evaluation/seed_*", f"checkpoints/layer_{layer}.json", f"checkpoints/layer_{layer}/**/*"):
            for p in probes.glob(pattern):
                if p.is_file() and not p.name.startswith("epoch-"):
                    keep.add(str(p.relative_to(run_dir)))
    return keep


def classify(rel, size, selected):
    """'github' (copied to the repo and on HF) or 'hf' (HF only)."""
    if rel in selected:
        return "github"
    if rel.startswith(HF_ONLY_DIRS) or any(p.search(rel) for p in HF_ONLY_PATTERNS) or size > GITHUB_MAX_BYTES:
        return "hf"
    return "github"


def walk(workspace):
    """Yield (hf_path, source_path, size, where) for every released file."""
    for run in runs_list():
        run_dir = workspace / "runs" / run
        if not run_dir.is_dir():
            raise SystemExit(f"missing run: {run_dir}")
        selected = selected_paths(run_dir)
        for p in sorted(run_dir.rglob("*")):
            if not p.is_file() or p.name in EXCLUDE_NAMES or "__pycache__" in p.parts:
                continue
            rel = str(p.relative_to(run_dir))
            size = p.stat().st_size
            yield f"runs/{run}/{rel}", p, size, classify(rel, size, selected)
    for art in (l.strip() for l in (HERE / "artifacts.txt").read_text().splitlines() if l.strip() and not l.startswith("#")):
        art_dir = workspace / "artifacts" / art
        for p in sorted(art_dir.rglob("*")):
            if not p.is_file() or p.name.endswith(".lock"):
                continue
            rel = str(p.relative_to(art_dir))
            size = p.stat().st_size
            where = "hf" if rel.endswith(".h5") or size > GITHUB_MAX_BYTES else "github"
            yield f"artifacts/{art}/{rel}", p, size, where


def plan(args):
    totals = {}
    for hf_path, _, size, where in walk(Path(args.workspace)):
        t = totals.setdefault(where, [0, 0])
        t[0] += 1
        t[1] += size
    for where, (n, b) in sorted(totals.items()):
        print(f"{where:7s} {n:7d} files {b / 1e9:8.3f} GB")
    print(f"HF total {sum(n for n, _ in totals.values())} files {sum(b for _, b in totals.values()) / 1e9:.3f} GB")


def build(args):
    workspace, repo, staging = Path(args.workspace), Path(args.repo).resolve(), Path(args.staging)
    if staging.exists():
        raise SystemExit(f"staging exists, refusing to reuse: {staging}")
    rows = []
    for hf_path, src, size, where in walk(workspace):
        digest = sha256(src)
        dest = staging / hf_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.link(src, dest)  # hard link: no copy, original untouched
        if where == "github":
            target = repo / "results" / hf_path
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
            if sha256(target) != digest:
                raise SystemExit(f"copy mismatch: {hf_path}")
        rows.append((hf_path, size, digest, "yes" if where == "github" else "no"))
    manifest = repo / "data/MANIFEST.tsv"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    with manifest.open("w", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["hf_path", "bytes", "sha256", "in_github"])
        w.writerows(rows)
    shutil.copy2(manifest, staging / "MANIFEST.tsv")
    print(json.dumps({"files": len(rows), "github_files": sum(r[3] == "yes" for r in rows),
                      "github_bytes": sum(r[1] for r in rows if r[3] == "yes"), "hf_bytes": sum(r[1] for r in rows)}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=["plan", "build"])
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--repo", default=".")
    ap.add_argument("--staging")
    args = ap.parse_args()
    if args.mode == "build" and not args.staging:
        ap.error("build needs --staging")
    (plan if args.mode == "plan" else build)(args)


if __name__ == "__main__":
    sys.exit(main())
