"""Download the pinned PopQA snapshot (plan 2) to a workspace datasets directory and write a checksum manifest.

Run in a CPU allocation with the project CPU env. Refuses to overwrite an existing snapshot.
Usage: python -I scripts/download_popqa.py [WORKSPACE_DATASETS_DIR] [REVISION]
"""
import hashlib, json, sys
from pathlib import Path
from huggingface_hub import HfApi, snapshot_download
api = HfApi()
if len(sys.argv) < 2:
    sys.exit("usage: python -I scripts/download_popqa.py WORKSPACE_DATASETS_DIR [REVISION]")
base = Path(sys.argv[1])
info = api.dataset_info("akariasai/PopQA", revision=sys.argv[2] if len(sys.argv) > 2 else None)
sha = info.sha
root = base / f"popqa-{sha}"
if root.exists():
    sys.exit(f"exists: {root}")
path = Path(snapshot_download("akariasai/PopQA", repo_type="dataset", revision=sha, local_dir=root))
files = {str(p.relative_to(path)): {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
         for p in sorted(path.rglob("*")) if p.is_file() and ".cache" not in p.parts}
manifest = {"repo": "akariasai/PopQA", "repo_type": "dataset", "revision": sha,
            "last_modified": str(info.last_modified), "card_license": (info.card_data or {}).get("license") if info.card_data else None,
            "files": files}
(path / "DOWNLOAD_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
print(json.dumps(manifest, indent=2))
