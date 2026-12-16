"""Upload the staging tree built by build_release.py to the Hugging Face dataset (resumable).

    python release/upload_hf.py --staging STAGING_DIR [--repo Zzzqn/pre-answer-signal-probes] [--ipv4] [--probe] [--allow-public]

--probe uploads nothing large: it only checks login, repo type and privacy, then exits.
upload_large_folder keeps its resume state in STAGING_DIR/.cache/huggingface; rerun the same command to resume.
"""
import argparse
import socket
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--staging", required=True)
    ap.add_argument("--repo", default="Zzzqn/pre-answer-signal-probes")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--ipv4", action="store_true")
    ap.add_argument("--probe", action="store_true")
    ap.add_argument("--allow-public", action="store_true", help="upload even though the dataset is public")
    args = ap.parse_args()
    if args.ipv4:
        original = socket.getaddrinfo
        socket.getaddrinfo = lambda host, port, family=0, *a, **k: original(host, port, socket.AF_INET, *a, **k)
    from huggingface_hub import HfApi
    api = HfApi()
    info = api.repo_info(args.repo, repo_type="dataset")
    print(f"user {api.whoami()['name']}; dataset {args.repo}; private={info.private}")
    if not info.private and not args.allow_public:
        sys.exit("refusing: the dataset is public; pass --allow-public to upload anyway")
    if args.probe:
        return 0
    staging = Path(args.staging)
    if not (staging / "MANIFEST.tsv").is_file():
        sys.exit("staging has no MANIFEST.tsv; run build_release.py first")
    api.upload_large_folder(repo_id=args.repo, repo_type="dataset", folder_path=staging, num_workers=args.workers,
                            ignore_patterns=[".cache/**"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
