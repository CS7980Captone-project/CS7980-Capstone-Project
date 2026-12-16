"""Download/verify indexed checkpoints without tokenization or model imports."""
import argparse
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prevalence_guided_rag.config import load_config, resolve_path
from prevalence_guided_rag.models import checkpoint_files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", action="append", required=True)
    parser.add_argument("--download", choices=["metadata", "weights"])
    parser.add_argument("--output", default="outputs/cache_preparation")
    args = parser.parse_args()
    destination = resolve_path(args.output)
    destination.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    exit_code = 0
    for filename in args.config:
        config = load_config(resolve_path(filename))
        started = time.monotonic()
        report = {"commit": commit, "host": socket.gethostname(), "python": sys.executable,
                  "started_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                  "config": str(resolve_path(filename)), "model": config["model"],
                  "download": args.download, "HF_HOME": os.environ.get("HF_HOME"),
                  "HF_HUB_CACHE": os.environ.get("HF_HUB_CACHE"),
                  "download_dependencies": {name: importlib.metadata.version(name)
                                            for name in ("huggingface-hub", "PyYAML", "requests", "urllib3")},
                  "gpu_forward_status": "not_run", "prompt_preflight_status": "not_run"}
        try:
            report["weights"] = checkpoint_files(config["model"], args.download)
            report["status"] = "complete" if report["weights"]["complete"] else "incomplete"
        except Exception as exc:
            report["status"] = "failed"
            report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        report["wall_seconds"] = time.monotonic() - started
        (destination / (Path(filename).stem + ".json")).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report), flush=True)
        if report["status"] == "failed":
            return 1  # Stop this preparation sequence; no automatic retry here.
        if report["status"] != "complete":
            exit_code = 2
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
