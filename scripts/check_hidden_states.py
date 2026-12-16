"""Check a complete representation artifact against its source and configuration."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from prevalence_guided_rag.artifacts import write_json
from prevalence_guided_rag.config import PROJECT_ROOT, load_config, resolve_path

from prevalence_guided_rag.stages.stage3_accept import check_hidden_states


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs/prevalence.yaml")
    parser.add_argument("--input", help="HDF5 override; defaults to extraction.output")
    parser.add_argument("--limit", type=int, help="Same development subset used by extraction")
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--report", help="Optional JSON report path")
    parser.add_argument("--audit", action="store_true", help="Inspect incomplete statuses; never certifies completion")
    args = parser.parse_args()
    config = load_config(resolve_path(args.config))
    report = check_hidden_states(args.input or config["extraction"]["output"], config,
                                 limit=args.limit, expected_count=args.expected_count,
                                 require_full=args.require_full, audit=args.audit)
    if args.report:
        artifact = resolve_path(args.input or config["extraction"]["output"])
        if resolve_path(args.report) in {artifact, artifact.with_suffix(".manifest.json"),
                                       artifact.with_suffix(".splits.json"), resolve_path(args.config),
                                       resolve_path(config["dataset"]["path"])}:
            parser.error("Report path must not overwrite input/config/source")
        write_json(resolve_path(args.report), report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
