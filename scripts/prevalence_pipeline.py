"""Stage 0–4 CLI; legacy extraction/check/training entry points remain supported."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from prevalence_guided_rag.config import load_config, resolve_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["stage0", "stage1", "stage2", "stage3", "stage4", "stage8", "score", "stage9", "popqa", "popqa_score", "popqa_transfer", "self_assess", "t_table", "t_eval", "shuffle_null", "popqa_self_assess", "popqa_t_table", "popqa_t_eval", "popqa_t_transfer", "popqa_split", "cross_eval", "t_variants", "merge", "benchmark", "freeze", "job"])
    parser.add_argument("--config", default="configs/prevalence.yaml")
    parser.add_argument("--output")
    parser.add_argument("--input", nargs="+")
    parser.add_argument("--download", choices=["metadata", "weights"], help="Explicit online preparation only")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-batches", type=int)
    parser.add_argument("--site", help="Explicit site YAML (freeze only)")
    parser.add_argument("--run-dir", help="New independent run directory (freeze only)")
    parser.add_argument("--artifact", help="Explicit shared representation HDF5 (freeze only)")
    parser.add_argument("--run", help="Execute a frozen config/site snapshot")
    parser.add_argument("--job-stage", choices=["stage0", "stage1", "stage2", "stage3", "stage4", "stage8", "score", "stage9", "popqa", "popqa_score", "popqa_transfer", "self_assess", "t_table", "t_eval", "shuffle_null", "popqa_self_assess", "popqa_t_table", "popqa_t_eval", "popqa_t_transfer", "popqa_split", "cross_eval", "t_variants", "benchmark"])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-layers", type=int)
    parser.add_argument("--small-count", type=int, default=50)
    parser.add_argument("--count", type=int, default=200)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--evaluate-test", dest="evaluate_test", action="store_true", default=None)
    evaluation.add_argument("--selection-only", dest="evaluate_test", action="store_false")
    args = parser.parse_args()
    if args.stage == "freeze":
        if not all((args.site, args.run_dir, args.artifact)) or args.run:
            parser.error("freeze requires --site, --run-dir and --artifact")
        from prevalence_guided_rag.site_runtime import freeze_run
        print(json.dumps(freeze_run(args.config, args.site, args.run_dir, args.artifact, args.limit), indent=2))
        return 0
    if args.stage == "job":
        if not args.run or not args.job_stage:
            parser.error("job requires --run and --job-stage")
        from prevalence_guided_rag.site_runtime import render_job
        print(render_job(args.run, args.job_stage, resume=args.resume,
                         evaluate_test=args.evaluate_test, download=args.download))
        return 0
    if args.site or args.run_dir or args.artifact:
        parser.error("Site/run/artifact settings must first be frozen with stage=freeze")
    if args.download and args.stage != "stage0":
        parser.error("Downloads belong only to Stage 0")
    if args.run:
        if args.output or args.input or args.limit is not None or args.config != "configs/prevalence.yaml":
            parser.error("Frozen runs reject live config/path/limit overrides; freeze a new run")
        from prevalence_guided_rag.site_runtime import execution
        with execution(args.run, args.stage, args.download) as (config, record):
            code = dispatch(args, config)
            status = "safe_stopped" if code == 75 else "stage_completed" if code == 0 else "incomplete"
            if args.stage == "stage4":
                progress = Path(config["probe"]["output"]) / "progress.json"
                if progress.is_file():
                    status = json.loads(progress.read_text(encoding="utf-8"))["status"]
            record.update(exit_code=code, status=status)
            return code
    return dispatch(args, load_config(resolve_path(args.config)))


def dispatch(args, config):
    if args.limit is not None:
        config["dataset"]["limit"] = args.limit
    if args.download and args.stage != "stage0":
        raise ValueError("Downloads belong only to Stage 0")
    if args.stage == "stage0":
        from prevalence_guided_rag.stages.stage0_prepare import prepare
        result = prepare(config, args.output or str(resolve_path(config["extraction"]["output"]).with_suffix(".prepare.json")), args.download)
        print(json.dumps({k: v for k, v in result.items() if k != "prompts"}, indent=2))
        return 0 if result["status"] == "ready_offline" else 2
    if args.stage == "stage1":
        from prevalence_guided_rag.stages.stage1_plan import freeze_plan
        plan = freeze_plan(config, output=args.output or config["extraction"].get("plan") or
                           str(resolve_path(config["extraction"]["output"]).with_suffix(".plan.json")))
        result = {"status": "frozen", "plan_sha256": plan["plan_sha256"], "n_samples": len(plan["sample_ids"]),
                  "split_counts": {k: len(v) for k, v in plan["splits"].items()}}
    elif args.stage == "benchmark":
        from prevalence_guided_rag.stages.stage2_benchmark import benchmark
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = benchmark(config, args.output, args.small_count, args.count, stop)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "stage8":
        from prevalence_guided_rag.stages.stage8_generate import run_generation
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = run_generation(config, stop)
        print(json.dumps({k: v for k, v in result.items() if k != "settings"}, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "score":
        from prevalence_guided_rag.stages.stage8_score import score_answers
        result = score_answers(config)
    elif args.stage == "stage9":
        from prevalence_guided_rag.stages.probing.grid import run_grid
        from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop, SafeProbeStop
        stop = ProbeStop()
        try:
            with stop.signals():
                result = run_grid(config, stop, evaluate_test=args.evaluate_test is True)
        except SafeProbeStop:
            return 75
        print(json.dumps({k: v for k, v in result.items() if k != "targets"}, indent=2))
        return 0
    elif args.stage == "popqa":
        from prevalence_guided_rag.stages.stage11_popqa import run_popqa
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = run_popqa(config, stop)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "popqa_score":
        from prevalence_guided_rag.stages.stage11_popqa import score_popqa
        result = score_popqa(config)
    elif args.stage == "popqa_transfer":
        from prevalence_guided_rag.stages.stage12_popqa_transfer import run_transfer
        result = {k: v for k, v in run_transfer(config).items() if k != "probes"}
    elif args.stage == "self_assess":
        from prevalence_guided_rag.stages.stage13_self_assess import run_self_assess
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = run_self_assess(config, stop)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "t_table":
        from prevalence_guided_rag.stages.stage13_self_assess import build_t_table
        result = build_t_table(config)
    elif args.stage == "t_eval":
        from prevalence_guided_rag.stages.stage14_t_eval import run_t_eval
        result = {k: v for k, v in run_t_eval(config).items() if k in ("status", "protocol", "n_test", "main", "t_probes")}
    elif args.stage == "shuffle_null":
        from prevalence_guided_rag.stages.probing.shuffle_null import run_shuffle_null
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = run_shuffle_null(config, stop)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "popqa_self_assess":
        from prevalence_guided_rag.stages.stage15_popqa_self_assess import run_popqa_self_assess
        from prevalence_guided_rag.stages.stage2_extract import StopRequest
        stop = StopRequest()
        with stop.signals():
            result = run_popqa_self_assess(config, stop)
        print(json.dumps(result, indent=2))
        return 0 if result["status"] == "completed" else 75
    elif args.stage == "popqa_t_table":
        from prevalence_guided_rag.stages.stage15_popqa_self_assess import build_t_popqa_table
        result = build_t_popqa_table(config)
    elif args.stage == "popqa_t_eval":
        from prevalence_guided_rag.stages.stage15_popqa_self_assess import run_popqa_t_eval
        result = {k: v for k, v in run_popqa_t_eval(config).items() if k in ("status", "protocol", "n", "accuracy", "T_main", "s_pop_only", "r_transfer_main")}
    elif args.stage == "popqa_t_transfer":
        from prevalence_guided_rag.stages.stage15_popqa_self_assess import run_popqa_t_transfer
        result = run_popqa_t_transfer(config)
    elif args.stage == "popqa_split":
        from prevalence_guided_rag.stages.stage16_popqa_split import run_popqa_split
        result = run_popqa_split(config)
    elif args.stage == "cross_eval":
        from prevalence_guided_rag.stages.stage17_cross_eval import run_cross_eval
        result = {k: v for k, v in run_cross_eval(config).items() if k != "entries"}
    elif args.stage == "t_variants":
        from prevalence_guided_rag.stages.stage18_t_variants import run_t_variants
        result = {k: v for k, v in run_t_variants(config).items() if k != "results"}
    elif args.stage == "stage2":
        from prevalence_guided_rag.stages.stage2_extract import run_extraction, StopRequest, SAFE_STOP_EXIT
        if args.output:
            config["extraction"]["output"] = args.output
        stop = StopRequest()
        with stop.signals():
            result = run_extraction(config, shard_index=args.shard_index, stop=stop, max_batches=args.max_batches)
        if isinstance(result, dict):
            print(json.dumps(result, indent=2))
            return SAFE_STOP_EXIT
        result = {"status": "completed", "artifact": str(result)}
    elif args.stage == "stage3":
        from prevalence_guided_rag.stages.stage3_accept import check_hidden_states
        result = check_hidden_states((args.input or [config["extraction"]["output"]])[0], config, audit=args.audit,
                                     require_full=args.limit is None and config["dataset"].get("limit") is None and args.shard_index is None)
    elif args.stage == "merge":
        from prevalence_guided_rag.sharding import merge_shards
        if not args.input or not args.output:
            raise ValueError("merge requires --input SHARD... --output NEW_HDF5")
        result = merge_shards(args.input, args.output, config)
    else:
        from prevalence_guided_rag.stages.stage4_probe import run_probes
        from prevalence_guided_rag.probe_checkpoints import ProbeStop
        stop = ProbeStop()
        with stop.signals():
            result = run_probes(config, artifact=(args.input or [None])[0], output=args.output,
                                resume=args.resume, max_layers=args.max_layers, stop=stop,
                                evaluate_test=args.evaluate_test, provenance=config.get("probe_source"))
        print(json.dumps(result, indent=2))
        return 0 if result["status"] in ("completed", "selection_frozen", "preflight_completed") else 75
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
