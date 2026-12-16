"""Plan 2 Part 2: self-assessment T on PopQA (A: asked directly; B: frozen paper T probe transferred).

A runs one forward per (question, variant) as in stage13, on the pinned PopQA file; the CPU table
joins T with Part 1's scored_popqa.tsv.gz. A's evaluation compares T_main with correctness, the
s_pop baseline and the Part 1 main R-transfer score. B restores each frozen Plan 3 T probe, checks
it reproduces its paper test R2, then applies it unchanged to the Part 1 PopQA states. Part 1
modules are imported, never changed. PopQA is evaluation-only: nothing is fitted on it.
"""
import csv
import gzip
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr

from ..artifacts import output_path, write_json
from ..popqa import load_popqa
from .stage8_generate import read_done
from .stage11_popqa import sha256
from .stage13_self_assess import VARIANTS, WORDS, answer_token_ids, key, score_next_token, validity

PROTOCOL = "popqa_self_assessment_yesno_v2"  # v2: float32 answer logits (stage13)
KEYS = {"protocol", "data", "data_sha256", "revision", "variants", "max_prompt_tokens", "min_median_mass", "scored",
        "output", "limit"}
EVAL_PROTOCOL = "popqa_t_eval_v1"
EVAL_KEYS = {"protocol", "t_popqa_scores", "transfer_predictions", "output"}
TRANSFER_PROTOCOL = "popqa_t_transfer_v1"
TRANSFER_KEYS = {"protocol", "t_popqa_scores", "popqa_run", "t_probes", "output"}
MAIN_T_PROBE = "ridge"
MAIN_R_COLUMN = "r_logistic_l2_R_any"


def normalize(settings):
    if not isinstance(settings, dict) or set(settings) != KEYS or settings["protocol"] != PROTOCOL:
        raise ValueError(f"popqa_self_assess settings need exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    if settings["variants"] != VARIANTS:
        raise ValueError(f"variants must be {VARIANTS}")
    if sha256(settings["data"]) != settings["data_sha256"]:
        raise ValueError("PopQA data file differs from the pinned SHA256")
    if not 0 < settings["min_median_mass"] < 1:
        raise ValueError("min_median_mass must be in (0, 1)")
    return settings


def run_popqa_self_assess(config, stop, model=None, tokenizer=None, provenance=None):
    import torch
    from ..prompts import self_popqa_prompt_fingerprint, self_popqa_token_ids
    settings = normalize(config["popqa_self_assess"])
    reference = json.loads(Path(config["extraction"]["output"]).with_suffix(".manifest.json").read_text(encoding="utf-8"))
    out = output_path(settings["output"])
    out.mkdir(parents=True, exist_ok=True)
    rows = load_popqa(settings["data"], settings["limit"])
    answers_path, progress_path = out / "t_answers.jsonl", out / "progress.json"
    done = read_done(answers_path, key="key")
    jobs = [(r, v) for r in rows for v in settings["variants"]]
    pending = [(r, v) for r, v in jobs if key(r["id"], v) not in done]
    started = time.monotonic()
    report = {"protocol": PROTOCOL, "status": "running", "phase": "loading", "total": len(jobs), "done": len(done),
              "skipped_existing": len(done), "new": 0, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}

    def progress(**extra):
        rate = report["new"] / (time.monotonic() - loop_started) if report["new"] else None
        report.update(extra, wall_seconds=time.monotonic() - started, samples_per_second=rate,
                      eta_seconds=(report["total"] - report["done"]) / rate if rate else None,
                      updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(progress_path, report)

    loop_started = time.monotonic()
    progress()
    if pending:
        if model is None:
            from ..models import load_model
            t0 = time.monotonic()
            model, tokenizer, provenance = load_model(config["model"])
            report["load_seconds"] = time.monotonic() - t0
        if provenance["revision_resolved"] != reference["model"]["revision_resolved"]:
            raise ValueError("PopQA self-assessment must use the same model revision as the paper representations")
        tokens = answer_token_ids(tokenizer)
        yes_ids, no_ids = [tokens[w] for w in WORDS["yes"]], [tokens[w] for w in WORDS["no"]]
        report.update(prompt_fingerprint=self_popqa_prompt_fingerprint(tokenizer), answer_token_ids=tokens,
                      model={k: provenance[k] for k in ("model", "revision_resolved", "dtype", "attention_backend")})
        device = model.get_input_embeddings().weight.device
        loop_started = time.monotonic()
        with answers_path.open("a", encoding="utf-8") as sink:
            for row, variant in pending:
                if stop.requested:
                    progress(status="safe_stopped", phase="stopped")
                    return report
                ids = self_popqa_token_ids(tokenizer, row["question"], variant)
                if len(ids) > settings["max_prompt_tokens"]:
                    raise ValueError(f"Prompt too long, no truncation: {row['id']}")
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                scores = score_next_token(model, input_ids, yes_ids, no_ids)
                sink.write(json.dumps({"key": key(row["id"], variant), "id": row["id"], "variant": variant, **scores,
                                       "top_token": tokenizer.decode([scores["top_token_id"]]), "prompt_tokens": len(ids)},
                                      ensure_ascii=False) + "\n")
                report["max_answer_logit_diff"] = max(report.get("max_answer_logit_diff", 0.0), scores["answer_logit_max_abs_diff"])
                sink.flush()
                os.fsync(sink.fileno())
                report["done"] += 1
                report["new"] += 1
                if report["new"] % 30 == 0 or report["done"] == report["total"]:
                    if torch.cuda.is_available():
                        report["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                    progress(phase="scoring")
                    print(json.dumps({"popqa_self_assess": report["done"], "total": report["total"]}), flush=True)
    done = read_done(answers_path, key="key")
    if sorted(done) != sorted(key(r["id"], v) for r, v in jobs):
        raise ValueError("PopQA self-assessment coverage mismatch")
    report["validity"] = validity(done.values(), settings["variants"])
    if report["validity"]["main"]["median_mass"] < settings["min_median_mass"]:
        progress(status="failed", phase="validity_gate")
        raise RuntimeError(f"Median Yes/No mass on the main prompt is below {settings['min_median_mass']}: {report['validity']['main']}")
    progress(status="completed", phase="done")
    return report


def read_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def deciles(values):
    edges = np.quantile(values, np.linspace(0, 1, 11))
    return np.clip(np.searchsorted(edges, values, side="right") - 1, 0, 9)


def build_t_popqa_table(config):
    settings = normalize(config["popqa_self_assess"])
    out = output_path(settings["output"])
    if json.loads((out / "progress.json").read_text(encoding="utf-8")).get("status") != "completed":
        raise ValueError("PopQA self-assessment run is not completed")
    rows = load_popqa(settings["data"], settings["limit"])
    answers = read_done(out / "t_answers.jsonl", key="key")
    scored = {r["id"]: r for r in read_tsv(settings["scored"])}
    variants = settings["variants"]
    table = []
    for r in rows:
        s = scored[r["id"]]
        row = {"id": r["id"], "prop": s["prop"], "s_pop": s["s_pop"], "correct": int(s["correct"])}
        for v in variants:
            a = answers[key(r["id"], v)]
            row.update({f"T_{v}": a["T"], f"logit_T_{v}": a["logit_T"], f"mass_{v}": a["yes_no_mass"], f"top_{v}": a["top_token"]})
        table.append(row)
    path = out / "t_popqa_scores.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(table[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(table)
    t = {v: np.array([r[f"T_{v}"] for r in table]) for v in variants}
    by_prop = defaultdict(list)
    for r in table:
        by_prop[r["prop"]].append(r["T_main"])
    summary = {"status": "completed", "protocol": PROTOCOL, "n": len(table), "t_popqa_scores_tsv": str(path),
               "t_popqa_scores_sha256": sha256(path), "answers_sha256": sha256(out / "t_answers.jsonl"),
               "scored": settings["scored"], "scored_sha256": sha256(settings["scored"]),
               "validity": validity(answers.values(), variants),
               "spearman_between_variants": {f"{a}~{b}": float(spearmanr(t[a], t[b]).statistic)
                                             for i, a in enumerate(variants) for b in variants[i + 1:]},
               "mean_T_main_by_prop": {p: float(np.mean(v)) for p, v in sorted(by_prop.items())},
               "note": "T_main is the main self-assessment score; para1/para2 are sensitivity only"}
    write_json(out / "t_popqa_summary.json", summary)
    return summary


def _scores(path, ids, columns):
    with open(path, encoding="utf-8", newline="") as source:
        rows = {r["id"]: r for r in csv.DictReader(source)}
    if sorted(rows) != sorted(ids):
        raise ValueError(f"{path} does not cover the PopQA ids")
    return {c: np.array([float(rows[i][c]) for i in ids]) for c in columns}


def _within(y, s, groups, minimum=20):
    from ..pr_report import auroc
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[str(g)] = {"n": int(m.sum()), "positives": int(y[m].sum()),
                       "auroc": auroc(y[m], s[m]) if m.sum() >= minimum and 0 < y[m].sum() < m.sum() else None}
    return out


def run_popqa_t_eval(config):
    """A: T_main as a direct predictor of PopQA correctness (all rows; nothing fitted)."""
    from ..pr_report import auprc, auroc, write_csv
    from .stage14_t_eval import calibration, paired
    s = config["popqa_t_eval"]
    if not isinstance(s, dict) or set(s) != EVAL_KEYS or s["protocol"] != EVAL_PROTOCOL:
        raise ValueError(f"popqa_t_eval needs exactly {sorted(EVAL_KEYS)} and protocol {EVAL_PROTOCOL}")
    out = Path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "popqa_t_eval_summary.json").exists():
        raise ValueError("PopQA T evaluation was already run for this output")
    rows = read_tsv(s["t_popqa_scores"])
    ids = [r["id"] for r in rows]
    y = np.array([int(r["correct"]) for r in rows])
    log_pop = np.log1p(np.array([float(r["s_pop"]) for r in rows]))
    props, dec = np.array([r["prop"] for r in rows]), deciles(log_pop)
    variants = [k[2:] for k in rows[0] if k.startswith("T_")]
    T = {v: np.array([float(r[f"T_{v}"]) for r in rows]) for v in variants}
    r_main = _scores(s["transfer_predictions"], ids, [MAIN_R_COLUMN])[MAIN_R_COLUMN]
    t = T["main"]
    ece, calib = calibration(y, t)
    result = {"status": "completed", "protocol": EVAL_PROTOCOL, "n": len(rows), "accuracy": float(y.mean()),
              "main": {"T": "T_main", "label": "correct", "r_transfer": MAIN_R_COLUMN},
              "inputs": {"t_popqa_scores_sha256": sha256(s["t_popqa_scores"]), "transfer_predictions_sha256": sha256(s["transfer_predictions"])},
              "T_main": {"auroc": auroc(y, t), "auprc": auprc(y, t), "ece": ece,
                         "spearman_vs_log_s_pop": float(spearmanr(t, log_pop).statistic),
                         "bootstrap_vs_log_s_pop": paired(y, t, log_pop)},
              "s_pop_only": {"auroc": auroc(y, log_pop), "auprc": auprc(y, log_pop)},
              "r_transfer_main": {"auroc": auroc(y, r_main), "auprc": auprc(y, r_main), "bootstrap_vs_T_main": paired(y, r_main, t)},
              "within_relation": {"T_main": _within(y, t, props), "r_transfer_main": _within(y, r_main, props)},
              "within_s_pop_decile": {"T_main": _within(y, t, dec + 1), "r_transfer_main": _within(y, r_main, dec + 1)},
              "calibration": calib,
              "variant_sensitivity": [{"variant": v, "auroc": auroc(y, T[v]), "auprc": auprc(y, T[v]), "main": v == "main"}
                                      for v in variants]}
    write_csv(out / "calibration_T_main.csv", calib)
    write_csv(out / "variant_sensitivity.csv", result["variant_sensitivity"])
    write_csv(out / "within_groups.csv", [{"grouping": g, "score": name, "group": k, **v}
                                          for g in ("within_relation", "within_s_pop_decile")
                                          for name, groups in result[g].items() for k, v in groups.items()])
    (out / "popqa_t_eval_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def run_popqa_t_transfer(config):
    """B: frozen paper T probes applied unchanged to the Part 1 PopQA states, after a paper test check."""
    from ..pr_report import auprc, auroc
    from .probing.checkpoints import read_json
    from .probing.evaluation import metrics as regression_metrics
    from .stage12_popqa_transfer import grid_predictor, popqa_layers
    from .stage14_t_eval import paired
    s = config["popqa_t_transfer"]
    if not isinstance(s, dict) or set(s) != TRANSFER_KEYS or s["protocol"] != TRANSFER_PROTOCOL:
        raise ValueError(f"popqa_t_transfer needs exactly {sorted(TRANSFER_KEYS)} and protocol {TRANSFER_PROTOCOL}")
    out = Path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "popqa_t_transfer_summary.json").exists():
        raise ValueError("PopQA T transfer was already run for this output")
    probes = []
    with h5py.File(config["extraction"]["output"], "r") as paper:
        test = np.flatnonzero(paper["split"].asstr()[:] == "test")
        ids = paper["sample_ids"].asstr()[:]
        for est, run in s["t_probes"].items():
            summary = read_json(Path(run) / "grid/summary.json")
            target = summary["targets"]["T"]
            layer, predict = grid_predictor(run, "T", "regression", est)
            with open(target["predictions_csv"], encoding="utf-8", newline="") as source:
                y_of = {r["paper_id"]: float(r["y"]) for r in csv.DictReader(source)}
            y = np.array([y_of[ids[i]] for i in test])
            got = regression_metrics(y, predict(np.asarray(paper["hidden_states"][test, layer, :], np.float64)))["r2"]
            tolerance = 1e-6 if est in ("ridge", "ols") else 0.02
            if abs(got - target["test"]["r2"]["mean"]) > tolerance:
                raise ValueError(f"Restored T probe {est} does not reproduce its paper test R2: {got} vs {target['test']['r2']['mean']}")
            probes.append({"estimator": est, "layer": layer, "predict": predict, "paper_test_r2": got, "main": est == MAIN_T_PROBE,
                           "check": "exact" if tolerance < 1e-3 else "seed-ensemble, within 0.02"})
    rows = read_tsv(s["t_popqa_scores"])
    popqa_dir = Path(s["popqa_run"]) / "popqa"
    with h5py.File(popqa_dir / "popqa_states.h5", "r") as h5:
        if h5["ids"].asstr()[:].tolist() != [r["id"] for r in rows] or set(h5["status"].asstr()[:]) != {"success"}:
            raise ValueError("PopQA states and T scores are not aligned")
        cache = popqa_layers(h5, [p["layer"] for p in probes])
    y = np.array([int(r["correct"]) for r in rows])
    logit_t = np.array([float(r["logit_T_main"]) for r in rows])
    t_main = np.array([float(r["T_main"]) for r in rows])
    log_pop = np.log1p(np.array([float(r["s_pop"]) for r in rows]))
    results, columns = [], {"id": [r["id"] for r in rows]}
    for p in probes:
        score = p["predict"](cache[p["layer"]])
        columns[f"t_{p['estimator']}"] = score.tolist()
        results.append({**{k: p[k] for k in ("estimator", "layer", "paper_test_r2", "check", "main")},
                        "spearman_vs_popqa_logit_T_main": float(spearmanr(score, logit_t).statistic),
                        "auroc_vs_correct": auroc(y, score), "auprc_vs_correct": auprc(y, score),
                        "bootstrap_vs_T_main": paired(y, score, t_main), "bootstrap_vs_log_s_pop": paired(y, score, log_pop)})
    path = out / "predictions_t_popqa.csv"
    with path.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(list(columns))
        writer.writerows(zip(*columns.values()))
    summary = {"status": "completed", "protocol": TRANSFER_PROTOCOL, "main_fixed_in_advance": MAIN_T_PROBE, "probes": results,
               "predictions_csv": str(path), "predictions_sha256": sha256(path),
               "note": "appendix rows (non-main) are not used to choose a best-transferring probe"}
    write_json(out / "popqa_t_transfer_summary.json", summary)
    return summary
