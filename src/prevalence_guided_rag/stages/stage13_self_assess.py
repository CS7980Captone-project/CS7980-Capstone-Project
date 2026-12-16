"""Plan 3: model self-assessment T, a pre-answer Yes/No question per paper and prompt variant.

One forward pass per (paper, variant), batch 1, no padding, no generation. T is read from the
next-token distribution at the last prompt position: T = p(Yes|yes) / (p(Yes|yes) + p(No|no)).
The model's BF16 logits are rounded (logit(T) came out in steps of 0.125), so the four answer
logits are recomputed in float32 from the output layer's input (the final post-norm hidden state)
and its weight rows; the Yes/No mass for the validity gate still uses the model's full-vocabulary softmax.
Rows are appended to t_answers.jsonl (fsynced); a rerun skips finished (paper, variant) keys.
The CPU table step joins T with the Step 8 labels into t_scores.tsv.gz.
"""
import csv
import gzip
import json
import math
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..artifacts import output_path, write_json
from ..data import load_samples
from .stage8_generate import read_done

PROTOCOL = "self_assessment_yesno_v2"  # v2: float32 answer logits
KEYS = {"protocol", "variants", "max_prompt_tokens", "min_median_mass", "scored", "output"}
VARIANTS = ["main", "para1", "para2"]
WORDS = {"yes": ["Yes", "yes"], "no": ["No", "no"]}
CLIP = 1e-6


def normalize(settings):
    if not isinstance(settings, dict) or set(settings) != KEYS or settings["protocol"] != PROTOCOL:
        raise ValueError(f"self_assess settings need exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    if settings["variants"] != VARIANTS:
        raise ValueError(f"variants must be {VARIANTS}")
    if not 0 < settings["min_median_mass"] < 1:
        raise ValueError("min_median_mass must be in (0, 1)")
    return settings


def answer_token_ids(tokenizer):
    """Each answer word must be exactly one token; no fallback to multi-token sums."""
    ids = {}
    for side, words in WORDS.items():
        for word in words:
            encoded = tokenizer(word, add_special_tokens=False)["input_ids"]
            if len(encoded) != 1 or encoded[0] == getattr(tokenizer, "unk_token_id", None):
                raise ValueError(f"Answer word {word!r} is not a single known token: {encoded}")
            ids[word] = encoded[0]
    if len(set(ids.values())) != len(ids):
        raise ValueError("Answer words share token IDs")
    return ids


def t_from_probs(p_yes, p_no):
    mass = p_yes + p_no
    t = p_yes / mass if mass > 0 else 0.5
    clipped = min(max(t, CLIP), 1 - CLIP)
    return t, mass, math.log(clipped / (1 - clipped))


def score_next_token(model, input_ids, yes_ids, no_ids, max_logit_diff=0.5):
    """One forward; T and logit(T) from float32 answer logits, mass and top token from the full softmax."""
    import torch
    head = model.get_output_embeddings()
    captured = {}
    # The output layer's own input is the final post-norm hidden state, whatever the model class.
    hook = head.register_forward_pre_hook(lambda module, args: captured.__setitem__("h", args[0][0, -1].detach()))
    try:
        with torch.inference_mode():
            out = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False)
    finally:
        hook.remove()
    with torch.inference_mode():
        probs = torch.softmax(out.logits[0, -1].float(), dim=-1)
        if not torch.isfinite(probs).all():
            raise ValueError("Nonfinite next-token distribution")
        answer = yes_ids + no_ids
        h = captured["h"].float()
        logits = head.weight[answer].float() @ h
        if getattr(head, "bias", None) is not None:
            logits = logits + head.bias[answer].float()
        # Guard: the recomputed logits must match the model's own (up to BF16 rounding), or the
        # hidden state is not the one the output layer reads.
        diff = float((logits - out.logits[0, -1, answer].float()).abs().max())
        if not torch.isfinite(logits).all() or diff > max_logit_diff:
            raise ValueError(f"float32 answer logits differ from the model's logits by {diff}")
        k = len(yes_ids)
        logit_t = float(torch.logsumexp(logits[:k], 0) - torch.logsumexp(logits[k:], 0))
    p_yes, p_no = float(probs[yes_ids].sum()), float(probs[no_ids].sum())
    top = int(torch.argmax(probs))
    return {"p_yes": p_yes, "p_no": p_no, "yes_no_mass": p_yes + p_no, "T": 1 / (1 + math.exp(-logit_t)), "logit_T": logit_t,
            "T_bf16": t_from_probs(p_yes, p_no)[0], "answer_logit_max_abs_diff": diff, "top_token_id": top,
            "top_is_answer": top in answer}


def key(sample_id, variant):
    return f"{sample_id}|{variant}"


def run_self_assess(config, stop, model=None, tokenizer=None, provenance=None):
    import torch
    from ..prompts import self_prompt_fingerprint, self_prompt_token_ids
    settings = normalize(config["self_assess"])
    manifest = json.loads(Path(config["extraction"]["output"]).with_suffix(".manifest.json").read_text(encoding="utf-8"))
    out = output_path(settings["output"])
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(config["dataset"]["path"], config["dataset"].get("limit"))
    split_of = {pid: name for name, ids in manifest["splits"].items() for pid in ids}
    if any(s.sample_id not in split_of for s in samples):
        raise ValueError("Sample missing from the accepted split")
    answers_path, progress_path = out / "t_answers.jsonl", out / "progress.json"
    done = read_done(answers_path, key="key")
    jobs = [(s, v) for s in samples for v in settings["variants"]]
    pending = [(s, v) for s, v in jobs if key(s.sample_id, v) not in done]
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
        if provenance["revision_resolved"] != manifest["model"]["revision_resolved"]:
            raise ValueError("Self-assessment must use the same model revision as the paper representations")
        tokens = answer_token_ids(tokenizer)
        yes_ids, no_ids = [tokens[w] for w in WORDS["yes"]], [tokens[w] for w in WORDS["no"]]
        report.update(prompt_fingerprint=self_prompt_fingerprint(tokenizer), answer_token_ids=tokens,
                      model={k: provenance[k] for k in ("model", "revision_resolved", "dtype", "attention_backend")})
        device = model.get_input_embeddings().weight.device
        loop_started = time.monotonic()
        with answers_path.open("a", encoding="utf-8") as sink:
            for sample, variant in pending:
                if stop.requested:
                    progress(status="safe_stopped", phase="stopped")
                    return report
                ids = self_prompt_token_ids(tokenizer, sample, variant)
                if len(ids) > settings["max_prompt_tokens"]:
                    raise ValueError(f"Prompt too long, no truncation: {sample.sample_id}")
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                scores = score_next_token(model, input_ids, yes_ids, no_ids)
                row = {"key": key(sample.sample_id, variant), "sample_id": sample.sample_id, "variant": variant,
                       "split": split_of[sample.sample_id], **scores, "top_token": tokenizer.decode([scores["top_token_id"]]),
                       "prompt_tokens": len(ids)}
                report["max_answer_logit_diff"] = max(report.get("max_answer_logit_diff", 0.0), scores["answer_logit_max_abs_diff"])
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
                sink.flush()
                os.fsync(sink.fileno())
                done[row["key"]] = row
                report["done"] += 1
                report["new"] += 1
                if report["new"] % 30 == 0 or report["done"] == report["total"]:
                    if torch.cuda.is_available():
                        report["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                    progress(phase="scoring")
                    print(json.dumps({"self_assess": report["done"], "total": report["total"]}), flush=True)
    done = read_done(answers_path, key="key")
    if sorted(done) != sorted(key(s.sample_id, v) for s, v in jobs):
        raise ValueError("Self-assessment coverage mismatch")
    report["validity"] = validity(done.values(), settings["variants"])
    if report["validity"]["main"]["median_mass"] < settings["min_median_mass"]:
        progress(status="failed", phase="validity_gate")
        raise RuntimeError(f"Median Yes/No mass on the main prompt is below {settings['min_median_mass']}: {report['validity']['main']}")
    progress(status="completed", phase="done")
    return report


def validity(rows, variants):
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    return {v: {"n": len(by[v]), "median_mass": float(np.median([r["yes_no_mass"] for r in by[v]])),
                "min_mass": float(min(r["yes_no_mass"] for r in by[v])),
                "share_top_not_answer": float(np.mean([not r["top_is_answer"] for r in by[v]])),
                "share_says_yes": float(np.mean([r["T"] > 0.5 for r in by[v]]))} for v in variants}


def read_scored(path):
    csv.field_size_limit(1 << 30)
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return {r["paper_id"]: r for r in csv.DictReader(source, delimiter="\t")}


def build_t_table(config):
    from scipy.stats import spearmanr
    from .stage8_score import BIN_ORDER, sha256  # needs the CPU env (matcher deps)
    settings = normalize(config["self_assess"])
    out = output_path(settings["output"])
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "completed":
        raise ValueError("Self-assessment run is not completed")
    samples = load_samples(config["dataset"]["path"], config["dataset"].get("limit"))
    answers = read_done(out / "t_answers.jsonl", key="key")
    scored = read_scored(settings["scored"])
    variants = settings["variants"]
    rows = []
    for s in samples:
        label = scored[s.sample_id]
        row = {"paper_id": s.sample_id, "split": answers[key(s.sample_id, variants[0])]["split"],
               "citation_count": s.citation_count, "citation_bin": label["citation_bin"],
               "R_any": int(label["R_any"]), "R_strict": int(label["R_strict"])}
        if row["split"] != label["split"]:
            raise ValueError(f"Split differs from the scored labels: {s.sample_id}")
        for v in variants:
            a = answers[key(s.sample_id, v)]
            row.update({f"T_{v}": a["T"], f"logit_T_{v}": a["logit_T"], f"mass_{v}": a["yes_no_mass"], f"top_{v}": a["top_token"]})
        rows.append(row)
    path = out / "t_scores.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    t = {v: np.array([r[f"T_{v}"] for r in rows]) for v in variants}
    summary = {"status": "completed", "protocol": PROTOCOL, "n_papers": len(rows), "t_scores_tsv": str(path),
               "t_scores_sha256": sha256(path), "answers_sha256": sha256(out / "t_answers.jsonl"),
               "scored": settings["scored"], "scored_sha256": sha256(settings["scored"]),
               "validity": validity(answers.values(), variants),
               "spearman_between_variants": {f"{a}~{b}": float(spearmanr(t[a], t[b]).statistic)
                                             for i, a in enumerate(variants) for b in variants[i + 1:]},
               "T_main_by_citation_bin": {b: {"n": len(m), "mean_T": float(np.mean(m)) if m else None,
                                              "share_says_yes": float(np.mean([x > 0.5 for x in m])) if m else None}
                                          for b in BIN_ORDER for m in [[r["T_main"] for r in rows if r["citation_bin"] == b]]},
               "note": "T_main is the main self-assessment score; para1/para2 are sensitivity only"}
    write_json(out / "t_summary.json", summary)
    return summary
