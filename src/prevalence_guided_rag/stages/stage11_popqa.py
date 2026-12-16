"""Plan 2: PopQA prompt states (forward only, all layers) and greedy answers, then CPU scoring.

Extraction uses the Stage 2 forward-only function at the last prompt token (no generate), then a
separate greedy generate call produces the answer; both share one model load. States go to an
own HDF5 (float16), answers to answers.jsonl (written after the state row, so an answer row
means both are complete). A rerun skips finished IDs.
"""
import csv
import gzip
import hashlib
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from ..artifacts import output_path, write_json
from ..popqa import is_correct, load_popqa
from .stage8_generate import finish, read_done, stop_token_ids

PROTOCOL = "popqa_states_answers_v1"
KEYS = {"protocol", "data", "data_sha256", "revision", "max_new_tokens", "max_prompt_tokens", "storage_dtype", "output", "limit"}


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize(settings):
    if not isinstance(settings, dict) or set(settings) != KEYS or settings["protocol"] != PROTOCOL:
        raise ValueError(f"popqa settings need exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    if sha256(settings["data"]) != settings["data_sha256"]:
        raise ValueError("PopQA data file differs from the pinned SHA256")
    if type(settings["max_new_tokens"]) is not int or not 1 <= settings["max_new_tokens"] <= 256:
        raise ValueError("Invalid max_new_tokens")
    if settings["storage_dtype"] not in {"float16", "float32"}:
        raise ValueError("Unsupported storage dtype")
    return settings


def open_store(path, rows, n_layers, dim, dtype):
    ids = [r["id"] for r in rows]
    if path.exists():
        h5 = h5py.File(path, "r+")
        if h5["ids"].asstr()[:].tolist() != ids or h5["hidden_states"].shape != (len(ids), n_layers, dim):
            h5.close()
            raise ValueError("Existing PopQA state store does not match this run")
        return h5
    h5 = h5py.File(path, "w")
    h5.create_dataset("ids", data=np.array(ids, dtype=object), dtype=h5py.string_dtype())
    h5.create_dataset("hidden_states", (len(ids), n_layers, dim), dtype=dtype, chunks=(1, n_layers, dim))
    h5.create_dataset("status", data=np.array(["pending"] * len(ids), dtype=object), dtype=h5py.string_dtype())
    h5.create_dataset("prompt_lengths", (len(ids),), dtype="i8", fillvalue=-1)
    h5.create_dataset("layer_indices", data=np.arange(n_layers))
    return h5


def run_popqa(config, stop, model=None, tokenizer=None, provenance=None):
    import torch
    from ..hidden_states import extract_last_prompt_states
    from ..prompts import popqa_prompt_fingerprint, popqa_token_ids
    settings = normalize(config["popqa"])
    reference = json.loads(Path(config["extraction"]["output"]).with_suffix(".manifest.json").read_text(encoding="utf-8"))
    out = output_path(settings["output"])
    out.mkdir(parents=True, exist_ok=True)
    rows = load_popqa(settings["data"], settings["limit"])
    answers_path, progress_path = out / "answers.jsonl", out / "progress.json"
    done = read_done(answers_path, key="id")
    started = time.monotonic()
    report = {"protocol": PROTOCOL, "status": "running", "phase": "loading", "total": len(rows), "done": len(done),
              "skipped_existing": len(done), "new": 0, "slurm_job_id": os.environ.get("SLURM_JOB_ID")}

    def progress(**extra):
        rate = report["new"] / (time.monotonic() - loop_started) if report["new"] else None
        report.update(extra, wall_seconds=time.monotonic() - started, samples_per_second=rate,
                      eta_seconds=(report["total"] - report["done"]) / rate if rate else None,
                      updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(progress_path, report)

    loop_started = time.monotonic()
    progress()
    pending = [i for i, r in enumerate(rows) if r["id"] not in done]
    if not pending:
        progress(status="completed", phase="done")
        return report
    if model is None:
        from ..models import load_model
        t0 = time.monotonic()
        model, tokenizer, provenance = load_model(config["model"])
        report["load_seconds"] = time.monotonic() - t0
    if provenance["revision_resolved"] != reference["model"]["revision_resolved"]:
        raise ValueError("PopQA must use the same model revision as the paper representations")
    layers = list(range(provenance["n_blocks"]))
    if layers != reference["layer_indices"]:
        raise ValueError("Layer indexing differs from the paper representations")
    report.update(prompt_fingerprint=popqa_prompt_fingerprint(tokenizer), layers=len(layers),
                  model={k: provenance[k] for k in ("model", "revision_resolved", "dtype", "attention_backend")})
    stops = stop_token_ids(tokenizer, model)
    device = model.get_input_embeddings().weight.device
    store = open_store(out / "popqa_states.h5", rows, len(layers), provenance["hidden_dim"], settings["storage_dtype"])
    loop_started = time.monotonic()
    try:
        with answers_path.open("a", encoding="utf-8") as sink:
            for i in pending:
                if stop.requested:
                    progress(status="safe_stopped", phase="stopped")
                    return report
                row = rows[i]
                ids = popqa_token_ids(tokenizer, row["question"])
                if len(ids) > settings["max_prompt_tokens"]:
                    raise ValueError(f"Prompt too long, no truncation: {row['id']}")
                input_ids = torch.tensor([ids], dtype=torch.long, device=device)
                mask = torch.ones_like(input_ids)
                states, positions = extract_last_prompt_states(model, input_ids, mask, layers)
                stored = states[0].astype(settings["storage_dtype"])
                if not np.isfinite(stored).all():
                    raise ValueError(f"Nonfinite PopQA state: {row['id']}")
                store["hidden_states"][i] = stored
                store["prompt_lengths"][i] = len(ids)
                store["status"][i] = "success"
                store.flush()
                with torch.inference_mode():
                    result = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=settings["max_new_tokens"],
                                            do_sample=False, temperature=None, top_p=None, top_k=None, num_beams=1,
                                            pad_token_id=tokenizer.pad_token_id)
                new = result[0, len(ids):].tolist()
                n_new, reason = finish(new, stops)
                sink.write(json.dumps({"id": row["id"], "generated_text": tokenizer.decode(new[:n_new], skip_special_tokens=True),
                                       "n_new_tokens": n_new, "finish_reason": reason, "prompt_tokens": len(ids),
                                       "last_prompt_index": int(positions[0])}, ensure_ascii=False) + "\n")
                sink.flush()
                os.fsync(sink.fileno())
                report["done"] += 1
                report["new"] += 1
                report.setdefault("finish_reasons", {}).setdefault(reason, 0)
                report["finish_reasons"][reason] += 1
                if report["new"] % 20 == 0 or report["done"] == report["total"]:
                    if torch.cuda.is_available():
                        report["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                    progress(phase="generating")
                    print(json.dumps({"popqa": report["done"], "total": report["total"]}), flush=True)
    finally:
        store.close()
    done = read_done(answers_path, key="id")
    with h5py.File(out / "popqa_states.h5", "r") as h5:
        complete = set(h5["ids"].asstr()[:][h5["status"].asstr()[:] == "success"])
    if sorted(done) != sorted(r["id"] for r in rows) or not set(done) <= complete:
        raise ValueError("PopQA answers/states coverage mismatch")
    progress(status="completed", phase="done")
    return report


def score_popqa(config):
    settings = normalize(config["popqa"])
    out = output_path(settings["output"])
    rows = load_popqa(settings["data"], settings["limit"])
    progress = json.loads((out / "progress.json").read_text(encoding="utf-8"))
    if progress.get("status") != "completed":
        raise ValueError("PopQA generation is not completed")
    answers = read_done(out / "answers.jsonl", key="id")
    scored = []
    for r in rows:
        a = answers[r["id"]]
        correct, alias = is_correct(a["generated_text"], r["answers"])
        strict, _ = is_correct(a["generated_text"], r["answers"], word_boundary=True)
        scored.append({"id": r["id"], "prop": r["prop"], "subj": r["subj"], "s_pop": r["s_pop"], "o_pop": r["o_pop"],
                       "s_pop_flag": r["s_pop_flag"], "question": r["question"], "generated_text": a["generated_text"],
                       "finish_reason": a["finish_reason"], "correct": int(correct), "matched_alias": alias or "",
                       "correct_word_boundary": int(strict)})
    path = out / "scored_popqa.tsv.gz"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(scored[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(scored)
    by_prop = defaultdict(list)
    for r in scored:
        by_prop[r["prop"]].append(r["correct"])
    pops = np.array([r["s_pop"] for r in scored if r["s_pop"]], float)
    edges = np.quantile(pops, np.linspace(0, 1, 11))
    deciles = []
    for k in range(10):
        members = [r["correct"] for r in scored if r["s_pop"] and edges[k] <= r["s_pop"] <= edges[k + 1]
                   and (k == 9 or r["s_pop"] < edges[k + 1])]
        deciles.append({"decile": k + 1, "s_pop_low": float(edges[k]), "s_pop_high": float(edges[k + 1]),
                        "n": len(members), "accuracy": float(np.mean(members)) if members else None})
    questions = defaultdict(set)
    for r in scored:
        questions[r["question"]].add(r["generated_text"])
    summary = {"status": "completed", "n": len(scored), "accuracy": float(np.mean([r["correct"] for r in scored])),
               "accuracy_word_boundary": float(np.mean([r["correct_word_boundary"] for r in scored])),
               "by_prop": {k: {"n": len(v), "accuracy": float(np.mean(v))} for k, v in sorted(by_prop.items())},
               "by_s_pop_decile": deciles, "s_pop_flags": {f: sum(r["s_pop_flag"] == f for r in scored) for f in ("missing", "nonpositive")},
               "rows_sharing_question_text": len(scored) - len(questions),
               "duplicate_questions_with_differing_answers": sum(1 for v in questions.values() if len(v) > 1),
               "finish_reasons": progress.get("finish_reasons"), "scored_tsv": str(path), "scored_sha256": sha256(path),
               "answers_sha256": sha256(out / "answers.jsonl"), "data_revision": settings["revision"],
               "rule": "normalized (NFKC, lowercase, punctuation to space) substring of any possible_answers alias"}
    write_json(out / "scored_summary.json", summary)
    return summary
