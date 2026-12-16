"""Stage 8: greedy author answers from the frozen prompt, checked against the accepted prompt states.

Generation is separate from the accepted pre-generation representation: the HDF5 is read-only
here. Each answer's prefill state at the last prompt token is compared with the stored state for
a few layers, so the R labels and the frozen P features provably describe the same prompt.
Rows are appended to answers.jsonl (one per paper) and fsynced; a rerun skips finished IDs.
"""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

from ..artifacts import output_path, write_json
from ..data import load_samples
from ..prompts import prompt_token_ids, token_fingerprint

PROTOCOL = "greedy_author_answers_v1"
SAFE_STOP_EXIT = 75


def normalize(settings, manifest):
    keys = {"protocol", "max_new_tokens", "batch_size", "check_layers", "max_relative_l2", "min_cosine", "output"}
    if not isinstance(settings, dict) or set(settings) != keys or settings["protocol"] != PROTOCOL:
        raise ValueError(f"generation settings must have exactly {sorted(keys)} and protocol {PROTOCOL}")
    if type(settings["max_new_tokens"]) is not int or not 1 <= settings["max_new_tokens"] <= 512:
        raise ValueError("max_new_tokens must be an integer in [1, 512]")
    if settings["batch_size"] != 1:
        raise ValueError("Only batch_size 1 (no padding, as upstream and Stage 2) is supported")
    layers = settings["check_layers"]
    if not isinstance(layers, list) or not layers or any(l not in manifest["layer_indices"] for l in layers):
        raise ValueError("check_layers must be accepted layer indices")
    if not 0 < settings["max_relative_l2"] < 1 or not 0 < settings["min_cosine"] <= 1:
        raise ValueError("Invalid prompt-state tolerances")
    return settings


def state_difference(generated, stored):
    a, b = np.asarray(generated, np.float64), np.asarray(stored, np.float64)
    return {"max_abs": float(np.max(np.abs(a - b))),
            "relative_l2": float(np.linalg.norm(a - b) / np.linalg.norm(b)),
            "cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))}


def finish(new_ids, stop_ids):
    """Count new tokens up to and including the first stop token."""
    for i, token in enumerate(new_ids):
        if token in stop_ids:
            return i + 1, "eos"
    return len(new_ids), "length"


def read_done(path, key="sample_id"):
    done = {}
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            for number, line in enumerate(source, 1):
                if not line.endswith("\n"):
                    raise ValueError(f"Truncated last answer line {number}; move it aside before resuming")
                row = json.loads(line)
                if row[key] in done:
                    raise ValueError(f"Duplicate answer row: {row[key]}")
                done[row[key]] = row
    return done


def stop_token_ids(tokenizer, model):
    ids = set()
    for source in (getattr(model, "generation_config", None), tokenizer):
        value = getattr(source, "eos_token_id", None)
        ids.update(value if isinstance(value, (list, tuple)) else [] if value is None else [value])
    if not ids:
        raise ValueError("No end-of-sequence token is known")
    return sorted(int(i) for i in ids)


def run_generation(config, stop, model=None, tokenizer=None, provenance=None):
    import torch
    started = time.monotonic()
    artifact = Path(config["extraction"]["output"])
    manifest = json.loads(artifact.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    settings = normalize(config.get("generation"), manifest)
    out = output_path(settings["output"])
    out.mkdir(parents=True, exist_ok=True)
    answers, progress_path = out / "answers.jsonl", out / "progress.json"
    samples = load_samples(config["dataset"]["path"], config["dataset"].get("limit"))
    rows = {r["sample_id"]: r for r in manifest["plan"]["prompts"]["rows"]}
    split_of = {pid: name for name, ids in manifest["splits"].items() for pid in ids}
    if any(s.sample_id not in rows for s in samples):
        raise ValueError("Sample missing from the accepted prompt plan")
    done = read_done(answers)
    pending = [s for s in samples if s.sample_id not in done]
    report = {"protocol": PROTOCOL, "settings": settings, "status": "running", "total": len(samples),
              "done": len(done), "skipped_existing": len(done), "new": 0, "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "max_relative_l2": max((r["max_relative_l2"] for r in done.values()), default=None),
              "min_cosine": min((r["min_cosine"] for r in done.values()), default=None)}

    def progress(**extra):
        elapsed = time.monotonic() - generate_started if report["new"] else None
        rate = report["new"] / elapsed if elapsed else None
        report.update(extra, wall_seconds=time.monotonic() - started, samples_per_second=rate,
                      eta_seconds=(report["total"] - report["done"]) / rate if rate else None,
                      updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(progress_path, report)

    progress(phase="loading")
    if not pending:
        progress(status="completed", phase="done")
        return report
    if model is None:
        from ..models import load_model
        loaded = time.monotonic()
        model, tokenizer, provenance = load_model(config["model"])
        report["load_seconds"] = time.monotonic() - loaded
    if [provenance["revision_resolved"], provenance["n_blocks"], provenance["hidden_dim"]] != [
            manifest["model"]["revision_resolved"], len(manifest["layer_indices"]), manifest["hidden_dim"]]:
        raise ValueError("Loaded model differs from the accepted representation model")
    report["model"] = {k: provenance[k] for k in ("model", "revision_resolved", "dtype", "attention_backend")}
    stops = stop_token_ids(tokenizer, model)
    device = model.get_input_embeddings().weight.device
    positions = [manifest["layer_indices"].index(l) for l in settings["check_layers"]]
    generate_started = time.monotonic()
    with h5py.File(artifact, "r") as h5, answers.open("a", encoding="utf-8") as sink:
        index_of = {pid: i for i, pid in enumerate(h5["sample_ids"].asstr()[:])}
        for sample in pending:
            if stop.requested:
                progress(status="safe_stopped", phase="stopped")
                return report
            ids = prompt_token_ids(tokenizer, sample)
            frozen = rows[sample.sample_id]
            if token_fingerprint(ids) != frozen["sha256"] or len(ids) != frozen["length"]:
                raise RuntimeError(f"Prompt token identity changed: {sample.sample_id}")
            input_ids = torch.tensor([ids], dtype=torch.long, device=device)
            t0 = time.monotonic()
            with torch.inference_mode():
                result = model.generate(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                                        max_new_tokens=settings["max_new_tokens"], do_sample=False,
                                        temperature=None, top_p=None, top_k=None, num_beams=1,
                                        pad_token_id=tokenizer.pad_token_id, output_hidden_states=True,
                                        return_dict_in_generate=True)
            seconds = time.monotonic() - t0
            new = result.sequences[0, len(ids):].tolist()
            n_new, reason = finish(new, stops)
            prefill = result.hidden_states[0]
            stored = h5["hidden_states"][index_of[sample.sample_id], sorted(positions), :]
            by_position = dict(zip(sorted(positions), stored))
            check = {str(layer): state_difference(prefill[layer + 1][0, -1].float().cpu().numpy(), by_position[p])
                     for layer, p in zip(settings["check_layers"], positions)}
            row = {"sample_id": sample.sample_id, "split": split_of[sample.sample_id],
                   "generated_text": tokenizer.decode(new[:n_new], skip_special_tokens=True),
                   "new_token_ids": new[:n_new], "n_new_tokens": n_new, "finish_reason": reason,
                   "prompt_tokens": len(ids), "prompt_token_sha256": frozen["sha256"], "seconds": seconds,
                   "state_check": check, "max_relative_l2": max(c["relative_l2"] for c in check.values()),
                   "min_cosine": min(c["cosine"] for c in check.values())}
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            sink.flush()
            os.fsync(sink.fileno())
            del result, prefill
            report["done"] += 1
            report["new"] += 1
            report["max_relative_l2"] = max(report["max_relative_l2"] or 0.0, row["max_relative_l2"])
            report["min_cosine"] = min(report["min_cosine"] if report["min_cosine"] is not None else 1.0, row["min_cosine"])
            report.setdefault("finish_reasons", {}).setdefault(reason, 0)
            report["finish_reasons"][reason] += 1
            if row["max_relative_l2"] > settings["max_relative_l2"] or row["min_cosine"] < settings["min_cosine"]:
                progress(status="failed", phase="state_check", failed_sample=sample.sample_id)
                raise RuntimeError(f"Prompt state differs from the accepted HDF5: {sample.sample_id} {check}")
            if report["new"] % 10 == 0 or report["done"] == report["total"]:
                if torch.cuda.is_available():
                    report["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
                progress(phase="generating", last_sample=sample.sample_id)
                print(json.dumps({"generated": report["done"], "total": report["total"],
                                  "samples_per_second": report["samples_per_second"]}), flush=True)
    verify_answers(answers, samples)
    progress(status="completed", phase="done")
    return report


def verify_answers(path, samples):
    done = read_done(path)
    expected = [s.sample_id for s in samples]
    if sorted(done) != sorted(expected):
        raise ValueError(f"Answer coverage mismatch: {len(done)} rows for {len(expected)} samples")
    return done
