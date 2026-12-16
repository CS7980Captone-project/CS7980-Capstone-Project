"""Permutation null for the frozen R L2 logistic probe: refit on shuffled train labels many times.

One shuffle (grid.comparisons) can land far from 0.5 because the shuffled-label direction is a
random mix of train rows, which concentrates on the high-variance directions that also track
correctness. Here the selected layer and C stay fixed; only the train labels are permuted
(seed k for permutation k). Rows are appended to null.jsonl, so a rerun resumes.
"""
import json
import os
import time
from pathlib import Path

import h5py
import numpy as np

from ...artifacts import output_path, write_json
from .checkpoints import read_json
from .data import _features
from .grid import candidates, classification_metrics, load_labels, logistic

PROTOCOL = "shuffle_null_v1"
KEYS = {"protocol", "r_run", "n_permutations", "threads", "output"}


def run_shuffle_null(config, stop):
    import threadpoolctl
    s = config["shuffle_null"]
    if not isinstance(s, dict) or set(s) != KEYS or s["protocol"] != PROTOCOL:
        raise ValueError(f"shuffle_null needs exactly {sorted(KEYS)} and protocol {PROTOCOL}")
    run = Path(s["r_run"])
    grid_settings = read_json(run / "config.json")["probe_grid"]
    if grid_settings["estimator"] != "logistic_l2":
        raise ValueError("The permutation null is defined for the L2 logistic R probe")
    summary = read_json(run / "grid/summary.json")
    if summary["status"] != "completed":
        raise ValueError("R probe has no frozen test evaluation")
    selections = read_json(run / "grid/selection.json")["selections"]
    by_id = {c["id"]: c for c in candidates("logistic_l2", "classification")[0]}
    out = output_path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    rows_path, progress_path = out / "null.jsonl", out / "progress.json"
    done = set()
    if rows_path.is_file():
        for line in rows_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["target"], r["permutation"]))
    total = len(selections) * s["n_permutations"]
    report = {"protocol": PROTOCOL, "status": "running", "total": total, "done": len(done), "new": 0,
              "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    started = time.monotonic()
    with threadpoolctl.threadpool_limits(s["threads"]), h5py.File(config["extraction"]["output"], "r") as h5, \
            rows_path.open("a", encoding="utf-8") as sink:
        ids = h5["sample_ids"].asstr()[:].tolist()
        split = h5["split"].asstr()[:]
        index = {name: np.flatnonzero(split == name) for name in ("train", "validation", "test")}
        labels = load_labels(grid_settings["scored"], ids, dict(zip(ids, split)), list(selections))
        layers = h5["layer_indices"][:].tolist()
        for target, chosen in selections.items():
            todo = [k for k in range(s["n_permutations"]) if (target, k) not in done]
            if not todo:
                continue
            X = {n: np.asarray(_features(h5, index[n], layers.index(chosen["selected_layer"])), np.float64) for n in index}
            y = labels[target]
            for k in todo:
                if stop.requested:
                    report.update(status="safe_stopped")
                    write_json(progress_path, report)
                    return report
                shuffled = np.random.default_rng(k).permutation(y[index["train"]])
                model = logistic(by_id[chosen["selected_candidate"]], s["threads"]).fit(X["train"], shuffled)
                row = {"target": target, "permutation": k, "layer": chosen["selected_layer"], "candidate": chosen["selected_candidate"],
                       **{n: classification_metrics(y[index[n]], model.predict_proba(X[n])[:, 1])["auroc"] for n in ("validation", "test")}}
                sink.write(json.dumps(row) + "\n")
                sink.flush()
                os.fsync(sink.fileno())
                report["done"] += 1
                report["new"] += 1
                rate = report["new"] / (time.monotonic() - started)
                report.update(eta_seconds=(total - report["done"]) / rate, updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
                write_json(progress_path, report)
    rows = [json.loads(l) for l in rows_path.read_text(encoding="utf-8").splitlines()]
    result = {"status": "completed", "protocol": PROTOCOL, "r_run": str(run), "n_permutations": s["n_permutations"], "targets": {}}
    for target in selections:
        mine = [r for r in rows if r["target"] == target]
        if sorted(r["permutation"] for r in mine) != list(range(s["n_permutations"])):
            raise ValueError(f"Permutation coverage mismatch for {target}")
        real = summary["targets"][target]["test"]["auroc"]["mean"]
        entry = {"layer": selections[target]["selected_layer"], "candidate": selections[target]["selected_candidate"],
                 "real_test_auroc": real}
        for n in ("validation", "test"):
            v = np.array([r[n] for r in mine])
            entry[n] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)),
                        "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
        test = np.array([r["test"] for r in mine])
        entry["p_value_test"] = float((1 + (test >= real).sum()) / (len(test) + 1))
        result["targets"][target] = entry
    write_json(out / "null_summary.json", result)
    report.update(status="completed")
    write_json(progress_path, report)
    return result
