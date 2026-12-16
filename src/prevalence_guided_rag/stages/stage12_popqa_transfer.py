"""Plan 2 transfer: apply frozen paper-trained P and R probes, unchanged, to PopQA prompt states.

Before any PopQA read, each restored probe must reproduce its recorded paper test metric on the
accepted paper HDF5. Main results are fixed in advance (P Ridge, R L2 logistic); all other frozen
probes are reported as an appendix and never used to choose a "best transferring" method.
"""
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import spearmanr

from ..artifacts import output_path, write_json
from ..pr_report import auprc, auroc, bootstrap
from .probing.checkpoints import CorruptProbeCheckpoint, digest, load_record, read_json
from .probing.evaluation import metrics as regression_metrics
from .probing.records import candidate_directory

PROTOCOL = "popqa_transfer_v1"
MAIN = {"p": "ridge", "r": "logistic_l2"}


def p_predictor(estimator, run):
    """Return (layer, predict) for a frozen Step 5-7 or Step 9 P probe."""
    run = Path(run)
    if estimator in ("ridge", "ols"):
        from .probing.engine import predict_saved_probe
        layer = read_json(run / "probes/selection.json")["selected_layer"]
        path = run / f"probes/layer_{layer}.npz"
        return layer, lambda X: predict_saved_probe(path, X)
    if estimator == "mlp":
        from .probing.estimators import mlp
        selection = read_json(run / "probes/selection.json")
        models = []
        for item in selection["selected_parameters"]:
            directory = candidate_directory(run / "probes", selection["selected_layer"], selection["selected_candidate_id"], item["seed"])
            if digest(directory / item["best_file"]) != item["best_sha256"]:
                raise CorruptProbeCheckpoint("Frozen P MLP parameters changed")
            models.append(mlp.load_best(directory / item["best_file"], item["binding"]))
        return selection["selected_layer"], lambda X: np.mean([m.predict(X) for m in models], axis=0)
    if estimator == "xgboost":
        return grid_predictor(run, "prevalence", "regression", "xgboost")
    raise ValueError(f"Unknown P estimator: {estimator}")


def grid_predictor(run, target, task, estimator):
    from .probing.grid import restore
    output = Path(run) / "grid"
    selection = read_json(output / "selection.json")
    if read_json(output / "summary.json")["status"] != "completed":
        raise ValueError("Grid run has no completed frozen test evaluation")
    chosen = selection["selections"][target]
    models = []
    for seed in chosen["seeds"]:
        directory = output / "fits" / target / f"layer_{chosen['selected_layer']}" / chosen["selected_candidate"] / f"seed_{seed}"
        record = load_record(directory / "complete.json", selection["identity_sha256"])
        if record is None:
            raise CorruptProbeCheckpoint("Selected grid fit is missing")
        models.append(restore(task, estimator, directory, record))
    return chosen["selected_layer"], lambda X: np.mean([m(X) for m in models], axis=0)


def paper_check(h5, layer, predict, kind, expected, y, index):
    X = np.asarray(h5["hidden_states"][index, list(h5["layer_indices"][:]).index(layer), :], np.float64)
    score = predict(X)
    value = regression_metrics(y, score)["r2"] if kind == "r2" else auroc(y, score)
    if not np.isclose(value, expected, rtol=1e-6, atol=1e-6):
        raise ValueError(f"Restored probe does not reproduce its paper test {kind}: {value} vs {expected}")
    return float(value)


def read_tsv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source, delimiter="\t"))


def popqa_layers(h5, layers, block=512):
    """One sequential pass over the (1 x 64 x 5120)-chunked store, keeping only the needed layers."""
    layers = sorted(set(layers))
    n = h5["hidden_states"].shape[0]
    out = {l: np.empty((n, h5["hidden_states"].shape[2]), np.float64) for l in layers}
    for start in range(0, n, block):
        part = h5["hidden_states"][start:start + block]
        for l in layers:
            out[l][start:start + len(part)] = part[:, l, :]
    return out


def within_relation_spearman(score, log_pop, props, minimum=20):
    """Size-weighted mean Spearman over relations with > minimum rows; relations where the score is
    constant (a saturated probe) are skipped and counted, since Spearman is undefined there."""
    groups = [p for p in sorted(set(props)) if (props == p).sum() > minimum]
    within = [(spearmanr(score[props == p], log_pop[props == p]).statistic, int((props == p).sum())) for p in groups
              if np.ptp(score[props == p]) > 0 and np.ptp(log_pop[props == p]) > 0]
    value = float(sum(v * n for v, n in within) / sum(n for _, n in within)) if within else None
    return value, len(groups) - len(within)


def run_transfer(config):
    s = config["popqa_transfer"]
    if s.get("protocol") != PROTOCOL:
        raise ValueError(f"popqa_transfer protocol must be {PROTOCOL}")
    out = output_path(s["output"])
    out.mkdir(parents=True, exist_ok=True)
    if (out / "transfer_summary.json").exists():
        raise ValueError("Transfer was already evaluated for this run")
    popqa_dir = Path(s["popqa_run"]) / "popqa"
    if read_json(popqa_dir / "progress.json").get("status") != "completed":
        raise ValueError("PopQA states/answers are not completed")
    scored = read_tsv(popqa_dir / "scored_popqa.tsv.gz")
    main_label = read_json(s["paper_scored_summary"])["label_rule"]["main_label"]
    probes = []
    with h5py.File(config["extraction"]["output"], "r") as paper:
        split = paper["split"].asstr()[:]
        test = np.flatnonzero(split == "test")
        y_p = paper["prevalence_target"][:][test]
        for est, run in s["p_probes"].items():
            layer, predict = p_predictor(est, run)
            if est in ("ridge", "ols"):
                expected, check = read_json(Path(run) / "probes/summary.json")["selected_layer_metrics"]["test_r2"], "exact"
                got = paper_check(paper, layer, predict, "r2", expected, y_p, test)
            else:
                expected = (read_json(Path(run) / "probes/summary.json")["aggregate_metrics"]["test"]["r2"]["mean"] if est == "mlp"
                            else read_json(Path(run) / "grid/summary.json")["targets"]["prevalence"]["test"]["r2"]["mean"])
                check = "seed-mean R2 recorded; seed-ensemble prediction checked within 0.02"
                got = regression_metrics(y_p, predict(np.asarray(paper["hidden_states"][test, layer, :], np.float64)))["r2"]
                if abs(got - expected) > 0.02:
                    raise ValueError(f"Restored P {est} far from its recorded paper test R2")
            probes.append({"kind": "p", "estimator": est, "layer": layer, "predict": predict, "paper_test": got, "check": check,
                           "main": est == MAIN["p"]})
        for est, run in s["r_probes"].items():
            summary = read_json(Path(run) / "grid/summary.json")
            for label in summary["targets"]:
                layer, predict = grid_predictor(run, label, "classification", est)
                predictions = {r["paper_id"]: float(r["y"]) for r in csv.DictReader(open(summary["targets"][label]["predictions_csv"], encoding="utf-8"))}
                ids = paper["sample_ids"].asstr()[:]
                y_r = np.array([predictions[ids[i]] for i in test])
                got = auroc(y_r, predict(np.asarray(paper["hidden_states"][test, layer, :], np.float64)))
                expected = summary["targets"][label]["test"]["auroc"]["mean"]
                tolerance = 1e-6 if est.startswith("logistic") else 0.02
                if abs(got - expected) > tolerance:
                    raise ValueError(f"Restored R probe does not reproduce paper test AUROC: {est} {label}")
                probes.append({"kind": "r", "estimator": est, "label": label, "layer": layer, "predict": predict,
                               "paper_test": got, "check": "exact" if tolerance < 1e-3 else "seed-ensemble, loose",
                               "main": est == MAIN["r"] and label == main_label})
    with h5py.File(popqa_dir / "popqa_states.h5", "r") as h5:
        ids = h5["ids"].asstr()[:].tolist()
        if ids != [r["id"] for r in scored] or set(h5["status"].asstr()[:]) != {"success"}:
            raise ValueError("PopQA states and scores are not aligned")
        if list(h5["layer_indices"][:]) != list(range(h5["hidden_states"].shape[1])):
            raise ValueError("Unexpected PopQA layer indexing")
        cache = popqa_layers(h5, [probe["layer"] for probe in probes])
        for probe in probes:
            probe["popqa"] = probe["predict"](cache[probe["layer"]])
    correct = np.array([int(r["correct"]) for r in scored])
    log_pop = np.log1p(np.array([float(r["s_pop"]) for r in scored]))
    props = np.array([r["prop"] for r in scored])
    edges = np.quantile(log_pop, np.linspace(0, 1, 11))
    decile = np.clip(np.searchsorted(edges, log_pop, side="right") - 1, 0, 9)
    results = []
    for probe in probes:
        score = probe["popqa"]
        row = {k: probe[k] for k in ("kind", "estimator", "layer", "paper_test", "check", "main")}
        if probe["kind"] == "r":
            row["label"] = probe["label"]
        rho = spearmanr(score, log_pop).statistic
        rng = np.random.default_rng(0)
        boot = [spearmanr(score[i], log_pop[i]).statistic for i in (rng.integers(0, len(score), len(score)) for _ in range(1000))]
        row["spearman_vs_log_s_pop"] = {"value": float(rho), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
        row["spearman_within_relation_weighted"], row["relations_skipped_constant"] = within_relation_spearman(score, log_pop, props)
        row["auroc_vs_correct"] = auroc(correct, score)
        row["auprc_vs_correct"] = auprc(correct, score)
        row["bootstrap_vs_popularity"] = bootstrap(correct, score, log_pop)
        row["within_popularity_decile_auroc"] = [auroc(correct[decile == k], score[decile == k]) for k in range(10)]
        results.append(row)
    baseline = {"auroc_log_s_pop": auroc(correct, log_pop), "auprc_log_s_pop": auprc(correct, log_pop),
                "accuracy": float(correct.mean()), "n": int(len(correct))}
    columns = {"id": ids, "prop": props.tolist(), "s_pop": [r["s_pop"] for r in scored], "correct": correct.tolist()}
    for probe in probes:
        name = f"{probe['kind']}_{probe['estimator']}" + (f"_{probe['label']}" if probe["kind"] == "r" else "")
        columns[name] = probe["popqa"].tolist()
    with (out / "predictions_popqa.csv").open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(list(columns))
        writer.writerows(zip(*columns.values()))
    summary = {"status": "completed", "protocol": PROTOCOL, "main_fixed_in_advance": {"p": MAIN["p"], "r": MAIN["r"], "r_label": main_label},
               "popularity_baseline": baseline, "probes": results, "predictions_csv": str(out / "predictions_popqa.csv"),
               "predictions_sha256": digest(out / "predictions_popqa.csv"),
               "note": "P is compared with log1p(s_pop) by rank only (different scale from citations); appendix rows are not used for selection"}
    write_json(out / "transfer_summary.json", summary)
    return summary
