"""Layer x candidate x seed probe grid for P XGBoost and the R (answer-correctness) probes.

Same accepted HDF5, global split and last-prompt-token features as Steps 5-7; reuses their
artifact validation, feature reader, checkpoint records, inner split and MLP estimator.
Selection uses validation only and is frozen to selection.json; test is read only by a later,
explicit evaluate-test invocation that refits nothing.
"""
import csv
import gzip
import json
import time
from pathlib import Path

import h5py
import numpy as np
from scipy.special import expit

from ...artifacts import artifact_lock, manifest_fingerprint, output_path, validate_artifact, write_json
from .checkpoints import CorruptProbeCheckpoint, SafeProbeStop, commit_record, digest, load_record, read_json
from .data import _features
from .evaluation import metrics as regression_metrics
from .records import inner_split

PROTOCOL = "layer_grid_v1"
ESTIMATORS = {"logistic_l2", "logistic_none", "mlp", "xgboost", "ridge", "ols"}
LABELS = {"R_any", "R_strict"}
# Plan 3 T probe: regression on logit of the main self-assessment score, from t_scores.tsv.gz.
T_TARGETS = {"T": "logit_T_main"}
RIDGE_ALPHAS = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]  # configs/protocol.yaml
# STEP 08 reverse transfer: probes trained on PopQA states with a frozen grouped split (stage16).
POPQA_TARGETS = {"prevalence_popqa": ("log1p_s_pop", "regression"), "correct": ("correct", "classification"),
                 "T_popqa": ("logit_T_main", "regression")}
POPQA_KEYS = {"source", "states", "split_file"}
SEEDS = [17, 42, 2026]
MLP_SETTINGS = {"device": "cpu", "width": 64, "batch_size": 128, "max_epochs": 200, "patience": 15,
                "min_delta": 1e-4, "weight_decay": 1e-3}


def classification_metrics(y, score):
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
    y, score = np.asarray(y, int), np.asarray(score, float)
    if len(set(y.tolist())) != 2 or not np.isfinite(score).all() or score.min() < 0 or score.max() > 1:
        raise ValueError("Classification metrics need both classes and finite probabilities")
    clipped = np.clip(score, 1e-15, 1 - 1e-15)
    return {"auroc": float(roc_auc_score(y, score)), "auprc": float(average_precision_score(y, score)),
            "log_loss": float(log_loss(y, clipped, labels=[0, 1])), "brier": float(brier_score_loss(y, score)),
            "positive_rate": float(y.mean()), "n": int(len(y)), "positives": int(y.sum())}


def task_of(targets):
    if len(targets) == 1 and targets[0] in POPQA_TARGETS:
        return POPQA_TARGETS[targets[0]][1]
    return "regression" if targets in (["prevalence"], ["T"]) else "classification"


def candidates(estimator, task):
    if estimator == "ridge":
        return [{"id": f"a{i}", "alpha": a} for i, a in enumerate(RIDGE_ALPHAS)], [0]
    if estimator == "ols":
        return [{"id": "ols"}], [0]
    if estimator == "logistic_l2":
        return [{"id": f"C{i}", "C": c} for i, c in enumerate([1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0])], [0]
    if estimator == "logistic_none":
        return [{"id": "none"}], [0]
    if estimator == "mlp":
        return [{"id": "c00", "learning_rate": 1e-3}, {"id": "c01", "learning_rate": 3e-4}], SEEDS
    grid = [{"id": f"{inp}_d{d}_lr{lr}", "input": inp, "max_depth": d, "learning_rate": lr}
            for inp in ("raw", "pca256") for d in (3, 6) for lr in (0.05, 0.1)]
    return grid, SEEDS


def normalize(settings, manifest):
    keys = {"protocol", "estimator", "targets", "layers", "scored", "output", "threads"}
    popqa = isinstance(settings, dict) and settings.get("source") == "popqa"
    if not isinstance(settings, dict) or set(settings) != (keys | POPQA_KEYS if popqa else keys) or settings["protocol"] != PROTOCOL:
        raise ValueError(f"probe_grid needs exactly {sorted(keys)} (plus {sorted(POPQA_KEYS)} for source popqa) and protocol {PROTOCOL}")
    if settings["estimator"] not in ESTIMATORS:
        raise ValueError("Unknown grid estimator")
    targets = settings["targets"]
    if popqa:
        if len(targets) != 1 or targets[0] not in POPQA_TARGETS or not settings["scored"]:
            raise ValueError(f"PopQA grids take one target from {sorted(POPQA_TARGETS)} and a popqa_targets.tsv.gz")
        regression = POPQA_TARGETS[targets[0]][1] == "regression"
        if (settings["estimator"] in {"ridge", "ols"}) != regression and settings["estimator"] not in {"mlp", "xgboost"}:
            raise ValueError("Estimator does not match the PopQA target's task")
    elif targets == ["prevalence"]:
        if settings["estimator"] != "xgboost" or settings["scored"] is not None:
            raise ValueError("Only the new P XGBoost runs here; P Ridge/OLS/MLP are frozen Steps 5-7")
    elif targets == ["T"]:
        if settings["estimator"] not in {"ridge", "ols", "mlp", "xgboost"} or not settings["scored"]:
            raise ValueError("T targets need a regression estimator and a t_scores.tsv.gz")
    elif settings["estimator"] in {"ridge", "ols"}:
        raise ValueError("Ridge/OLS grid fits are only for the T target")
    elif not targets or not set(targets) <= LABELS or len(set(targets)) != len(targets) or not settings["scored"]:
        raise ValueError("R targets must be R_any/R_strict with a scored.tsv.gz")
    layers = manifest["layer_indices"] if settings["layers"] == "all" else settings["layers"]
    if not isinstance(layers, list) or not layers or any(l not in manifest["layer_indices"] for l in layers) or len(set(layers)) != len(layers):
        raise ValueError("Layers must be unique accepted layer indices or 'all'")
    if type(settings["threads"]) is not int or settings["threads"] < 1:
        raise ValueError("threads must be a positive integer")
    return {**settings, "layers": sorted(layers)}


def load_popqa_targets(path, ids, splits, target):
    """One PopQA target column from stage16's popqa_targets.tsv.gz, aligned with the states' ids and split."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        rows = {r["id"]: r for r in csv.DictReader(source, delimiter="\t")}
    if sorted(rows) != sorted(ids) or any(rows[i]["split"] != splits[i] for i in ids):
        raise ValueError("popqa_targets.tsv.gz does not match the PopQA states and frozen split")
    column, task = POPQA_TARGETS[target]
    values = np.array([float(rows[i][column]) for i in ids])
    if not np.isfinite(values).all() or (task == "classification" and not set(values.tolist()) <= {0.0, 1.0}):
        raise ValueError(f"Invalid PopQA target {column}")
    return {target: values.astype(int) if task == "classification" else values,
            "popularity": np.array([float(rows[i]["log1p_s_pop"]) for i in ids])}


def popqa_source(settings):
    """Manifest-like view of the PopQA states plus the frozen split (no copy of the states)."""
    split = read_json(settings["split_file"])
    if split.get("protocol") != "popqa_grouped_split_v1":
        raise ValueError("Unexpected PopQA split file")
    with h5py.File(settings["states"], "r") as h5:
        ids = h5["ids"].asstr()[:].tolist()
        if set(h5["status"].asstr()[:]) != {"success"}:
            raise ValueError("PopQA states are incomplete")
        layers = h5["layer_indices"][:].tolist()
    if sorted(split["assignment"]) != sorted(ids):
        raise ValueError("PopQA split does not cover the states' ids")
    splits = {name: [i for i in ids if split["assignment"][i] == name] for name in ("train", "validation", "test")}
    return {"layer_indices": layers, "splits": splits, "split_sha256": digest(settings["split_file"]),
            "ids_fingerprint": manifest_fingerprint(ids)}


def load_t(path, ids, splits):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        rows = {r["paper_id"]: r for r in csv.DictReader(source, delimiter="\t")}
    if sorted(rows) != sorted(ids) or any(rows[p]["split"] != splits[p] for p in ids):
        raise ValueError("t_scores.tsv.gz does not match the artifact's papers and split")
    values = {t: np.array([float(rows[p][c]) for p in ids]) for t, c in T_TARGETS.items()}
    if not all(np.isfinite(v).all() for v in values.values()):
        raise ValueError("Nonfinite T target")
    return values


def load_labels(path, ids, splits, columns):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as source:
        rows = {r["paper_id"]: r for r in csv.DictReader(source, delimiter="\t")}
    if sorted(rows) != sorted(ids):
        raise ValueError("scored.tsv.gz does not cover exactly the artifact's papers")
    for pid in ids:
        if rows[pid]["split"] != splits[pid]:
            raise ValueError(f"Scored split differs from the accepted split: {pid}")
    labels = {}
    for column in columns:
        values = np.array([int(rows[pid][column]) for pid in ids])
        if not set(values.tolist()) <= {0, 1}:
            raise ValueError(f"{column} must be binary")
        labels[column] = values
    return labels


def logistic(candidate, threads):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    penalty = {"penalty": "l2", "C": candidate["C"]} if "C" in candidate else {"penalty": None}
    return make_pipeline(StandardScaler(), LogisticRegression(solver="lbfgs", max_iter=5000, tol=1e-6, **penalty))


class Prepared:
    """Inner-fit scaler (and PCA(256)) for XGBoost; fitted on inner-fit rows only, saved and restored exactly."""
    def __init__(self, mean, scale, components=None, center=None):
        self.mean, self.scale, self.components, self.center = mean, scale, components, center

    @classmethod
    def fit(cls, X_fit, pca):
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(np.asarray(X_fit, np.float64))
        if not pca:
            return cls(scaler.mean_, scaler.scale_)
        from sklearn.decomposition import PCA
        model = PCA(n_components=min(256, *np.shape(X_fit)), svd_solver="randomized", random_state=0).fit(scaler.transform(np.asarray(X_fit, np.float64)))
        return cls(scaler.mean_, scaler.scale_, model.components_, model.mean_)

    def save(self, path):
        arrays = {"mean": self.mean, "scale": self.scale}
        if self.components is not None:
            arrays.update(components=self.components, center=self.center)
        with Path(path).open("wb") as sink:
            np.savez(sink, **arrays)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as p:
            return cls(p["mean"], p["scale"], p["components"] if "components" in p else None, p["center"] if "center" in p else None)

    def __call__(self, X):
        Z = (np.asarray(X, np.float64) - self.mean) / self.scale
        return (((Z - self.center) @ self.components.T) if self.components is not None else Z).astype(np.float32)


def fit_xgboost(task, candidate, seed, X_fit, y_fit, X_stop, y_stop, threads, path):
    import xgboost as xgb
    common = dict(n_estimators=1000, early_stopping_rounds=50, tree_method="hist", max_bin=256,
                  max_depth=candidate["max_depth"], learning_rate=candidate["learning_rate"],
                  colsample_bytree=0.2, subsample=1.0, n_jobs=threads, random_state=seed)
    if task == "classification":
        weight = float((len(y_fit) - y_fit.sum()) / y_fit.sum())
        model = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", scale_pos_weight=weight, **common)
    else:
        model = xgb.XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    model.fit(X_fit, y_fit, eval_set=[(X_stop, y_stop)], verbose=False)
    model.save_model(path)
    return model, {"best_iteration": int(model.best_iteration), "best_score": float(model.best_score)}


def predict(task, model, X):
    if task == "classification":
        return model.predict_proba(X)[:, 1]
    return model.predict(X)


def run_grid(config, stop, evaluate_test=False):
    settings = config["probe_grid"]
    output = output_path(settings["output"])
    with artifact_lock(output):
        return _run_grid(config, settings, output, stop, evaluate_test)


def _run_grid(config, raw_settings, output, stop, evaluate_test):
    import threadpoolctl
    popqa = raw_settings.get("source") == "popqa"
    if popqa:
        artifact = Path(raw_settings["states"])
        manifest = popqa_source(raw_settings)
    else:
        artifact = Path(config["extraction"]["output"])
        manifest = validate_artifact(artifact, require_complete=True)["manifest"]
    settings = normalize(raw_settings, manifest)
    task = task_of(settings["targets"])
    grid, seeds = candidates(settings["estimator"], task)
    split_of = {pid: name for name, members in manifest["splits"].items() for pid in members}
    identity = {"protocol": PROTOCOL, "task": task, "estimator": settings["estimator"], "targets": settings["targets"],
                "layers": settings["layers"], "candidates": grid, "seeds": seeds,
                "artifact_manifest_sha256": manifest_fingerprint(manifest),
                "scored_sha256": digest(settings["scored"]) if settings["scored"] else None,
                "implementation_sha256": digest(Path(__file__)), "selection_split": "validation",
                "metric": "mean validation AUROC, then AUPRC" if task == "classification" else "mean validation R2, then Spearman"}
    identity_sha = manifest_fingerprint(identity)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "identity.json").exists():
        if read_json(output / "identity.json") != identity:
            raise CorruptProbeCheckpoint("Grid identity changed; use a new run")
    else:
        write_json(output / "identity.json", identity)
    total = len(settings["targets"]) * len(settings["layers"]) * len(grid) * len(seeds)
    report = {"status": "running", "phase": "selection", "estimator": settings["estimator"], "task": task,
              "total_fits": total, "completed_fits": 0, "fitted_now": 0, "resumed": 0, "best_validation": None}
    started = time.monotonic()

    def progress(**extra):
        report.update(extra, wall_seconds=time.monotonic() - started,
                      eta_seconds=(report["wall_seconds_per_fit"] * (total - report["completed_fits"])
                                   if report.get("wall_seconds_per_fit") else None),
                      updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        write_json(output / "progress.json", report)

    with threadpoolctl.threadpool_limits(settings["threads"]), h5py.File(artifact, "r") as h5:
        ids = h5["ids" if popqa else "sample_ids"].asstr()[:].tolist()
        split_labels = np.array([split_of[i] for i in ids]) if popqa else h5["split"].asstr()[:]
        index = {name: np.flatnonzero(split_labels == name) for name in ("train", "validation", "test")}
        if popqa:
            targets = load_popqa_targets(settings["scored"], ids, split_of, settings["targets"][0])
        elif settings["targets"] == ["prevalence"]:
            targets = {"prevalence": h5["prevalence_target"][:]}
        elif settings["targets"] == ["T"]:
            targets = load_t(settings["scored"], ids, split_of)
        else:
            targets = load_labels(settings["scored"], ids, split_of, settings["targets"])
        train_ids = [ids[i] for i in index["train"]]
        inner = inner_split(train_ids)
        position_of = {pid: i for i, pid in enumerate(train_ids)}
        fit_rows = np.array([position_of[p] for p in inner["fit_ids"]])
        stop_rows = np.array([position_of[p] for p in inner["stop_ids"]])
        if evaluate_test:
            return evaluate(h5, ids, index, targets, settings, task, output, identity_sha, grid, seeds,
                            progress, manifest)
        records = {t: [] for t in settings["targets"]}
        for layer in settings["layers"]:
            position = manifest["layer_indices"].index(layer)
            X_train = X_validation = None
            for target in settings["targets"]:
                y = targets[target]
                for candidate in grid:
                    for seed in seeds:
                        if stop.requested:
                            progress(status="safe_stopped")
                            raise SafeProbeStop()
                        directory = output / "fits" / target / f"layer_{layer}" / candidate["id"] / f"seed_{seed}"
                        record = load_record(directory / "complete.json", identity_sha)
                        if record is None:
                            if X_train is None:
                                X_train = _features(h5, index["train"], position)
                                X_validation = _features(h5, index["validation"], position)
                            t0 = time.monotonic()
                            record = fit_one(task, settings, candidate, seed, X_train, y[index["train"]], X_validation,
                                             y[index["validation"]], fit_rows, stop_rows, directory, identity_sha,
                                             target, layer, stop)
                            report["fitted_now"] += 1
                            report["wall_seconds_per_fit"] = (time.monotonic() - started) / report["fitted_now"]
                            print(json.dumps({"fit": [target, layer, candidate["id"], seed],
                                              "seconds": time.monotonic() - t0, "validation": record["validation"]}), flush=True)
                        else:
                            report["resumed"] += 1
                        records[target].append(record)
                        report["completed_fits"] += 1
                        report["current_layer"], report["current_label"] = layer, target
                        best = selection_key(task, aggregate(records[target], seeds))
                        report["best_validation"] = {target: round(best[0], 4)} if best else None
                        progress()
        selections = {}
        for target, rows in records.items():
            table = aggregate(rows, seeds)
            chosen = max(table, key=lambda r: selection_key(task, [r]))
            selections[target] = {"target": target, "selected_layer": chosen["layer"], "selected_candidate": chosen["candidate"],
                                  "validation": chosen["validation"], "seeds": seeds, "candidate_table": table,
                                  "identity_sha256": identity_sha, "test_used_for_selection": False}
        write_json(output / "selection.json", {"status": "selection_frozen", "identity_sha256": identity_sha,
                                               "selections": selections, "test_evaluated": False})
        progress(status="selection_frozen", phase="selection_frozen")
        return report


def fit_one(task, settings, candidate, seed, X_train, y_train, X_validation, y_validation, fit_rows, stop_rows,
            directory, identity_sha, target, layer, stop):
    directory.mkdir(parents=True, exist_ok=True)
    estimator = settings["estimator"]
    score = classification_metrics if task == "classification" else regression_metrics
    details = {}
    if estimator in ("ridge", "ols"):
        from .engine import build_probe, predict_saved_probe, save_probe
        model = build_probe(candidate.get("alpha"), estimator).fit(X_train, y_train)
        params = directory / "parameters.npz"
        save_probe(params, model, layer, candidate.get("alpha"))
        validation, train = predict_saved_probe(params, X_validation), predict_saved_probe(params, X_train)
        if estimator == "ols":
            details = {k: model.diagnostics_[k] for k in ("effective_rank", "coefficient_norm", "residual_norm")}
    elif estimator.startswith("logistic"):
        X_train, X_validation = np.asarray(X_train, np.float64), np.asarray(X_validation, np.float64)
        model = logistic(candidate, settings["threads"]).fit(X_train, y_train)
        lr, scaler = model.named_steps["logisticregression"], model.named_steps["standardscaler"]
        params = directory / "parameters.npz"
        with params.open("wb") as sink:
            np.savez(sink, mean=scaler.mean_, scale=scaler.scale_, coefficient=lr.coef_[0], intercept=lr.intercept_)
        details = {"n_iter": int(lr.n_iter_[0]), "converged": bool(lr.n_iter_[0] < lr.max_iter),
                   "coefficient_l2": float(np.linalg.norm(lr.coef_))}
        validation = model.predict_proba(X_validation)[:, 1]
        train = model.predict_proba(X_train)[:, 1]
    elif estimator == "mlp":
        from sklearn.preprocessing import StandardScaler
        from .estimators import mlp
        if task == "classification":
            positives = y_train[fit_rows].sum()
            mlp_settings = {**MLP_SETTINGS, "loss": "bce", "pos_weight": float((len(fit_rows) - positives) / positives)}
        else:
            mlp_settings = dict(MLP_SETTINGS)  # MSE, as the P MLP
        scaler = StandardScaler().fit(np.asarray(X_train[fit_rows], np.float64))
        binding = {"identity_sha256": identity_sha, "target": target, "layer_index": layer,
                   "candidate_id": candidate["id"], "seed": seed}
        model, info = mlp.fit_candidate(X_train[fit_rows], y_train[fit_rows], X_train[stop_rows], y_train[stop_rows],
                                        scaler, directory, binding, mlp_settings, candidate, seed, stop)
        link = expit if task == "classification" else (lambda z: z)
        validation, train = link(model.predict(X_validation)), link(model.predict(X_train))
        params = directory / info["best_file"]
        details = {k: info[k] for k in ("best_epoch", "epochs", "stop_mse")}
        if task == "classification":
            details["stop_log_loss"] = details.pop("stop_mse")
            details["pos_weight"] = mlp_settings["pos_weight"]
    else:
        prepared = Prepared.fit(X_train[fit_rows], candidate["input"] == "pca256")
        prepared.save(directory / "preprocess.npz")
        params = directory / "model.json"
        model, details = fit_xgboost(task, candidate, seed, prepared(X_train[fit_rows]), y_train[fit_rows],
                                     prepared(X_train[stop_rows]), y_train[stop_rows], settings["threads"], params)
        details["preprocess_sha256"] = digest(directory / "preprocess.npz")
        details["input_dimension"] = int(prepared.components.shape[0]) if prepared.components is not None else int(X_train.shape[1])
        validation, train = predict(task, model, prepared(X_validation)), predict(task, model, prepared(X_train))
    return commit_record(directory / "complete.json", {
        "identity_sha256": identity_sha, "target": target, "layer": layer, "candidate": candidate["id"], "seed": seed,
        "parameter_file": params.name, "parameter_sha256": digest(params), **details,
        "train": score(y_train, train), "validation": score(y_validation, validation)})


def aggregate(rows, seeds):
    groups = {}
    for r in rows:
        groups.setdefault((r["layer"], r["candidate"]), []).append(r)
    table = []
    for (layer, candidate), group in groups.items():
        if sorted(r["seed"] for r in group) != sorted(seeds):
            continue
        keys = [k for k, v in group[0]["validation"].items() if isinstance(v, float)]
        table.append({"layer": layer, "candidate": candidate,
                      "validation": {k: float(np.mean([r["validation"][k] for r in group])) for k in keys},
                      "validation_sd": {k: float(np.std([r["validation"][k] for r in group], ddof=1)) if len(group) > 1 else 0.0
                                        for k in keys}})
    return table


def selection_key(task, table):
    if not table:
        return None
    keys = ("auroc", "auprc") if task == "classification" else ("r2", "spearman")
    best = max(table, key=lambda r: (r["validation"][keys[0]], r["validation"][keys[1]], -r["layer"]))
    return (best["validation"][keys[0]], best["validation"][keys[1]], -best["layer"])


def restore(task, estimator, directory, record):
    path = directory / record["parameter_file"]
    if digest(path) != record["parameter_sha256"]:
        raise CorruptProbeCheckpoint(f"Selected parameters changed: {path}")
    if estimator in ("ridge", "ols"):
        from .engine import predict_saved_probe
        return lambda X: predict_saved_probe(path, X)
    if estimator.startswith("logistic"):
        with np.load(path, allow_pickle=False) as p:
            mean, scale, coef, intercept = p["mean"], p["scale"], p["coefficient"], p["intercept"]
        return lambda X: expit(((np.asarray(X, np.float64) - mean) / scale) @ coef + intercept[0])
    if estimator == "mlp":
        from .estimators import mlp
        binding = {"identity_sha256": record["identity_sha256"], "target": record["target"], "layer_index": record["layer"],
                   "candidate_id": record["candidate"], "seed": record["seed"]}
        model = mlp.load_best(path, binding)
        return (lambda X: expit(model.predict(X))) if task == "classification" else model.predict
    import xgboost as xgb
    if digest(directory / "preprocess.npz") != record["preprocess_sha256"]:
        raise CorruptProbeCheckpoint("XGBoost preprocessing changed")
    prepared = Prepared.load(directory / "preprocess.npz")
    model = (xgb.XGBClassifier() if task == "classification" else xgb.XGBRegressor())
    model.load_model(path)
    return lambda X: predict(task, model, prepared(X))


def evaluate(h5, ids, index, targets, settings, task, output, identity_sha, grid, seeds, progress, manifest):
    """Explicit, single test read for the frozen selections; also writes all-split predictions."""
    frozen = read_json(output / "selection.json")
    if frozen.get("status") != "selection_frozen" or frozen.get("identity_sha256") != identity_sha:
        raise ValueError("Evaluate-test needs this run's frozen selection")
    if (output / "summary.json").exists():
        raise ValueError("Test was already evaluated for this run")
    score = classification_metrics if task == "classification" else regression_metrics
    by_id = {c["id"]: c for c in grid}
    summary = {"status": "completed", "identity_sha256": identity_sha, "estimator": settings["estimator"],
               "task": task, "targets": {}}
    for target, chosen in frozen["selections"].items():
        y = targets[target]
        layer, candidate = chosen["selected_layer"], chosen["selected_candidate"]
        position = manifest["layer_indices"].index(layer)
        X = {name: np.asarray(_features(h5, index[name], position), np.float64) for name in ("train", "validation", "test")}
        per_seed, predictions = [], {}
        for seed in seeds:
            directory = output / "fits" / target / f"layer_{layer}" / candidate / f"seed_{seed}"
            record = load_record(directory / "complete.json", identity_sha)
            if record is None:
                raise CorruptProbeCheckpoint("Selected fit is missing")
            model = restore(task, settings["estimator"], directory, record)
            scores = {name: model(X[name]) for name in X}
            key = "auroc" if task == "classification" else "r2"
            if not np.isclose(score(y[index["validation"]], scores["validation"])[key], record["validation"][key],
                              rtol=1e-6, atol=1e-8):
                raise CorruptProbeCheckpoint("Restored model does not reproduce its validation score")
            per_seed.append({"seed": seed, **{name: score(y[index[name]], scores[name]) for name in X}})
            predictions[seed] = scores
        keys = [k for k, v in per_seed[0]["test"].items() if isinstance(v, float)]
        result = {"selected_layer": layer, "selected_candidate": candidate, "per_seed": per_seed,
                  **{name: {k: {"mean": float(np.mean([r[name][k] for r in per_seed])),
                                "sd": float(np.std([r[name][k] for r in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0}
                            for k in keys} for name in ("train", "validation", "test")}}
        if task == "classification" and settings["estimator"] == "logistic_l2":
            popularity = targets["popularity"] if "popularity" in targets else h5["prevalence_target"][:]
            result["comparisons"] = comparisons(popularity, index, y, X, by_id[candidate], settings["threads"], score)
        rows = []
        for name in ("train", "validation", "test"):
            for j, i in enumerate(index[name]):
                rows.append({"paper_id": ids[i], "split": name, "y": float(y[i]),
                             **{f"score_seed_{s}": float(predictions[s][name][j]) for s in seeds},
                             "score_mean": float(np.mean([predictions[s][name][j] for s in seeds]))})
        path = output / f"predictions_{target}.csv"
        with path.open("w", encoding="utf-8", newline="") as sink:
            writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        result["predictions_csv"], result["predictions_sha256"] = str(path), digest(path)
        summary["targets"][target] = result
    write_json(output / "summary.json", summary)
    progress(status="completed", phase="test_evaluated")
    return summary


def comparisons(citations, index, y, X, candidate, threads, score):
    """Citations-only baseline and a shuffled-label control at the selected layer and C."""
    from sklearn.linear_model import LogisticRegression
    # citations: log1p(citation_count) for papers (accepted, exact) or log1p(s_pop) for PopQA
    base = {}
    feature = lambda name: citations[index[name]].reshape(-1, 1)
    mean, sd = feature("train").mean(), feature("train").std()
    model = LogisticRegression(penalty=None, solver="lbfgs", max_iter=1000).fit((feature("train") - mean) / sd, y[index["train"]])
    for name in ("train", "validation", "test"):
        base[name] = score(y[index[name]], model.predict_proba((feature(name) - mean) / sd)[:, 1])
    shuffled = np.random.default_rng(0).permutation(y[index["train"]])
    control = logistic(candidate, threads).fit(X["train"], shuffled)
    return {"citations_only_logistic": base,
            "shuffled_label_control": {name: score(y[index[name]], control.predict_proba(X[name])[:, 1])
                                       for name in ("validation", "test")},
            "citations_feature": "standardized log1p(citation_count), train-fitted, no penalty"}
