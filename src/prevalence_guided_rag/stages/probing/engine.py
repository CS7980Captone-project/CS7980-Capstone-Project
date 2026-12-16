"""Train-only Ridge fits, validation-only choices, then frozen test reporting."""
import csv
import json
import os
import platform
import socket
import sys
import time
import uuid
from pathlib import Path

import h5py
import numpy as np
from threadpoolctl import threadpool_info
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ...artifacts import artifact_lock, environment_versions, manifest_fingerprint, output_path, validate_metadata, validate_artifact, write_json
from ...data import validate_splits
from .checkpoints import (ProbeStop, SafeProbeStop, CorruptProbeCheckpoint, atomic_csv,
                                commit_record, digest, initialize_run, load_record, make_identity,
                                read_json, restore_model, validate_legacy_scaler, validate_parameters)
from ... import probe_cv
from .. import stage7_mlp
from . import fit as mlp_fit
from .selection import mlp_selection
from .evaluation import evaluate_mlp
from .estimators import ols as probe_ols


from .evaluation import metrics
from .selection import _score_key


def build_probe(alpha, estimator="ridge"):
    if estimator == "ols":
        return probe_ols.OLSProbe()
    if estimator != "ridge":
        raise ValueError("Unsupported estimator")
    from .estimators.ridge import build
    return build(alpha)


def select_probe(X_train, y_train, X_validation, y_validation, alphas, *, loader=None, writer=None, stop=None, estimator="ridge"):
    """No test argument: neither preprocessing nor selection can consume test rows."""
    candidates = []
    best = None
    for alpha in sorted(alphas):
        if stop is not None and stop.requested:
            raise SafeProbeStop()
        started = time.monotonic()
        cached = loader(alpha) if loader else None
        if cached is None:
            model = build_probe(alpha) if estimator == "ridge" else build_probe(alpha, estimator)
            model.fit(X_train, y_train)
            scores = metrics(y_validation, model.predict(X_validation))
            source = "fitted"
        else:
            model, scores, source = cached
            if scores is None:
                scores = metrics(y_validation, model.predict(X_validation))
        if writer:
            writer(alpha, model, scores, source, time.monotonic() - started)
        candidates.append({"alpha": alpha, **scores})
        # Sorted alpha iteration makes exact ties prefer the smaller alpha.
        if best is None or _score_key(scores) > _score_key(best[2]):
            best = (model, alpha, scores)
    return best, candidates


def save_probe(path, model, layer, alpha):
    if isinstance(model, probe_ols.OLSProbe):
        return probe_ols.save(path, model, layer)
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scaler = model.named_steps["standardscaler"]
    ridge = model.named_steps["ridge"]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as sink:
        np.savez(sink, mean=scaler.mean_, scale=scaler.scale_, coefficient=ridge.coef_,
                 intercept=ridge.intercept_, layer_index=layer, alpha=alpha, input_dtype="float32")
        sink.flush()
        os.fsync(sink.fileno())
    temporary.replace(path)


def predict_saved_probe(path, X):
    """Load numeric probe parameters without pickle and reproduce sklearn inference."""
    with np.load(path, allow_pickle=False) as params:
        if "estimator" in params and str(params["estimator"]) == "ols":
            return probe_ols.restore(probe_ols.validate(path, int(params["layer_index"]), len(params["mean"]))).predict(X)
        scaled = np.asarray(X, dtype=np.float32).copy()
        scaled -= params["mean"]
        scaled /= params["scale"]
        return scaled @ params["coefficient"] + params["intercept"]


from .data import _features


def _write_csv(path, rows):
    with open(path, "w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def train_layerwise(artifact, output, alphas, *, resume=False, stop=None, max_layers=None,
                    provenance=None, legacy_audit=None, cv=None, evaluate_test=None, max_total_layers=None, estimator="ridge", preflight_layers=None, mlp=None):
    """One training engine; committed candidates/layers survive interruption."""
    output = output_path(output)
    with artifact_lock(output):
        return _train_layerwise(artifact, output, alphas, resume=resume, stop=stop,
                                max_layers=max_layers, provenance=provenance, legacy_audit=legacy_audit,
                                cv=cv, evaluate_test=evaluate_test, max_total_layers=max_total_layers,
                                estimator=estimator, preflight_layers=preflight_layers, mlp=mlp)


def _train_layerwise(artifact, output, alphas, *, resume, stop, max_layers, provenance, legacy_audit,
                     cv, evaluate_test, max_total_layers, estimator, preflight_layers, mlp):
    if estimator not in ("ridge", "ols", "mlp"):
        raise ValueError("Unsupported estimator")
    is_ols = estimator == "ols"
    is_mlp = estimator == "mlp"
    if (is_ols or is_mlp) and (cv is not None or legacy_audit is not None):
        raise ValueError("OLS does not support CV or legacy Ridge imports")
    if preflight_layers is not None:
        if not (is_ols or is_mlp) or not isinstance(preflight_layers, list) or not preflight_layers or any(type(x) is not int for x in preflight_layers) or len(set(preflight_layers)) != len(preflight_layers):
            raise ValueError("Expected unique integer OLS preflight layers")
        if evaluate_test is not False:
            raise ValueError("OLS preflight requires explicit selection-only")
    acceptance_started = time.monotonic()
    acceptance = validate_artifact(artifact, require_complete=True)
    acceptance_seconds = time.monotonic() - acceptance_started
    manifest = acceptance["manifest"]
    cv = probe_cv.normalize_cv(cv) if cv is not None else None
    evaluate_test = (cv is None and not is_ols and not is_mlp) if evaluate_test is None else evaluate_test
    if type(evaluate_test) is not bool:
        raise ValueError("evaluate_test must be a boolean")
    if cv is not None and legacy_audit is not None:
        raise ValueError("Non-CV probes/candidates cannot be imported into a CV experiment")
    validate_splits(manifest["splits"], manifest["sample_ids"])
    if manifest["schema_version"] == 2 and manifest["sample_ids"] != manifest["plan"]["sample_ids"]:
        raise ValueError("Formal probes require the complete global dataset; merge shards first")
    if is_ols or is_mlp:
        if alphas is not None and list(alphas):
            raise ValueError("OLS has no alpha grid")
        alphas = [None]  # Internal candidate token, never a Ridge alpha=0.
    else:
        alphas = [float(alpha) for alpha in alphas]
        if not alphas or len(set(alphas)) != len(alphas) or any(not np.isfinite(a) or a <= 0 for a in alphas):
            raise ValueError("Ridge alphas must be unique, finite and positive")
    if max_layers is not None and (type(max_layers) is not int or max_layers < 1):
        raise ValueError("max_layers must be a positive integer")
    if max_total_layers is not None and (type(max_total_layers) is not int or max_total_layers < 1):
        raise ValueError("max_total_layers must be a positive integer")
    audit = read_json(legacy_audit) if isinstance(legacy_audit, (str, Path)) else legacy_audit
    if audit and (audit.get("artifact_manifest_sha256") != manifest_fingerprint(manifest) or
                  audit.get("alphas") != sorted(alphas) or audit.get("status") != "audited"):
        raise ValueError("Legacy audit identity does not match the accepted artifact/alpha grid")
    identity = make_identity(manifest, [] if (is_ols or is_mlp) else alphas, provenance, audit)
    if is_ols:
        identity.pop("ridge")
        identity.pop("alphas")
        identity.update(estimator="ols", ols=probe_ols.PROTOCOL, preflight_layers=preflight_layers,
                        selection="validation R2, then Spearman, then lowest layer",
                        prior_test_results_observed=True)
        identity["implementation_sha256"]["probe_ols.py"] = digest(Path(probe_ols.__file__))
    if is_mlp:
        settings = stage7_mlp.normalize(mlp, manifest)
        if settings['pilot'] != (preflight_layers is not None):
            raise ValueError('MLP pilot scope must match explicit preflight layers')
        identity.pop('ridge')
        identity.pop('alphas')
        identity.update(estimator='mlp', protocol=stage7_mlp.PROTOCOL, mlp=settings,
                        numerical_policy=stage7_mlp.NUMERICAL_POLICY,
                        preflight_layers=preflight_layers, fit_split='inner_fit_only',
                        selection='mean validation R2 across three seeds, rho, lower layer/config',
                        prior_test_results_observed=True)
        identity['implementation_sha256']['stage7_mlp.py'] = digest(Path(stage7_mlp.__file__))
        identity['numeric_environment']['torch'] = environment_versions()['torch']
        if settings['device'] == 'cuda':
            import torch
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ValueError('CUDA MLP needs one allocated GPU')
            identity['device_identity'] = {'torch_cuda': torch.version.cuda, 'name': torch.cuda.get_device_name(0)}
        else:
            identity['device_identity'] = {'device': 'cpu'}
    if preflight_layers is not None and not set(preflight_layers) <= set(manifest["layer_indices"]):
        raise ValueError("Unknown preflight layer")
    fold_plan = probe_cv.make_folds(manifest, cv) if cv is not None else None
    if cv is not None:
        identity.update({"protocol": probe_cv.PROTOCOL, "cv": cv,
                         "fold_plan_sha256": manifest_fingerprint(fold_plan),
                         "alpha_selection": fold_plan["alpha_selection"],
                         "prior_test_results_observed": cv["prior_test_results_observed"],
                         "input_model": manifest["model"], "data_sha256": manifest["data_sha256"],
                         "representation": manifest["representation"], "prompt_sha256": manifest["prompt_sha256"],
                         "test_history_note": "Original fixed-split test results were viewed; CV is a separately reported follow-up"})
        identity["implementation_sha256"]["probe_cv.py"] = digest(Path(probe_cv.__file__))
    hash_started = time.monotonic()
    identity["artifact_file_sha256"] = digest(artifact)
    hash_seconds = time.monotonic() - hash_started
    if cv is not None and provenance:
        for name in ("artifact_manifest_sha256", "artifact_file_sha256"):
            if name in provenance and provenance[name] != identity[name]:
                raise ValueError(f"CV source provenance mismatch: {name}")
    identity_sha = initialize_run(output, identity, resume)
    if not evaluate_test and (output / "summary.json").exists():
        raise ValueError("Output already contains final test evaluation; selection-only cannot relabel it as unevaluated")
    if fold_plan is not None:
        probe_cv.persist_folds(output, fold_plan)
        manifest_path = output / "input_manifest.json"
        if manifest_path.exists() and read_json(manifest_path) != manifest:
            raise CorruptProbeCheckpoint("CV input manifest snapshot changed")
        if not manifest_path.exists():
            write_json(manifest_path, manifest)
        # Immutable scientific protocol snapshot; output/resource overrides do not change selection.
        snapshot = {"protocol": probe_cv.PROTOCOL, "alphas": sorted(alphas), "cv": cv,
                    "ridge": identity["ridge"], "fit_split": "train", "layer_selection_split": "validation",
                    "refit_train_plus_validation": False, "test_requires_explicit_opt_in": True}
        path = output / "protocol.json"
        if path.exists() and read_json(path) != snapshot:
            raise CorruptProbeCheckpoint("CV protocol snapshot changed")
        if not path.exists():
            write_json(path, snapshot)
    started = time.monotonic()
    run_id = uuid.uuid4().hex
    stop = stop if stop is not None else ProbeStop()
    report = {"schema_version": 1, "run_id": run_id, "identity_sha256": identity_sha,
              "code_commit": identity["code_commit"], "status": "running", "phase": "training",
              "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
              "resources": {k: os.environ.get(k) for k in ("SLURM_JOB_PARTITION", "SLURM_JOB_NODELIST", "SLURM_CPUS_PER_TASK", "SLURM_MEM_PER_NODE", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")},
              "newly_completed_layers": 0, "skipped_layers": 0, "failed_layers": 0,
              "fitted_candidates": 0, "resumed_candidates": 0, "legacy_candidates": 0,
              "legacy_rejected": [], "layers": []}
    if is_ols or is_mlp:
        report.update(estimator=estimator, purpose="preflight" if preflight_layers is not None else "formal",
                      target_layers=len(preflight_layers) if preflight_layers is not None else len(manifest["layer_indices"]),
                      test_evaluated=False)
    report["target_validation"] = acceptance["target_validation"]
    report["threadpools"] = threadpool_info()
    report["execution"] = {"python": sys.executable, "python_version": platform.python_version(),
                           "hostname": socket.gethostname(), "platform": platform.platform()}
    if cv is not None:
        report.update({"protocol": probe_cv.PROTOCOL, "fitted_cv_folds": 0, "resumed_cv_folds": 0,
                       "full_train_refits": 0, "fold_plan_sha256": identity["fold_plan_sha256"],
                       "preparation_seconds": {"artifact_acceptance": acceptance_seconds, "artifact_sha256": hash_seconds}})

    def progress():
        if is_mlp and settings['device'] == 'cuda':
            import torch
            report['gpu_peak_allocated_gib'] = torch.cuda.max_memory_allocated()/1024**3
            report['gpu_peak_reserved_gib'] = torch.cuda.max_memory_reserved()/1024**3
        report["wall_seconds"] = time.monotonic() - started
        write_json(output / "progress.json", report)
        print(json.dumps({"probe_progress": report}, ensure_ascii=False), flush=True)

    def candidate_paths(layer, alpha):
        stem = output / "checkpoints" / f"layer_{layer}" / ("candidate_ols" if is_ols else f"candidate_{sorted(alphas).index(alpha)}")
        return stem.with_suffix(".npz"), stem.with_suffix(".json")

    def parameter_reader(path, layer, dimension, allowed):
        return probe_ols.validate(path, layer, dimension) if is_ols else validate_parameters(path, layer, dimension, allowed)

    def model_restore(parameters):
        return probe_ols.restore(parameters) if is_ols else restore_model(parameters)

    def checked_layer(layer):
        if is_mlp:
            return mlp_fit.checked_layer(output, layer, identity_sha, settings)
        path = output / f"layer_{layer}.npz"
        record = load_record(output / "checkpoints" / f"layer_{layer}.json", identity_sha, path)
        if record:
            parameters = parameter_reader(path, layer, manifest["hidden_dim"], alphas)
            if not is_ols and float(parameters["alpha"]) != record["alpha"]:
                raise CorruptProbeCheckpoint("Layer parameter alpha disagrees with checkpoint")
            if [c["alpha"] for c in record["candidates"]] != sorted(alphas):
                raise CorruptProbeCheckpoint("Layer checkpoint has an incomplete alpha grid")
            if cv is not None:
                candidates = probe_cv.validate_layer_folds(output, layer, alphas, fold_plan, identity_sha)
                if candidates != record["candidates"] or record["alpha"] != probe_cv.choose_alpha(candidates):
                    raise CorruptProbeCheckpoint("Completed CV layer disagrees with fold selection")
            else:
                for candidate in record["candidates"]:
                    params, checkpoint = candidate_paths(layer, candidate["alpha"])
                    if load_record(checkpoint, identity_sha, params) is None:
                        raise CorruptProbeCheckpoint("Completed layer is missing a candidate checkpoint")
        return record

    rows, validation_rows, trained = [], [], []
    try:
        with h5py.File(artifact, "r") as h5:
            manifest = validate_metadata(h5, require_complete=True)
            ids = h5["sample_ids"].asstr()[:]
            labels = h5["split"].asstr()[:]
            indices = {name: np.flatnonzero(labels == name) for name in ("train", "validation", "test")}
            y = h5["prevalence_target"][:]
            if np.ptp(y[indices["validation"]]) == 0:
                raise ValueError("Validation target is constant; R2 cannot select alpha/layer")
            for position, layer in enumerate(manifest["layer_indices"]):
                if preflight_layers is not None and layer not in preflight_layers:
                    continue
                if stop.requested:
                    raise SafeProbeStop()
                report["current_layer"] = layer
                layer_started = time.monotonic()
                record = checked_layer(layer)
                if record:
                    report["skipped_layers"] += 1
                    trained.append(record)
                    progress()
                    if max_total_layers and len(trained) >= max_total_layers and len(trained) < len(manifest["layer_indices"]):
                        raise SafeProbeStop()
                    continue
                read_started = time.monotonic()
                X_train = _features(h5, indices["train"], position)
                X_validation = _features(h5, indices["validation"], position)
                read_seconds = time.monotonic() - read_started
                if is_mlp:
                    def on_epoch(info):
                        if info.get('event') == 'candidate_complete':
                            counter = 'fitted_candidates' if info['source'] == 'fitted' else 'resumed_candidates'
                            report[counter] += 1
                        report.update(current_epoch=info['epoch'], current_seed=info['seed'], current_candidate_id=info['candidate_id'])
                        progress()
                    value = mlp_fit.fit_layer(output, layer, position, identity_sha, settings,
                        X_train, y[indices['train']], ids[indices['train']].tolist(),
                        X_validation, y[indices['validation']], stop, on_epoch=on_epoch)
                    record = commit_record(output/'checkpoints'/f'layer_{layer}.json',
                        {'identity_sha256': identity_sha, **value, 'read_seconds': read_seconds,
                         'wall_seconds': time.monotonic()-layer_started, 'candidate_times': []})
                else:
                    legacy = None
                    legacy_item = audit.get("parameters", {}).get(str(layer)) if audit else None
                    if legacy_item:
                        path = Path(legacy_item["path"])
                        if digest(path) != legacy_item["sha256"]:
                            raise CorruptProbeCheckpoint("Audited legacy parameter file changed")
                        try:
                            legacy = validate_parameters(path, layer, manifest["hidden_dim"], alphas)
                            validate_legacy_scaler(legacy, X_train)
                        except CorruptProbeCheckpoint as exc:
                            report["legacy_rejected"].append({"layer": layer, "reason": str(exc)})
                            legacy = None
    
                    def loader(alpha):
                        params, checkpoint = candidate_paths(layer, alpha)
                        cached = load_record(checkpoint, identity_sha, params)
                        if cached:
                            p = parameter_reader(params, layer, manifest["hidden_dim"], [alpha])
                            report["resumed_candidates"] += 1
                            return model_restore(p), cached["validation"], "checkpoint"
                        if legacy is not None and float(legacy["alpha"]) == alpha:
                            report["legacy_candidates"] += 1
                            return restore_model(legacy), None, "audited_legacy"
                        return None
    
                    candidate_times = []
                    def writer(alpha, model, scores, source, seconds):
                        params, checkpoint = candidate_paths(layer, alpha)
                        if source != "checkpoint":
                            save_probe(params, model, layer, alpha)
                            commit_record(checkpoint, {"identity_sha256": identity_sha, "layer_index": layer,
                                          "alpha": alpha, "parameter_sha256": digest(params), "validation": scores,
                                          "source": source, "source_parameter": legacy_item if source == "audited_legacy" else None,
                                          "fit_and_score_seconds": seconds,
                                          "n_iter": [] if is_ols else getattr(model.named_steps["ridge"], "n_iter_", np.array([])).tolist(),
                                          **({"estimator": "ols", "diagnostics": model.diagnostics_} if is_ols else {})})
                        if source == "fitted":
                            report["fitted_candidates"] += 1
                        candidate_times.append({"alpha": alpha, "source": source, "seconds": seconds})
                        report["current_alpha"] = alpha
                        progress()
    
                    cv_timing = {}
                    if cv is not None:
                        def on_fold(source, fold_record):
                            counter = "fitted_cv_folds" if source == "fitted" else "resumed_cv_folds"
                            report[counter] += 1
                            report["current_alpha"] = fold_record["alpha"]
                            report["current_fold"] = fold_record["fold_index"]
                            progress()
                        (model, alpha, validation_scores), candidates, cv_timing = probe_cv.select_cv_probe(
                            X_train, y[indices["train"]], ids[indices["train"]].tolist(),
                            X_validation, y[indices["validation"]], alphas, output=output, layer=layer,
                            plan=fold_plan, identity_sha=identity_sha, build_model=build_probe, score=metrics,
                            stop=stop, on_fold=on_fold)
                        report["full_train_refits"] += 1
                        candidate_times = []  # CV fold/refit timings are stored separately, not disguised as holdout candidates.
                    else:
                        (model, alpha, validation_scores), candidates = select_probe(
                            X_train, y[indices["train"]], X_validation, y[indices["validation"]], alphas,
                            loader=loader, writer=writer, stop=stop, estimator=estimator)
                    save_probe(output / f"layer_{layer}.npz", model, layer, alpha)
                    train_scores = metrics(y[indices["train"]], model.predict(X_train))
                    record = commit_record(output / "checkpoints" / f"layer_{layer}.json",
                                           {"identity_sha256": identity_sha, "layer_index": layer, "position": position,
                                            "alpha": alpha, "validation": validation_scores, "train": train_scores,
                                            "candidates": candidates, "parameter_sha256": digest(output / f"layer_{layer}.npz"),
                                            "read_seconds": read_seconds, "candidate_times": candidate_times,
                                            "wall_seconds": time.monotonic() - layer_started, **cv_timing})
                trained.append(record)
                report["newly_completed_layers"] += 1
                report["layers"].append({"layer": layer, "read_seconds": read_seconds, "wall_seconds": record["wall_seconds"]})
                del X_train, X_validation
                if not is_mlp:
                    del model
                progress()
                if max_total_layers and len(trained) >= max_total_layers and len(trained) < len(manifest["layer_indices"]):
                    raise SafeProbeStop()
                if max_layers and report["newly_completed_layers"] >= max_layers and len(trained) < len(manifest["layer_indices"]):
                    raise SafeProbeStop()
            if preflight_layers is not None:
                report.update(status="preflight_completed", phase="preflight", completed_layers=len(trained),
                              evaluated_layers=0, test_evaluated=False)
                progress()
                preflight = {"status": "preflight_completed", "purpose": "preflight", "estimator": estimator,
                             "layer_indices": preflight_layers, "n_layers": len(trained), "n_samples": len(ids),
                             "test_evaluated": False, "global_selection_frozen": False,
                             "identity": identity, "identity_sha256": identity_sha, "slurm_job_id": report["slurm_job_id"],
                             "layers": trained, "resources": report["resources"], "execution": report["execution"],
                             "threadpools": report["threadpools"], "wall_seconds": report["wall_seconds"]}
                write_json(output / "preflight_summary.json", preflight)
                write_json(output / "runs" / f"{run_id}.json", report)
                return preflight
            chosen = max(trained, key=lambda item: (*_score_key(item["validation"]), -item["layer_index"]))
            selection = {"selected_layer": chosen["layer_index"], "selected_alpha": chosen["alpha"],
                         "selection_metric": "validation R2, then Spearman, then lowest layer/alpha",
                         "fit_split": "train", "selection_split": "validation",
                         "test_used_for_selection": False, "alphas": sorted(alphas),
                         "per_layer_alpha": {str(r["layer_index"]): r["alpha"] for r in trained},
                         "artifact_manifest_sha256": manifest_fingerprint(manifest), "identity_sha256": identity_sha}
            if is_ols:
                for key in ("selected_alpha", "alphas", "per_layer_alpha"):
                    selection.pop(key)
                selection.update(estimator="ols", selection_metric=identity["selection"])
            if cv is not None:
                selection.update({"protocol": probe_cv.PROTOCOL, "alpha_selection_split": "original train folds only",
                                  "alpha_selection_metric": fold_plan["alpha_selection"],
                                  "fold_plan_sha256": identity["fold_plan_sha256"],
                                  "prior_test_results_observed": cv["prior_test_results_observed"]})
            if is_mlp:
                chosen, selection = mlp_selection(trained, identity, identity_sha, manifest_fingerprint(manifest))
            # The entire selection is committed before any test feature or metric is read.
            selection_path = output / "selection.json"
            if selection_path.exists():
                if read_json(selection_path) != selection:
                    raise CorruptProbeCheckpoint("Frozen selection changed during resume")
            else:
                write_json(selection_path, selection)
            if cv is not None:
                probe_cv.export_cv_scores(output, identity_sha)
                probe_cv.export_cv_candidates(output, trained)
            else:
                for r in trained:
                    validation_rows.extend({"layer_index": r["layer_index"], **c} for c in r["candidates"])
                atomic_csv(output / "validation_candidates.csv", list(validation_rows[0]), validation_rows)
            layer_selection_rows = [{"layer_index": r["layer_index"], **({"candidate_id": r["selected_candidate_id"]} if is_mlp else {"alpha": r["alpha"]}),
                                     **r["validation"], "selected": r["layer_index"] == chosen["layer_index"]} for r in trained]
            atomic_csv(output / "validation_layers.csv", list(layer_selection_rows[0]), layer_selection_rows)
            if not evaluate_test:
                report.update({"status": "selection_frozen", "phase": "selection", "completed_layers": len(trained),
                               "evaluated_layers": 0})
                progress()
                frozen = {"status": "selection_frozen", "n_samples": len(ids), "n_layers": len(trained),
                          "selection": selection, "identity": identity, "identity_sha256": identity_sha,
                          "code_commit": identity["code_commit"], "slurm_job_id": report["slurm_job_id"],
                          "resources": report["resources"], "environment": environment_versions(),
                          "wall_seconds": report["wall_seconds"], "test_evaluated": False}
                if cv is not None:
                    frozen["preparation_seconds"] = report["preparation_seconds"]
                write_json(output / "selection_summary.json", frozen)
                write_json(output / "runs" / f"{run_id}.json", report)
                return frozen
            report["phase"] = "evaluation"
            progress()
            if is_mlp:
                seed_metrics, aggregate = evaluate_mlp(h5, ids, indices, y, chosen, selection, settings,
                    output, identity_sha, _features, stop, progress)
                summary = {'status': 'completed', 'estimator': 'mlp', 'protocol': stage7_mlp.PROTOCOL,
                    'n_samples': len(ids), 'n_layers': len(trained), 'selected_layer': chosen['layer_index'],
                    'selected_candidate_id': chosen['selected_candidate_id'], 'seed_metrics': seed_metrics,
                    'aggregate_metrics': aggregate, 'selection': selection, 'identity': identity,
                    'identity_sha256': identity_sha, 'artifact': str(Path(artifact).resolve()),
                    'code_commit': identity['code_commit'], 'slurm_job_id': report['slurm_job_id'],
                    'split_counts': {k:len(v) for k,v in indices.items()}, 'test_evaluated': True,
                    'prediction_rows': len(ids)*len(settings['seeds']), 'resources': report['resources'],
                    'execution': report['execution'], 'wall_seconds': time.monotonic()-started}
                write_json(output/'summary.json', summary)
                report.update(status='completed', completed_layers=len(trained), evaluated_seeds=len(seed_metrics))
                progress()
                write_json(output/'runs'/f'{run_id}.json', report)
                return summary
            for r in trained:
                if stop.requested:
                    raise SafeProbeStop()
                layer, position = r["layer_index"], r["position"]
                params = output / f"layer_{layer}.npz"
                prediction_path = output / "evaluation" / f"layer_{layer}.csv"
                evaluation_path = prediction_path.with_suffix(".json")
                evaluated = load_record(evaluation_path, identity_sha)
                if evaluated:
                    if (evaluated["parameter_sha256"] != digest(params) or
                            evaluated["selection_sha256"] != manifest_fingerprint(selection) or
                            digest(prediction_path) != evaluated["predictions_sha256"]):
                        raise CorruptProbeCheckpoint("Evaluation checkpoint changed")
                    rows.append(evaluated["metrics"])
                    continue
                evaluation_started = time.monotonic()
                prediction_rows = []
                row = {"layer_index": layer, "selected_alpha": r["alpha"],
                       **{f"n_{name}": len(idx) for name, idx in indices.items()},
                       **{f"train_{key}": value for key, value in r["train"].items()},
                       **{f"validation_{key}": value for key, value in r["validation"].items()}}
                for name, idx in indices.items():
                    prediction = predict_saved_probe(params, _features(h5, idx, position))
                    scores = metrics(y[idx], prediction)
                    if name == "test":
                        row.update({f"test_{key}": value for key, value in scores.items()})
                    for index, predicted in zip(idx, prediction, strict=True):
                        prediction_rows.append({"sample_id": ids[index], "split": name, "layer_index": layer,
                                                "target": y[index], "prediction": float(predicted)})
                row["selected_by_validation"] = layer == chosen["layer_index"]
                atomic_csv(prediction_path, list(prediction_rows[0]), prediction_rows)
                commit_record(evaluation_path, {"identity_sha256": identity_sha, "parameter_sha256": digest(params),
                              "selection_sha256": manifest_fingerprint(selection), "predictions_sha256": digest(prediction_path),
                              "metrics": row, "wall_seconds": time.monotonic() - evaluation_started})
                rows.append(row)
                report["evaluated_layers"] = len(rows)
                progress()
            atomic_csv(output / "layer_metrics.csv", list(rows[0]), rows)
            def all_predictions():
                for r in trained:
                    with (output / "evaluation" / f"layer_{r['layer_index']}.csv").open(encoding="utf-8", newline="") as source:
                        yield from csv.DictReader(source)
            atomic_csv(output / "predictions.csv", ["sample_id", "split", "layer_index", "target", "prediction"], all_predictions())
            summary = {"status": "completed", "n_samples": len(ids), "n_layers": len(trained),
                       "selected_layer": chosen["layer_index"], "selected_alpha": chosen["alpha"],
                       "selected_layer_metrics": next(row for row in rows if row["selected_by_validation"]),
                       "selection": selection, "environment": environment_versions(),
                       "target_definition": "natural_log(1 + citation_count)", "identity": identity,
                       "identity_sha256": identity_sha, "artifact": str(Path(artifact).resolve()),
                       "code_commit": identity["code_commit"], "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                       "resources": report["resources"], "run_id": run_id,
                       "target_validation": report["target_validation"],
                       "execution": report["execution"], "threadpools": report["threadpools"],
                       "input_provenance": {k: manifest.get(k) for k in ("data_sha256", "model", "split_settings", "plan_sha256", "target_definition")},
                       "split_counts": {name: len(idx) for name, idx in indices.items()},
                       "wall_seconds": time.monotonic() - started,
                       "layer_timing": [{k: r[k] for k in ("layer_index", "read_seconds", "wall_seconds", "candidate_times")} for r in trained]}
            if cv is not None:
                summary.update({"protocol": probe_cv.PROTOCOL, "cv": cv,
                                "fold_plan_sha256": identity["fold_plan_sha256"],
                                "cv_fold_scores": "cv_fold_scores.csv", "cv_candidates": "cv_candidates.csv",
                                "prior_test_results_observed": cv["prior_test_results_observed"],
                                "cv_std_interpretation": fold_plan["std_definition"],
                                "main_result": "test metrics for the layer selected by independent validation"})
                summary["preparation_seconds"] = report["preparation_seconds"]
                summary["layer_timing"] = [{k: r[k] for k in ("layer_index", "read_seconds", "wall_seconds",
                    "full_train_refit_seconds", "cv_fold_fit_and_score_seconds")} for r in trained]
            write_json(output / "summary.json", summary)
            report["status"] = "completed"
            report["completed_layers"] = len(trained)
            report["evaluated_layers"] = len(rows)
            progress()
            write_json(output / "runs" / f"{run_id}.json", report)
        return summary
    except SafeProbeStop:
        if cv is not None:
            probe_cv.export_cv_scores(output, identity_sha)
            probe_cv.export_cv_candidates(output, trained)
        report["status"] = "safe_stopped"
        report["completed_layers"] = len(trained)
        progress()
        write_json(output / "runs" / f"{run_id}.json", report)
        return report
    except Exception as exc:
        report["status"] = "failed"
        report["failed_layers"] = 1
        report["error"] = {"type": type(exc).__name__, "message": str(exc)}
        progress()
        write_json(output / "runs" / f"{run_id}.json", report)
        raise
