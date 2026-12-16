"""Atomic CPU probe checkpoints; legacy parameters need explicit external evidence."""
import contextlib
import os
import signal
import subprocess
import zipfile
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from ...artifacts import environment_versions, manifest_fingerprint, write_json
from ...config import PROJECT_ROOT

from .records import CorruptProbeCheckpoint, digest, read_json, load_record

SCHEMA = 1
SOLVER = {"solver": "lsqr", "tol": 1e-8, "fit_intercept": True, "input_dtype": "float32"}


class SafeProbeStop(Exception):
    pass


class ProbeStop:
    def __init__(self):
        self.requested = False

    def request(self, *args):
        self.requested = True

    @contextlib.contextmanager
    def signals(self):
        previous = {}
        try:
            for name in ("SIGUSR1", "SIGTERM", "SIGINT"):
                value = getattr(signal, name, None)
                if value is not None:
                    previous[value] = signal.signal(value, self.request)
            yield
        finally:
            for value, handler in previous.items():
                signal.signal(value, handler)


def code_commit(root=PROJECT_ROOT):
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def validate_parameters(path, layer, dimension, alphas):
    try:
        with np.load(path, allow_pickle=False) as saved:
            p = {name: saved[name].copy() for name in saved.files}
    except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
        raise CorruptProbeCheckpoint(f"Unreadable probe parameters {path}: {exc}") from exc
    required = {"mean", "scale", "coefficient", "intercept", "layer_index", "alpha", "input_dtype"}
    if not required <= p.keys():
        raise CorruptProbeCheckpoint(f"Missing parameter keys: {path}")
    for name in ("mean", "scale", "coefficient"):
        if p[name].dtype.kind not in "fi" or p[name].shape != (dimension,) or not np.isfinite(p[name]).all():
            raise CorruptProbeCheckpoint(f"Invalid {name} shape/numerics: {path}")
    for name in ("intercept", "layer_index", "alpha", "input_dtype"):
        if p[name].shape != ():
            raise CorruptProbeCheckpoint(f"Invalid scalar {name}: {path}")
    if p["intercept"].dtype.kind not in "fi" or p["alpha"].dtype.kind not in "fi" or p["layer_index"].dtype.kind not in "iu":
        raise CorruptProbeCheckpoint(f"Invalid scalar numeric dtype: {path}")
    if (not np.isfinite(p["intercept"]) or not np.isfinite(p["alpha"]) or
            (p["scale"] <= 0).any() or int(p["layer_index"]) != layer or
            float(p["alpha"]) not in alphas or str(p["input_dtype"]) != "float32"):
        raise CorruptProbeCheckpoint(f"Incompatible probe parameters: {path}")
    return p


def restore_model(parameters):
    scaler = StandardScaler()
    scaler.mean_, scaler.scale_ = parameters["mean"], parameters["scale"]
    scaler.n_features_in_ = len(scaler.mean_)
    # Prediction needs mean/scale only; absent legacy variance/count is not invented.
    ridge = Ridge(alpha=float(parameters["alpha"]), solver="lsqr", tol=1e-8)
    ridge.coef_, ridge.intercept_ = parameters["coefficient"], parameters["intercept"]
    ridge.n_features_in_ = len(ridge.coef_)
    return make_pipeline(scaler, ridge)


def validate_legacy_scaler(parameters, X_train):
    expected = StandardScaler().fit(X_train)
    for name, actual in (("mean", expected.mean_), ("scale", expected.scale_)):
        if not np.allclose(parameters[name], actual, rtol=1e-12, atol=1e-12):
            raise CorruptProbeCheckpoint(f"Legacy {name} does not match train-only scaler")


def make_identity(manifest, alphas, provenance=None, legacy_audit=None):
    versions = environment_versions()
    return {"schema_version": SCHEMA, "artifact_manifest_sha256": manifest_fingerprint(manifest),
            "n_samples": len(manifest["sample_ids"]), "layer_indices": manifest["layer_indices"],
            "hidden_dim": manifest["hidden_dim"], "target_definition": manifest["target_definition"],
            "alphas": sorted(alphas), "scaler": "StandardScaler(defaults), train only",
            "ridge": SOLVER, "selection": "validation R2, then Spearman, then lowest layer/alpha",
            "fit_split": "train", "selection_split": "validation", "test_used_for_selection": False,
            "code_commit": code_commit(),
            "implementation_sha256": {str(p.relative_to(PROJECT_ROOT / "src/prevalence_guided_rag")): digest(p)
                for p in sorted((PROJECT_ROOT / "src/prevalence_guided_rag/stages/probing").rglob("*.py"))},
            "numeric_environment": {name: versions[name] for name in ("numpy", "scipy", "scikit-learn", "h5py")},
            "source_provenance": provenance, "legacy_audit_sha256": manifest_fingerprint(legacy_audit) if legacy_audit else None}


def initialize_run(output, identity, resume):
    path = output / "run_identity.json"
    if path.exists():
        if not resume:
            raise ValueError("Probe output directory must be empty; use --resume for verified checkpoints")
        if read_json(path) != identity:
            raise ValueError("Probe resume identity mismatch; use a new output directory")
    else:
        if output.exists() and any(output.iterdir()):
            raise ValueError("Probe output directory must be empty; legacy files require explicit import")
        output.mkdir(parents=True, exist_ok=True)
        write_json(path, identity)
    return manifest_fingerprint(identity)


def commit_record(path, value):
    value = {**value, "status": "completed"}
    value["record_sha256"] = manifest_fingerprint(value)
    write_json(path, value)
    return value


def atomic_csv(path, fieldnames, rows):
    import csv
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        sink.flush()
        os.fsync(sink.fileno())
    temporary.replace(path)
