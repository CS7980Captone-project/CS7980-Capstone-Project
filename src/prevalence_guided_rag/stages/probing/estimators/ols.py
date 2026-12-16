"""Explicit float64 SVD least squares in train-standardized coordinates."""
import os
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq

PROTOCOL = {"estimator": "ols", "solver": "scipy.linalg.lstsq:gelsd", "input_dtype": "float64",
            "rcond_rule": "max(n_train,n_features)*eps(float64)", "fit_intercept": True,
            "minimum_norm_coordinates": "centered train-standardized features",
            "scaler": "StandardScaler(defaults), train only"}


class OLSProbe:
    def fit(self, X, y):
        from sklearn.preprocessing import StandardScaler
        X, y = np.asarray(X, dtype=np.float64), np.asarray(y, dtype=np.float64)
        if X.ndim != 2 or y.shape != (len(X),) or len(X) < 2 or X.shape[1] < 1:
            raise ValueError("OLS requires a matrix and one target per training row")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("OLS requires finite inputs")
        self.scaler = StandardScaler().fit(X)
        Z = self.scaler.transform(X)
        self.rcond_ = max(Z.shape) * np.finfo(np.float64).eps
        self.offset_ = Z.mean(axis=0)
        target_mean = y.mean()
        A, b = Z - self.offset_, y - target_mean
        self.coef_, _, self.rank_, self.singular_ = lstsq(
            A, b, cond=self.rcond_, lapack_driver="gelsd", check_finite=True)
        self.intercept_ = float(target_mean - self.offset_ @ self.coef_)
        if not np.isfinite(self.coef_).all() or not np.isfinite(self.intercept_):
            raise ValueError("Nonfinite OLS solution")
        s = self.singular_
        residual = A @ self.coef_ - b
        self.diagnostics_ = {"effective_rank": int(self.rank_), "n_train": len(X), "n_features": X.shape[1],
                             "rcond": self.rcond_, "absolute_cutoff": float(self.rcond_ * s[0]),
                             "singular_max": float(s[0]), "singular_min": float(s[-1]),
                             "condition_all": float(s[0] / s[-1]) if s[-1] > 0 else None,
                             "condition_retained": float(s[0] / s[self.rank_-1]) if self.rank_ else None,
                             "residual_sse": float(residual @ residual), "residual_norm": float(np.linalg.norm(residual)),
                             "coefficient_norm": float(np.linalg.norm(self.coef_)),
                             "constant_columns": int(np.count_nonzero(self.scaler.var_ == 0))}
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.coef_) or not np.isfinite(X).all():
            raise ValueError("Invalid OLS prediction inputs")
        return self.scaler.transform(X) @ self.coef_ + self.intercept_


def save(path, model, layer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as sink:
        np.savez(sink, estimator="ols", input_dtype="float64", layer_index=layer,
                 mean=model.scaler.mean_, scale=model.scaler.scale_, variance=model.scaler.var_,
                 coefficient=model.coef_, intercept=model.intercept_, singular_values=model.singular_,
                 effective_rank=model.rank_, rcond=model.rcond_, solver=PROTOCOL["solver"])
        sink.flush()
        os.fsync(sink.fileno())
    temporary.replace(path)


def validate(path, layer, dimension):
    from ..checkpoints import CorruptProbeCheckpoint
    try:
        with np.load(path, allow_pickle=False) as saved:
            p = {name: saved[name].copy() for name in saved.files}
        if any(p[name].shape != () for name in ("estimator", "input_dtype", "layer_index", "intercept", "effective_rank", "rcond", "solver")):
            raise ValueError("Invalid OLS scalar")
        if str(p["estimator"]) != "ols" or str(p["input_dtype"]) != "float64" or str(p["solver"]) != PROTOCOL["solver"] or int(p["layer_index"]) != layer:
            raise ValueError("OLS parameter identity mismatch")
        for name in ("mean", "scale", "variance", "coefficient"):
            if p[name].shape != (dimension,) or p[name].dtype != np.float64 or not np.isfinite(p[name]).all():
                raise ValueError("Invalid OLS vector")
        if (p["scale"] <= 0).any() or (p["variance"] < 0).any() or not np.isfinite(p["intercept"]) or not np.isfinite(p["rcond"]) or p["rcond"] <= 0:
            raise ValueError("Invalid OLS numeric parameters")
        s = p["singular_values"]
        if s.ndim != 1 or len(s) < 1 or len(s) > dimension or not np.isfinite(s).all() or (s < 0).any() or (np.diff(s) > 0).any():
            raise ValueError("Invalid singular values")
        if not 0 <= int(p["effective_rank"]) <= len(s):
            raise ValueError("Invalid effective rank")
        return p
    except (OSError, ValueError, KeyError, EOFError) as exc:
        raise CorruptProbeCheckpoint(f"Invalid OLS parameters {path}: {exc}") from exc


def restore(p):
    from sklearn.preprocessing import StandardScaler
    model = OLSProbe()
    model.scaler = StandardScaler()
    model.scaler.mean_, model.scaler.scale_, model.scaler.var_ = p["mean"], p["scale"], p["variance"]
    model.scaler.n_features_in_ = len(p["mean"])
    model.coef_, model.intercept_ = p["coefficient"], float(p["intercept"])
    model.rank_, model.singular_, model.rcond_ = int(p["effective_rank"]), p["singular_values"], float(p["rcond"])
    return model
