"""Shared bounded per-split/per-layer representation reads."""
import numpy as np

def _features(h5, indices, position):
    # h5py fancy indices must be sorted. Read only this split and layer.
    X = h5["hidden_states"][indices, position, :].astype(np.float32)
    if not np.isfinite(X).all():
        raise ValueError("Nonfinite representation in artifact")
    return X

