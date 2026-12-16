"""Versioned, ID-aligned HDF5 representation artifacts with verified resume."""
import hashlib
import importlib.metadata
import json
import math
import contextlib
import os
from pathlib import Path

import h5py
import numpy as np

from .config import PROJECT_ROOT
from .data import data_fingerprint, validate_splits

SCHEMA_VERSION = 1
SUPPORTED_SCHEMAS = {1, 2}


def validate_log1p_targets(citations, target):
    """Exact reference checks portable across NumPy/libm CPU dispatch paths.

    Keep the stored targets unchanged. Accept only an exact NumPy or scalar
    platform-libm log1p result per element, never a broad allclose tolerance.
    """
    if (citations.dtype.kind not in "iu" or target.dtype != np.dtype("float64") or
            target.shape != citations.shape or not np.isfinite(target).all()):
        raise ValueError("Invalid citation/target dtype, shape or numerics")
    numpy_reference = np.log1p(citations)
    libm_reference = np.fromiter((math.log1p(int(c)) for c in citations), dtype=np.float64, count=len(citations))
    match_numpy, match_libm = target == numpy_reference, target == libm_reference
    if not np.all(match_numpy | match_libm):
        raise ValueError("Stored target is not log1p(citation_count)")
    return {"comparison": "exact NumPy or scalar math.log1p; stored values unchanged",
            "numpy_mismatches": int(np.sum(~match_numpy)), "libm_mismatches": int(np.sum(~match_libm)),
            "max_numpy_absolute_difference": float(np.max(np.abs(target - numpy_reference), initial=0))}


def output_path(path):
    path = Path(path).resolve()
    if path.is_relative_to(PROJECT_ROOT / "upstream"):
        raise ValueError("Output must not be inside the read-only upstream directory")
    return path


def write_json(path, value):
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def environment_versions():
    versions = {}
    for package in ("numpy", "scipy", "scikit-learn", "h5py", "torch", "transformers", "accelerate", "mistral-common", "tokenizers", "huggingface-hub"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def build_manifest(samples, splits, layers, hidden_dim, provenance, extraction, prompt_hash, split_settings=None):
    return {"schema_version": SCHEMA_VERSION, "data_sha256": data_fingerprint(samples),
            "sample_ids": [s.sample_id for s in samples], "splits": splits,
            "citation_counts": [s.citation_count for s in samples],
            "split_settings": split_settings,
            "layer_indices": layers, "hidden_dim": hidden_dim, "model": provenance,
            "extraction": extraction, "prompt_sha256": prompt_hash,
            "target_definition": "natural_log(1 + citation_count)",
            "representation": "HF hidden_states[block_index + 1] at last valid prompt token",
            "pre_generation": True, "environment": environment_versions()}


class HiddenStateStore:
    def __init__(self, path, samples, splits, manifest):
        self._lock = artifact_lock(path)
        self._lock.__enter__()
        try:
            self._initialize(path, samples, splits, manifest)
        except BaseException:
            if hasattr(self, "h5") and self.h5.id.valid:
                self.h5.close()
            self._lock.__exit__(None, None, None)
            raise

    def _initialize(self, path, samples, splits, manifest):
        self.path = output_path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        validate_splits(splits, [s.sample_id for s in samples], manifest.get("schema_version") == 1)
        self.manifest = manifest
        serialized = json.dumps(manifest, sort_keys=True, ensure_ascii=False)
        shape = (len(samples), len(manifest["layer_indices"]), manifest["hidden_dim"])
        dtype = manifest["extraction"]["storage_dtype"]
        if dtype not in {"float16", "float32"}:
            raise ValueError("storage_dtype must be float16 or float32")
        sidecars = {self.path.with_suffix(".manifest.json"): manifest,
                    self.path.with_suffix(".splits.json"): splits}
        for sidecar, expected in sidecars.items():
            if sidecar.exists() and json.loads(sidecar.read_text(encoding="utf-8")) != expected:
                raise ValueError(f"Sidecar does not match requested extraction: {sidecar}")
        if self.path.exists():
            self.h5 = h5py.File(self.path, "r+")
            try:
                if self.h5.attrs.get("manifest_json") != serialized:
                    raise ValueError("Resume manifest mismatch (data/model/prompt/split/settings)")
                if self.h5["hidden_states"].shape != shape:
                    raise ValueError("Resume hidden-state shape mismatch")
                validate_metadata(self.h5)
            except Exception:
                self.h5.close()
                raise
        else:
            self.h5 = h5py.File(self.path, "w")
            self.h5.attrs["manifest_json"] = serialized
            strings = h5py.string_dtype("utf-8")
            self.h5.create_dataset("sample_ids", data=[s.sample_id for s in samples], dtype=strings)
            self.h5.create_dataset("citation_count", data=[s.citation_count for s in samples], dtype="int64")
            self.h5.create_dataset("prevalence_target", data=[s.target for s in samples], dtype="float64")
            by_id = {pid: name for name, ids in splits.items() for pid in ids}
            self.h5.create_dataset("split", data=[by_id[s.sample_id] for s in samples], dtype=strings)
            self.h5.create_dataset("layer_indices", data=manifest["layer_indices"], dtype="int64")
            self.h5.create_dataset("hidden_states", shape=shape, dtype=dtype,
                                   chunks=(1, shape[1], shape[2]), fillvalue=np.nan)
            for name in ("prompt_lengths", "last_token_indices"):
                self.h5.create_dataset(name, data=np.full(shape[0], -1, dtype=np.int64))
            self.h5.create_dataset("status", data=["pending"] * shape[0], dtype=strings)
            self.h5.create_dataset("errors", data=[""] * shape[0], dtype=strings)
            self.h5.flush()
        for path, expected in sidecars.items():
            write_json(path, expected)

    @property
    def pending_indices(self):
        return np.flatnonzero(self.h5["status"].asstr()[:] != "success").tolist()

    def write_batch(self, indices, states, prompt_lengths, last_indices):
        expected = (len(indices), *self.h5["hidden_states"].shape[1:])
        if states.shape != expected or not np.isfinite(states).all():
            raise ValueError("Invalid or nonfinite extracted hidden states")
        with np.errstate(over="ignore"):
            stored = states.astype(self.h5["hidden_states"].dtype)
        if not np.isfinite(stored).all():
            raise ValueError("Hidden states overflow storage dtype; use float32 storage")
        for row, index in enumerate(indices):
            if prompt_lengths[row] <= 0 or last_indices[row] < 0:
                raise ValueError("Invalid prompt metadata")
            self.h5["hidden_states"][index] = stored[row]
            self.h5["prompt_lengths"][index] = prompt_lengths[row]
            self.h5["last_token_indices"][index] = last_indices[row]
            self.h5["errors"][index] = ""
        # Flush representations before declaring successful rows.
        self.h5.flush()
        for index in indices:
            self.h5["status"][index] = "success"
        self.h5.flush()

    def fail_batch(self, indices, error):
        for index in indices:
            self.h5["status"][index] = "failed"
            self.h5["errors"][index] = str(error)
        self.h5.flush()

    def close(self):
        try:
            self.h5.close()
        finally:
            self._lock.__exit__(None, None, None)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def validate_metadata(h5, require_complete=False):
    manifest = json.loads(h5.attrs["manifest_json"])
    if manifest.get("schema_version") not in SUPPORTED_SCHEMAS or manifest.get("pre_generation") is not True:
        raise ValueError("Unsupported artifact or non-pre-generation representation")
    ids = h5["sample_ids"].asstr()[:].tolist()
    if ids != manifest["sample_ids"] or len(ids) != len(set(ids)):
        raise ValueError("Artifact IDs are not unique or do not match manifest")
    validate_splits(manifest["splits"], ids, manifest["schema_version"] == 1)
    if manifest["schema_version"] == 2:
        from .stages.stage1_plan import validate_plan
        plan = manifest["plan"]
        validate_plan(plan)
        if manifest["plan_sha256"] != plan["plan_sha256"]:
            raise ValueError("Artifact frozen plan mismatch")
        global_ids = plan["sample_ids"]
        positions = manifest["global_indices"]
        if len(positions) != len(ids) or any(type(i) is not int or i < 0 or i >= len(global_ids) for i in positions):
            raise ValueError("Invalid global indices")
        if [global_ids[i] for i in positions] != ids or positions != sorted(set(positions)):
            raise ValueError("Global sample alignment mismatch")
        id_set = set(ids)
        expected_splits = {name: [pid for pid in members if pid in id_set] for name, members in plan["splits"].items()}
        if manifest["splits"] != expected_splits:
            raise ValueError("Shard/subset does not inherit global splits")
        if manifest["layer_indices"] != plan["layers"] or manifest["hidden_dim"] != plan["hidden_dim"]:
            raise ValueError("Artifact architecture differs from frozen plan")
        if manifest["prompt_sha256"] != plan["prompts"]["prompt_sha256"] or manifest["extraction"] != plan["extraction"]:
            raise ValueError("Artifact protocol differs from frozen plan")
        for mk, pk in (("model", "name_or_path"), ("revision_requested", "revision"), ("dtype", "dtype"),
                       ("adapter", "adapter"), ("attention_backend", "attention_backend"),
                       ("local_checkpoint_sha256", "local_checkpoint_sha256")):
            if manifest["model"].get(mk) != plan["model"].get(pk):
                raise ValueError(f"Artifact model differs from frozen plan: {mk}")
        if plan["model"]["revision"] is not None and plan["model"]["local_checkpoint_sha256"] is None:
            if any(manifest["model"].get(k) != plan["model"]["revision"] for k in ("revision_resolved", "tokenizer_revision")):
                raise ValueError("Resolved model/tokenizer revision differs from frozen plan")
    assignment = {pid: name for name, members in manifest["splits"].items() for pid in members}
    if h5["split"].asstr()[:].tolist() != [assignment[pid] for pid in ids]:
        raise ValueError("Stored splits do not match frozen ID split")
    layers = h5["layer_indices"][:].tolist()
    if layers != manifest["layer_indices"] or len(layers) < 2 or len(layers) != len(set(layers)):
        raise ValueError("Artifact layer indices mismatch")
    shape = (len(ids), len(layers), manifest["hidden_dim"])
    if h5["hidden_states"].shape != shape:
        raise ValueError("Artifact hidden-state shape mismatch")
    if h5["hidden_states"].dtype != np.dtype(manifest["extraction"]["storage_dtype"]):
        raise ValueError("Artifact hidden-state storage dtype mismatch")
    citations = h5["citation_count"][:]
    target = h5["prevalence_target"][:]
    if len(citations) != len(ids) or np.any(citations < 0):
        raise ValueError("Invalid citation counts")
    if citations.tolist() != manifest["citation_counts"]:
        raise ValueError("Stored citation counts do not match manifest")
    validate_log1p_targets(citations, target)
    status = h5["status"].asstr()[:]
    if not set(status) <= {"pending", "success", "failed"}:
        raise ValueError("Invalid extraction status")
    for name in ("sample_ids", "citation_count", "prevalence_target", "split", "prompt_lengths", "last_token_indices", "status", "errors"):
        if h5[name].shape != (len(ids),):
            raise ValueError(f"Invalid per-sample shape: {name}")
    success = status == "success"
    lengths, positions = h5["prompt_lengths"][:], h5["last_token_indices"][:]
    if np.any(lengths[success] <= 0) or np.any(positions[success] < lengths[success] - 1):
        raise ValueError("Invalid prompt token positions/lengths")
    maximum = manifest["extraction"].get("max_prompt_tokens")
    if maximum is not None and (np.any(lengths[success] > maximum) or np.any(positions[success] >= maximum)):
        raise ValueError("Invalid prompt token positions/lengths")
    if any(h5["errors"].asstr()[:][success]):
        raise ValueError("Successful rows must have empty errors")
    if manifest["schema_version"] == 2:
        expected_lengths = np.array([manifest["plan"]["prompts"]["rows"][i]["length"] for i in manifest["global_indices"]])
        if not np.array_equal(lengths[success], expected_lengths[success]) or np.any(positions[success] != lengths[success] - 1):
            raise ValueError("Prompt positions do not match frozen right-padded token plan")
    if require_complete:
        if np.any(status != "success"):
            raise ValueError("Incomplete extraction; all samples must have success status")
        if np.any(h5["prompt_lengths"][:] <= 0) or np.any(h5["last_token_indices"][:] < 0):
            raise ValueError("Invalid prompt token positions")
    return manifest


def validate_artifact(path, require_complete=True):
    """Shared bounded-memory acceptance, used by audit, merge and CPU training."""
    path = Path(path)
    with h5py.File(path, "r") as h5:
        manifest = validate_metadata(h5, require_complete=require_complete)
        for suffix, expected in ((".manifest.json", manifest), (".splits.json", manifest["splits"])):
            if json.loads(path.with_suffix(suffix).read_text(encoding="utf-8")) != expected:
                raise ValueError(f"Sidecar mismatch: {suffix}")
        status = h5["status"].asstr()[:]
        for start in range(0, len(status), 16):
            values = h5["hidden_states"][start:start + 16]
            if not np.isfinite(values[status[start:start + 16] == "success"]).all():
                raise ValueError(f"Nonfinite hidden states in rows {start}:{start + 16}")
        counts = {name: int(np.sum(status == name)) for name in ("pending", "success", "failed")}
        return {"status": "passed" if require_complete else "audited", "counts": counts,
                "manifest": manifest, "artifact_manifest_sha256": manifest_fingerprint(manifest),
                "target_validation": validate_log1p_targets(h5["citation_count"][:], h5["prevalence_target"][:])}


def manifest_fingerprint(manifest):
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


@contextlib.contextmanager
def artifact_lock(path):
    """OS advisory lock shared by every Python HDF5 writer, including direct CLI."""
    path = output_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(str(path) + ".writer.lock", "a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0, 2)
            if handle.tell() == 0:
                handle.write(b"0")
                handle.flush()
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            if os.name == "nt":
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle, fcntl.LOCK_UN)
