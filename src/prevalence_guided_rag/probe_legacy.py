"""Recover legacy candidates from recorded source evidence, never file existence alone."""
from pathlib import Path

from .artifacts import environment_versions, manifest_fingerprint, write_json
from .config import load_config, resolve_path
from .probe_checkpoints import (CorruptProbeCheckpoint, code_commit, digest, read_json,
                                validate_parameters)


def audit_legacy_parameters(config, manifest, destination):
    source = config["probe_source"]
    root = Path(source["checkout"]).resolve()
    if code_commit(root) != source["code_commit"]:
        raise ValueError("Legacy checkout commit changed")
    implementation = root / "src/prevalence_guided_rag/prevalence.py"
    if digest(implementation) != source["implementation_sha256"]:
        raise ValueError("Legacy training implementation changed")
    budget = read_json(root / "outputs/budgeted/summary.json")
    if (budget["status"] != "completed" or budget["commit"] != source["code_commit"] or
            budget["slurm_job_id"] != source["gpu_job_id"]):
        raise ValueError("Legacy GPU run provenance mismatch")
    accepted = budget["full"]["qwen32"]
    fingerprint = manifest_fingerprint(manifest)
    if accepted["status"] != "passed" or accepted["artifact_manifest_sha256"] != fingerprint:
        raise ValueError("Legacy acceptance manifest mismatch")
    selected = budget["selected"]["qwen32"]
    selected_path = Path(selected["config"])
    if digest(selected_path) != selected["config_sha256"]:
        raise ValueError("Legacy selected configuration changed")
    old = load_config(selected_path)
    if (old["probe"]["alphas"] != config["probe"]["alphas"] or old["model"] != config["model"] or
            old["split"] != config["split"] or old["dataset"]["expected_count"] != config["dataset"]["expected_count"]):
        raise ValueError("Legacy model/split/alpha protocol mismatch")
    if ((root / old["extraction"]["output"]).resolve() != resolve_path(config["extraction"]["output"]) or
            (root / old["dataset"]["path"]).resolve() != resolve_path(config["dataset"]["path"])):
        raise ValueError("Legacy artifact/dataset path mismatch")
    stdout_path, stderr_path = Path(source["stdout"]), Path(source["stderr"])
    stdout, stderr = stdout_path.read_text(), stderr_path.read_text()
    if (source["code_commit"] not in stdout or f"Job: {source['cpu_job_id']} | Partition: short" not in stdout or
            fingerprint not in stdout or str(selected_path) not in stdout or
            f"JOB {source['cpu_job_id']} " not in stderr or "DUE TO TIME LIMIT" not in stderr):
        raise ValueError("Legacy CPU job/log/input evidence mismatch")
    environment_path = Path(source["environment"])
    old_versions = dict(line.strip().split("==", 1) for line in environment_path.read_text().splitlines() if "==" in line)
    versions = environment_versions()
    numeric_packages = ("numpy", "scipy", "scikit-learn", "h5py")
    compatible = all(old_versions.get(name) == versions[name] for name in numeric_packages)
    directory = (root / old["probe"]["output"]).resolve()
    expected_layers = source["expected_layers"]
    actual = {int(p.stem.split("_")[1]) for p in directory.glob("layer_*.npz")}
    if actual != set(expected_layers):
        raise ValueError("Legacy parameter inventory changed; re-audit before import")
    audit = {"schema_version": 1, "status": "audited", "source_kind": "external_job_log_and_frozen_source",
             "limitations": "Legacy NPZ has no embedded artifact identity or discarded alpha scores. Source links are reconstructed from observed logs/config/implementation; train scaler is checked before reuse; missing candidates are refitted.",
             "source_commit": source["code_commit"], "cpu_job_id": source["cpu_job_id"],
             "gpu_job_id": source["gpu_job_id"], "auditor_commit": code_commit(),
             "artifact_manifest_sha256": fingerprint, "alphas": sorted(config["probe"]["alphas"]),
             "implementation_sha256": digest(implementation), "source_config_sha256": digest(selected_path),
             "evidence_sha256": {str(p): digest(p) for p in (stdout_path, stderr_path, environment_path)},
             "old_numeric_environment": {k: old_versions.get(k) for k in numeric_packages},
             "current_numeric_environment": {k: versions[k] for k in numeric_packages},
             "parameters": {}, "rejected": []}
    for layer in expected_layers:
        path = directory / f"layer_{layer}.npz"
        try:
            if not compatible:
                raise CorruptProbeCheckpoint("Numeric environment differs; refit all alpha candidates for this layer")
            p = validate_parameters(path, layer, manifest["hidden_dim"], audit["alphas"])
            audit["parameters"][str(layer)] = {"path": str(path), "sha256": digest(path),
                                               "alpha": float(p["alpha"]), "layer_index": layer,
                                               "dtypes": {k: str(p[k].dtype) for k in ("mean", "scale", "coefficient", "intercept")}}
        except CorruptProbeCheckpoint as exc:
            audit["rejected"].append({"layer_index": layer, "reason": str(exc)})
    destination = Path(destination)
    if destination.exists() and read_json(destination) != audit:
        raise ValueError("Legacy audit changed during resume")
    write_json(destination, audit)
    return audit
