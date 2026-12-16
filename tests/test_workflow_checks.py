"""Source alignment and fail-closed checks for real/full experiment workflows."""
import copy
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

from check_hidden_states import check_hidden_states
from prevalence_guided_rag.artifacts import HiddenStateStore, build_manifest
from prevalence_guided_rag.data import load_samples, make_splits

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def artifact_config(tmp_path):
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["paper_id", "title", "year", "citations"])
        writer.writeheader()
        for i in range(20):
            writer.writerow(dict(paper_id=f"p{i:02d}", title=f"Paper {i}", year=2000 + i, citations=i * i))
    samples = load_samples(source)
    config = {"dataset": {"path": str(source), "limit": None},
              "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
              "model": {"name_or_path": "synthetic", "revision": "a" * 40},
              "extraction": {"layers": "all", "batch_size": 1, "max_prompt_tokens": 32,
                             "storage_dtype": "float32", "output": str(tmp_path / "states.h5")},
              "probe": {"alphas": [1.0], "output": str(tmp_path / "probes")}}
    splits = make_splits(samples, **config["split"])
    manifest = build_manifest(samples, splits, [0, 1], 4,
                              {"model": "synthetic", "revision_requested": "a" * 40, "n_blocks": 2},
                              {k: config["extraction"][k] for k in ("batch_size", "max_prompt_tokens", "storage_dtype")},
                              "prompt", split_settings=config["split"])
    artifact = Path(config["extraction"]["output"])
    with HiddenStateStore(artifact, samples, splits, manifest) as store:
        store.write_batch(list(range(20)), np.ones((20, 2, 4), dtype=np.float32),
                          np.full(20, 6), np.full(20, 5))
    return artifact, config


def test_complete_source_aligned_artifact_and_cli(artifact_config, tmp_path):
    artifact, config = artifact_config
    report = check_hidden_states(artifact, config, expected_count=20, require_full=True)
    assert report["hidden_states_shape"] == [20, 2, 4]
    assert report["split_counts"] == {"train": 14, "validation": 3, "test": 3}
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    result = subprocess.run([sys.executable, str(ROOT / "scripts/check_hidden_states.py"),
                             "--config", str(config_path), "--require-full"], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["status"] == "passed"


@pytest.mark.parametrize("corruption,match", [("state", "Nonfinite"), ("target", "log1p"),
                                              ("status", "Incomplete"), ("position", "positions"),
                                              ("sidecar", "Sidecar"), ("source", "fingerprint")])
def test_corruption_is_rejected(artifact_config, corruption, match):
    artifact, config = artifact_config
    if corruption == "sidecar":
        artifact.with_suffix(".splits.json").write_text("{}", encoding="utf-8")
    elif corruption == "source":
        source = Path(config["dataset"]["path"])
        source.write_text(source.read_text(encoding="utf-8").replace("Paper 0", "Different title"), encoding="utf-8")
    else:
        with h5py.File(artifact, "r+") as h5:
            if corruption == "state":
                h5["hidden_states"][0, 0, 0] = np.nan
            elif corruption == "target":
                h5["prevalence_target"][0] = 123
            elif corruption == "status":
                h5["status"][0] = "failed"
            elif corruption == "position":
                h5["last_token_indices"][0] = 3
    with pytest.raises(ValueError, match=match):
        check_hidden_states(artifact, config)


def test_full_run_rejects_subset_and_wrong_count_or_model(artifact_config):
    artifact, config = artifact_config
    with pytest.raises(ValueError, match="Full runs"):
        check_hidden_states(artifact, config, limit=10, require_full=True)
    with pytest.raises(ValueError, match="expected 50"):
        check_hidden_states(artifact, config, expected_count=50)
    changed = copy.deepcopy(config)
    changed["model"]["revision"] = "b" * 40
    with pytest.raises(ValueError, match="revision"):
        check_hidden_states(artifact, changed)


