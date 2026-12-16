import csv
import json

import h5py
import numpy as np
import pytest
import torch

from prevalence_guided_rag.artifacts import HiddenStateStore, build_manifest, validate_metadata
from prevalence_guided_rag.data import Sample, load_samples, make_splits, validate_splits
from prevalence_guided_rag.hidden_states import extract_last_prompt_states, last_prompt_indices, resolve_layers
from prevalence_guided_rag.prevalence import metrics, predict_saved_probe, select_probe, save_probe, train_layerwise


@pytest.mark.parametrize("mask,expected", [([[1, 1, 0], [1, 0, 0]], [1, 0]),
                                           ([[0, 1, 1], [0, 0, 1]], [2, 2]),
                                           ([[1, 1, 1]], [2])])
def test_last_token_padding(mask, expected):
    assert last_prompt_indices(torch.tensor(mask)).tolist() == expected


def test_padding_values_match_manual_index():
    class Model(torch.nn.Module):
        def forward(self, input_ids, attention_mask, **kwargs):
            assert kwargs["output_hidden_states"] is True and kwargs["use_cache"] is False
            states = input_ids.float().unsqueeze(-1).repeat(1, 1, 4)
            from types import SimpleNamespace
            return SimpleNamespace(hidden_states=(states, states + 10, states + 20))

        def generate(self, *args, **kwargs):
            raise AssertionError("Cannot generate")

    ids = torch.tensor([[0, 5, 6], [7, 8, 0]])
    mask = torch.tensor([[0, 1, 1], [1, 1, 0]])
    states, positions = extract_last_prompt_states(Model(), ids, mask, [0, 1])
    assert positions.tolist() == [2, 1]
    np.testing.assert_array_equal(states[:, :, 0], [[16, 26], [18, 28]])


@pytest.mark.parametrize("mask", [[[0, 0]], [[1, 2]], []])
def test_invalid_masks(mask):
    with pytest.raises(ValueError):
        last_prompt_indices(torch.tensor(mask))


def test_targets_and_splits():
    for count in (0, 2, 9):
        assert Sample("id", "title", 2000, count).target == np.log1p(count)
    samples = [Sample(str(i), "title", 2000, i) for i in range(40)]
    split = make_splits(samples)
    assert split == make_splits(list(reversed(samples)))
    validate_splits(split, [s.sample_id for s in samples])
    bad = {name: ids.copy() for name, ids in split.items()}
    bad["test"][0] = bad["train"][0]
    with pytest.raises(ValueError, match="overlap"):
        validate_splits(bad, [s.sample_id for s in samples])


@pytest.mark.parametrize("bad_count", ["", "-1", "NaN", "inf", "2.5"])
def test_invalid_citations(tmp_path, bad_count):
    source = tmp_path / "sample.csv"
    with source.open("w", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations"])
        writer.writerow(["id", "title", 2000, bad_count])
    with pytest.raises(ValueError):
        load_samples(source)


@pytest.mark.parametrize("selection", [[0], [0, 0], [-1, 1], [0, 3], [0, True]])
def test_invalid_layer_selection(selection):
    with pytest.raises(ValueError):
        resolve_layers(selection, 3)


def synthetic_artifact(path, perturb_test=False):
    samples = [Sample(f"s{i:02d}", "title", 2000, i * i) for i in range(40)]
    split = make_splits(samples)
    if perturb_test:
        samples = [Sample(s.sample_id, s.title, s.year, s.citation_count + 10000)
                   if s.sample_id in split["test"] else s for s in samples]
    rng = np.random.default_rng(7)
    states = rng.normal(size=(40, 3, 8)).astype(np.float32)
    if perturb_test:
        for i, sample in enumerate(samples):
            if sample.sample_id in split["test"]:
                states[i] += 1000
    manifest = build_manifest(samples, split, [0, 1, 2], 8, {"model": "synthetic"},
                              {"storage_dtype": "float32"}, "prompt")
    with HiddenStateStore(path, samples, split, manifest) as store:
        store.write_batch(list(range(40)), states, np.full(40, 6), np.full(40, 5))
    return samples, split, manifest


def test_test_set_cannot_affect_selection_or_fit(tmp_path, monkeypatch):
    first = tmp_path / "first.h5"
    second = tmp_path / "second.h5"
    synthetic_artifact(first)
    synthetic_artifact(second, perturb_test=True)
    import prevalence_guided_rag.prevalence as module
    original = module._features

    def guarded_read(h5, indices, position):
        split_names = set(h5["split"].asstr()[indices])
        if "test" in split_names:
            assert (current_output / "selection.json").exists(), "Test read before freezing selection"
        return original(h5, indices, position)

    monkeypatch.setattr(module, "_features", guarded_read)
    current_output = tmp_path / "first"
    summary1 = train_layerwise(first, current_output, [0.1, 1, 10])
    current_output = tmp_path / "second"
    summary2 = train_layerwise(second, current_output, [0.1, 1, 10])
    assert summary1["selected_layer"] == summary2["selected_layer"]
    assert summary1["selection"]["per_layer_alpha"] == summary2["selection"]["per_layer_alpha"]
    for layer in range(3):
        with np.load(tmp_path / "first" / f"layer_{layer}.npz") as a, np.load(tmp_path / "second" / f"layer_{layer}.npz") as b:
            for key in a.files:
                np.testing.assert_array_equal(a[key], b[key])


def test_scaler_train_only_and_saved_probe(tmp_path):
    rng = np.random.default_rng(42)
    X_train = rng.normal(size=(25, 7)).astype(np.float32)
    X_validation = np.full((8, 7), 100, dtype=np.float32)
    y_train = X_train[:, 0] * 3
    (model, alpha, _), _ = select_probe(X_train, y_train, X_validation, np.arange(8), [1.0])
    np.testing.assert_allclose(model.named_steps["standardscaler"].mean_, X_train.mean(axis=0, dtype=np.float64))
    save_probe(tmp_path / "probe.npz", model, 1, alpha)
    np.testing.assert_allclose(predict_saved_probe(tmp_path / "probe.npz", X_train), model.predict(X_train), atol=1e-6)


def test_resume_and_incomplete_rejection(tmp_path):
    path = tmp_path / "states.h5"
    samples, split, manifest = synthetic_artifact(path)
    with HiddenStateStore(path, samples, split, manifest) as store:
        assert store.pending_indices == []
    different = {**manifest, "prompt_sha256": "different"}
    with pytest.raises(ValueError, match="match"):
        HiddenStateStore(path, samples, split, different)
    with h5py.File(path, "r+") as h5:
        h5["status"][0] = "failed"
    with pytest.raises(ValueError, match="Incomplete"):
        train_layerwise(path, tmp_path / "probes", [1.0])


def test_undefined_metrics_are_explicit():
    result = metrics(np.ones(5), np.arange(5))
    assert result["r2"] is None and result["spearman"] is None
    assert result["r2_status"] == "constant_target"
