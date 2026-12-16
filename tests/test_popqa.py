"""Plan 2 PopQA: loader, correctness rule, forward-only states plus answers, resume and scoring."""
import csv
import gzip
import json
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch

from test_prevalence_smoke import tiny_checkpoint
from prevalence_guided_rag.hidden_states import extract_last_prompt_states
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.popqa import is_correct, load_popqa, normalize
from prevalence_guided_rag.prompts import POPQA_SYSTEM, build_popqa_prompt, popqa_token_ids, prompt_fingerprint
from prevalence_guided_rag.stages import stage11_popqa
from prevalence_guided_rag.stages.stage2_extract import StopRequest, run_extraction
from prevalence_guided_rag.stages.stage11_popqa import run_popqa, score_popqa, sha256


def test_normalized_substring_rule():
    assert normalize("  Barack  Obama, Jr.! ") == "barack obama jr"
    assert is_correct("He was a Politician.", ["politician", "pol"]) == (True, "politician")
    assert is_correct("He worked for the police", ["pol"])[0] is True
    assert is_correct("He worked for the police", ["pol"], word_boundary=True)[0] is False
    assert is_correct("Paris", ["paris"]) == (True, "paris")
    assert is_correct("", ["x"]) == (False, None)


def write_tsv(path, rows):
    fields = ["id", "subj", "prop", "obj", "s_pop", "o_pop", "question", "possible_answers"]
    with open(path, "w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_loader_validates_rows(tmp_path):
    good = {"id": "1", "subj": "a", "prop": "p", "obj": "o", "s_pop": "5", "o_pop": "", "question": "Who are the authors?",
            "possible_answers": json.dumps(["x"])}
    write_tsv(tmp_path / "ok.tsv", [good, {**good, "id": "2", "s_pop": ""}])
    rows = load_popqa(tmp_path / "ok.tsv")
    assert [r["s_pop_flag"] for r in rows] == ["", "missing"] and rows[1]["o_pop"] is None
    for bad in ({"id": "1"}, {"possible_answers": "[]"}, {"question": " "}):
        write_tsv(tmp_path / "bad.tsv", [good, {**good, "id": "3", **bad}])
        with pytest.raises(ValueError):
            load_popqa(tmp_path / "bad.tsv")


@pytest.fixture
def popqa_config(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tiny_checkpoint(checkpoint)
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations"])
        for i in range(20):
            writer.writerow([f"p{i}", f"paper{i}", 2000 + i, i])
    config = {"dataset": {"path": str(source), "expected_count": 20, "limit": None},
              "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
              "model": {"name_or_path": str(checkpoint), "dtype": "float32", "device_map": "cpu",
                        "adapter": "hf_causal", "attention_backend": "eager"},
              "extraction": {"layers": "all", "batch_size": 1, "max_prompt_tokens": 256, "storage_dtype": "float32",
                             "output": str(tmp_path / "states.h5"), "plan": str(tmp_path / "plan.json")},
              "probe": {"alphas": [1.0], "output": str(tmp_path / "probes")}}
    loaded = load_model(config["model"])
    run_extraction(config, *loaded)
    data = tmp_path / "popqa.tsv"
    write_tsv(data, [{"id": str(i), "subj": "s", "prop": "author" if i % 2 else "genre", "obj": "o", "s_pop": str(10 * (i + 1)),
                      "o_pop": "1", "question": f"Who are the authors paper{i}", "possible_answers": json.dumps(["paper3", "2001"])}
                     for i in range(8)])
    config["popqa"] = {"protocol": "popqa_states_answers_v1", "data": str(data), "data_sha256": sha256(data),
                       "revision": "test", "max_new_tokens": 4, "max_prompt_tokens": 256, "storage_dtype": "float32",
                       "output": str(tmp_path / "run/popqa"), "limit": None}
    return config, loaded, tmp_path


def test_popqa_states_are_forward_only_and_resumable(popqa_config):
    config, loaded, tmp_path = popqa_config

    class StopAfterThree(StopRequest):
        calls = 0
        @property
        def requested(self):
            self.calls += 1
            return self.calls > 3
        @requested.setter
        def requested(self, value):
            pass

    assert run_popqa(config, StopAfterThree(), *loaded)["status"] == "safe_stopped"
    report = run_popqa(config, StopRequest(), *loaded)
    assert report["status"] == "completed" and report["skipped_existing"] == 3 and report["done"] == 8
    model, tokenizer, _ = loaded
    with h5py.File(tmp_path / "run/popqa/popqa_states.h5", "r") as h5:
        assert h5["hidden_states"].shape == (8, 3, 16) and set(h5["status"].asstr()[:]) == {"success"}
        ids = popqa_token_ids(tokenizer, "Who are the authors paper5")
        x = torch.tensor([ids])
        ref, _ = extract_last_prompt_states(model, x, torch.ones_like(x), [0, 1, 2])
        np.testing.assert_allclose(h5["hidden_states"][5], ref[0], rtol=1e-6)
    prompt = build_popqa_prompt(tokenizer, "Who are the authors paper5")
    assert POPQA_SYSTEM in prompt and prompt.rstrip().endswith("assistant") and "authors" not in POPQA_SYSTEM
    summary = score_popqa(config)
    assert summary["n"] == 8 and set(summary["by_prop"]) == {"author", "genre"}
    with gzip.open(summary["scored_tsv"], "rt", encoding="utf-8") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    assert len(rows) == 8 and {"correct", "correct_word_boundary", "matched_alias"} <= set(rows[0])


def test_popqa_rejects_changed_data(popqa_config):
    config, loaded, tmp_path = popqa_config
    config["popqa"]["data_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="pinned SHA256"):
        run_popqa(config, StopRequest(), *loaded)


def test_paper_prompt_fingerprint_inputs_unchanged():
    import inspect
    source = inspect.getsource(prompt_fingerprint)
    assert '"system": SYSTEM, "question": QUESTION' in source
