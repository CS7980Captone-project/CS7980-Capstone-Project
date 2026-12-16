"""Real, randomly initialized tiny transformer; no network or GPU required."""
import csv
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import torch
import yaml
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from prevalence_guided_rag.data import Sample
from prevalence_guided_rag.hidden_states import extract_last_prompt_states, last_prompt_indices
from prevalence_guided_rag.prompts import build_prompt

ROOT = Path(__file__).resolve().parents[1]


def tiny_checkpoint(path):
    torch.manual_seed(42)
    vocabulary = {word: i for i, word in enumerate(
        ["[PAD]", "[UNK]", "[EOS]", "system", "user", "assistant", "Who", "are", "the", "authors",
         *[f"paper{i}" for i in range(30)], *[str(2000 + i) for i in range(30)]])}
    tokenizer_backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
    tokenizer_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tokenizer_backend, pad_token="[PAD]",
                                        unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}"
        "{% if add_generation_prompt %}assistant{% endif %}"
    )
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(vocabulary), n_layer=3, n_embd=16,
                                      n_head=2, n_positions=256, pad_token_id=0, eos_token_id=2))
    model.eval()
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return model, tokenizer


def test_tiny_transformer_forward_only(tmp_path):
    model, tokenizer = tiny_checkpoint(tmp_path / "checkpoint")

    def forbidden_generate(*args, **kwargs):
        raise AssertionError("Generation must never be used for P1 extraction")

    model.generate = forbidden_generate
    sample = Sample("id", "paper3", 2003, 9)
    prompt = build_prompt(tokenizer, sample)
    assert "paper3" in prompt and "assistant" == prompt.split()[-1]
    assert "9" not in prompt  # citation count is not part of the prompt
    encoded = tokenizer([prompt], add_special_tokens=False, return_tensors="pt")
    states, indices = extract_last_prompt_states(model, encoded.input_ids, encoded.attention_mask, [0, 1, 2])
    assert states.shape == (1, 3, 16)
    assert indices.tolist() == [encoded.input_ids.shape[1] - 1]
    with torch.inference_mode():
        reference = model(input_ids=encoded.input_ids, attention_mask=encoded.attention_mask,
                          output_hidden_states=True, use_cache=False)
    for position in range(3):
        np.testing.assert_allclose(states[0, position], reference.hidden_states[position + 1][0, -1].numpy())


def test_both_cli_smoke(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    tiny_checkpoint(checkpoint)
    source = tmp_path / "sample.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["paper_id", "title", "year", "citations"])
        writer.writeheader()
        for i in range(30):
            writer.writerow({"paper_id": f"id{i:02d}", "title": f"paper{i}",
                             "year": 2000 + i, "citations": i * i})
    config = {"dataset": {"path": str(source)},
              "split": {"train": 0.7, "validation": 0.15, "test": 0.15, "seed": 42},
              "model": {"name_or_path": str(checkpoint), "dtype": "float32", "device_map": "cpu"},
              "extraction": {"layers": "all", "batch_size": 4, "max_prompt_tokens": 256,
                             "storage_dtype": "float32", "output": str(tmp_path / "states.h5")},
              "probe": {"alphas": [0.1, 1.0, 10.0], "output": str(tmp_path / "probes")}}
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml.safe_dump(config), encoding="utf-8")
    for script in ("extract_hidden_states.py", "train_prevalence_probes.py"):
        result = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(config_file)],
                                capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr
    with h5py.File(tmp_path / "states.h5", "r") as h5:
        assert h5["hidden_states"].shape == (30, 3, 16)
        assert set(h5["status"].asstr()[:]) == {"success"}
        np.testing.assert_array_equal(h5["prevalence_target"][:], np.log1p(h5["citation_count"][:]))
        manifest = json.loads(h5.attrs["manifest_json"])
        assert manifest["split_settings"]["seed"] == 42
        np.testing.assert_array_equal(h5["last_token_indices"][:], h5["prompt_lengths"][:] - 1)
        split = h5["split"].asstr()[:]
        assert [(split == name).sum() for name in ("train", "validation", "test")] == [21, 4, 5]
    output = tmp_path / "probes"
    rows = list(csv.DictReader((output / "layer_metrics.csv").open(encoding="utf-8")))
    assert len(rows) == 3
    assert all({"test_r2", "test_spearman", "validation_r2", "validation_spearman"} <= row.keys() for row in rows)
    assert sum(row["selected_by_validation"] == "True" for row in rows) == 1
    summary = json.loads((output / "summary.json").read_text())
    assert summary["status"] == "completed"
    assert summary["selection"]["test_used_for_selection"] is False
    # Verify repeat extraction performs a manifest-checked resume rather than changing rows.
    result = subprocess.run([sys.executable, str(ROOT / "scripts/extract_hidden_states.py"),
                             "--config", str(config_file)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
