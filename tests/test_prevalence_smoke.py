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


