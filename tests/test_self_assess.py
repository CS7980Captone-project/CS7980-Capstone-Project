"""Plan 3 self-assessment T: single-token answers, T formula, resume, validity gate, table and evaluation."""
import csv
import gzip
import json
import math

import h5py
import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from test_grid import grid_config, settings, write_t_scores  # noqa: F401  (fixture reuse)
from prevalence_guided_rag.data import Sample
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.prompts import SELF_QUESTIONS, SELF_SYSTEM, build_self_prompt, self_prompt_token_ids
from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop
from prevalence_guided_rag.stages.probing.engine import train_layerwise
from prevalence_guided_rag.stages.probing.grid import run_grid
from prevalence_guided_rag.stages.stage2_extract import StopRequest, run_extraction
from prevalence_guided_rag.stages.stage13_self_assess import (answer_token_ids, build_t_table, run_self_assess,
                                                              t_from_probs)
from prevalence_guided_rag.stages.stage14_t_eval import run_t_eval

WORDS = ["[PAD]", "[UNK]", "[EOS]", "system", "user", "assistant", "Who", "are", "the", "authors",
         "Yes", "yes", "No", "no", "Do", "you", "know", *[f"paper{i}" for i in range(30)], *[str(2000 + i) for i in range(30)]]


def yes_no_checkpoint(path):
    torch.manual_seed(7)
    backend = Tokenizer(WordLevel({w: i for i, w in enumerate(WORDS)}, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", unk_token="[UNK]", eos_token="[EOS]")
    tokenizer.chat_template = ("{% for message in messages %}{{ message['role'] + ' ' + message['content'] + ' ' }}{% endfor %}"
                               "{% if add_generation_prompt %}assistant{% endif %}")
    model = GPT2LMHeadModel(GPT2Config(vocab_size=len(WORDS), n_layer=3, n_embd=16, n_head=2, n_positions=256,
                                       pad_token_id=0, eos_token_id=2))
    model.eval()
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)


@pytest.fixture
def self_config(tmp_path):
    yes_no_checkpoint(tmp_path / "checkpoint")
    source = tmp_path / "papers.csv"
    with source.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["paper_id", "title", "year", "citations"])
        for i in range(20):
            writer.writerow([f"p{i:02}", f"paper{i}", 2000 + i, i])
    config = {"dataset": {"path": str(source), "expected_count": 20, "limit": None},
              "split": {"train": .7, "validation": .15, "test": .15, "seed": 42},
              "model": {"name_or_path": str(tmp_path / "checkpoint"), "dtype": "float32", "device_map": "cpu",
                        "adapter": "hf_causal", "attention_backend": "eager"},
              "extraction": {"layers": "all", "batch_size": 1, "max_prompt_tokens": 256, "storage_dtype": "float32",
                             "output": str(tmp_path / "states.h5"), "plan": str(tmp_path / "plan.json")},
              "probe": {"alphas": [1.0], "output": str(tmp_path / "probes")}}
    loaded = load_model(config["model"])
    run_extraction(config, *loaded)
    with h5py.File(tmp_path / "states.h5", "r") as h5:
        ids, splits = h5["sample_ids"].asstr()[:], h5["split"].asstr()[:]
    scored = tmp_path / "scored.tsv.gz"
    with gzip.open(scored, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["paper_id", "split", "citation_bin", "R_any", "R_strict"], delimiter="\t")
        writer.writeheader()
        for i, (pid, split) in enumerate(zip(ids, splits)):
            writer.writerow({"paper_id": pid, "split": split, "citation_bin": "0-2", "R_any": i % 2, "R_strict": int(i % 5 == 0)})
    config["self_assess"] = {"protocol": "self_assessment_yesno_v2", "variants": ["main", "para1", "para2"],
                             "max_prompt_tokens": 256, "min_median_mass": 1e-6, "scored": str(scored),
                             "output": str(tmp_path / "run/t")}
    return config, loaded, tmp_path


def test_float32_answer_logits_match_model_and_guard(self_config):
    from prevalence_guided_rag.stages.stage13_self_assess import score_next_token
    _, (model, tokenizer, _), _ = self_config
    tok = answer_token_ids(tokenizer)
    ids = torch.tensor([self_prompt_token_ids(tokenizer, Sample("p", "paper3", 2003, 3), "main")])
    yes, no = [tok["Yes"], tok["yes"]], [tok["No"], tok["no"]]
    assert score_next_token(model, ids, yes, no)["answer_logit_max_abs_diff"] < 1e-5
    with pytest.raises(ValueError, match="differ"):
        score_next_token(model, ids, yes, no, max_logit_diff=-1.0)


def test_t_formula():
    t, mass, logit = t_from_probs(0.6, 0.2)
    assert t == pytest.approx(0.75) and mass == pytest.approx(0.8) and logit == pytest.approx(math.log(3))
    assert t_from_probs(1.0, 0.0)[2] == pytest.approx(math.log((1 - 1e-6) / 1e-6))


def test_answer_tokens_must_be_single_known_tokens(self_config, tmp_path):
    _, (model, tokenizer, _), _ = self_config
    ids = answer_token_ids(tokenizer)
    assert set(ids) == {"Yes", "yes", "No", "no"} and len(set(ids.values())) == 4
    from test_prevalence_smoke import tiny_checkpoint
    _, plain = tiny_checkpoint(tmp_path / "plain")
    with pytest.raises(ValueError, match="single known token"):
        answer_token_ids(plain)


def test_self_prompts_are_separate_and_fixed(self_config):
    _, (_, tokenizer, _), _ = self_config
    prompt = build_self_prompt(tokenizer, Sample("p", "paper3", 2003, 9), "main")
    assert SELF_SYSTEM in prompt and "paper3" in prompt and "2003" in prompt and prompt.rstrip().endswith("assistant")
    assert "9" not in prompt.replace("2003", "")  # citation count never enters the prompt
    assert list(SELF_QUESTIONS) == ["main", "para1", "para2"]


def test_run_resumes_and_matches_a_hand_forward(self_config):
    config, loaded, tmp_path = self_config

    class StopAfterFive(StopRequest):
        calls = 0
        @property
        def requested(self):
            self.calls += 1
            return self.calls > 5
        @requested.setter
        def requested(self, value):
            pass

    assert run_self_assess(config, StopAfterFive(), *loaded)["status"] == "safe_stopped"
    report = run_self_assess(config, StopRequest(), *loaded)
    assert report["status"] == "completed" and report["skipped_existing"] == 5 and report["done"] == 60
    rows = [json.loads(l) for l in open(tmp_path / "run/t/t_answers.jsonl", encoding="utf-8")]
    assert len(rows) == 60 and len({r["key"] for r in rows}) == 60
    model, tokenizer, _ = loaded
    row = next(r for r in rows if r["sample_id"] == "p03" and r["variant"] == "para1")
    ids = self_prompt_token_ids(tokenizer, Sample("p03", "paper3", 2003, 3), "para1")
    with torch.inference_mode():
        probs = torch.softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].float(), dim=-1)
    tok = answer_token_ids(tokenizer)
    p_yes, p_no = float(probs[tok["Yes"]] + probs[tok["yes"]]), float(probs[tok["No"]] + probs[tok["no"]])
    assert row["T"] == pytest.approx(p_yes / (p_yes + p_no), rel=1e-6) and row["yes_no_mass"] == pytest.approx(p_yes + p_no, rel=1e-6)
    # float32 model: the recomputed answer logits equal the model's, so both T routes agree.
    assert row["answer_logit_max_abs_diff"] < 1e-5 and row["T_bf16"] == pytest.approx(row["T"], rel=1e-5)
    assert row["logit_T"] == pytest.approx(math.log(row["T"] / (1 - row["T"])), rel=1e-6)
    summary = build_t_table(config)
    with gzip.open(summary["t_scores_tsv"], "rt", encoding="utf-8") as source:
        table = list(csv.DictReader(source, delimiter="\t"))
    assert len(table) == 20 and {"T_main", "logit_T_main", "mass_para2", "R_any"} <= set(table[0])
    assert set(summary["spearman_between_variants"]) == {"main~para1", "main~para2", "para1~para2"}


def test_validity_gate_stops_on_low_mass(self_config):
    config, loaded, tmp_path = self_config
    config["self_assess"]["min_median_mass"] = 0.99  # the random tiny model puts little mass on Yes/No
    with pytest.raises(RuntimeError, match="Median Yes/No mass"):
        run_self_assess(config, StopRequest(), *loaded)
    progress = json.loads((tmp_path / "run/t/progress.json").read_text())
    assert progress["status"] == "failed" and progress["phase"] == "validity_gate"


def test_t_eval_end_to_end(grid_config):  # noqa: F811
    config, tmp_path, scored = grid_config
    t_scores = write_t_scores(tmp_path, config["extraction"]["output"])
    ridge = tmp_path / "p_ridge"
    train_layerwise(config["extraction"]["output"], ridge / "probes", [0.1, 1.0, 10.0], evaluate_test=True)
    runs = {}
    for name, est, scores, targets in (("r_l2", "logistic_l2", scored, ("R_any", "R_strict")), ("t_ridge", "ridge", t_scores, ("T",))):
        run = tmp_path / name
        c = {**config, "probe_grid": {**settings(tmp_path, scores, est, targets=targets), "output": str(run / "grid")}}
        run_grid(c, ProbeStop())
        run_grid(c, ProbeStop(), evaluate_test=True)
        runs[name] = str(run)
    config["t_eval"] = {"protocol": "t_eval_v1", "t_scores": str(t_scores), "r_probes": {"logistic_l2": runs["r_l2"]},
                        "t_probes": {"ridge": runs["t_ridge"]}, "p_ridge": str(ridge), "cosine_layers": [2],
                        "output": str(tmp_path / "t_eval")}
    result = run_t_eval(config)
    main = result["labels"]["R_any"]
    assert 0 <= main["T_main"]["auroc"] <= 1 and 0 <= main["T_main"]["ece"] <= 1
    assert len(main["r_probes"]["logistic_l2"]["bootstrap_vs_T_main"]["diff_ci95"]) == 2
    assert {r["variant"] for r in result["variant_sensitivity"]} == {"main", "para1", "para2"}
    assert 0 <= result["t_probes"]["ridge"]["auroc_vs_R_any"] <= 1
    assert {r["pair"] for r in result["cosines"]} == {"P~R", "P~T", "R~T"} and all(-1 <= r["cosine"] <= 1 for r in result["cosines"])
    with pytest.raises(ValueError, match="already run"):
        run_t_eval(config)
