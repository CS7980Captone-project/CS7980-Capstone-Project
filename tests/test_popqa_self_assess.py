"""Plan 2 Part 2: PopQA self-assessment T (A) and frozen T-probe transfer (B) on tiny data."""
import csv
import gzip
import json

import numpy as np
import pytest
import torch

from test_grid import grid_config, settings, write_t_scores  # noqa: F401  (fixture reuse)
from test_popqa import write_tsv
from test_self_assess import self_config, yes_no_checkpoint  # noqa: F401
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.prompts import SELF_SYSTEM, build_self_popqa_prompt, self_popqa_token_ids
from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop
from prevalence_guided_rag.stages.probing.grid import run_grid
from prevalence_guided_rag.stages.stage2_extract import StopRequest
from prevalence_guided_rag.stages.stage11_popqa import run_popqa, sha256
from prevalence_guided_rag.stages.stage13_self_assess import answer_token_ids
from prevalence_guided_rag.stages.stage15_popqa_self_assess import (build_t_popqa_table, run_popqa_self_assess,
                                                                    run_popqa_t_eval, run_popqa_t_transfer)

N = 30


def popqa_rows(n=N):
    return [{"id": str(i), "subj": "s", "prop": "author" if i % 2 else "genre", "obj": "o", "s_pop": str(3 * i + 1), "o_pop": "1",
             "question": f"Who are the authors paper{i % 30}", "possible_answers": json.dumps(["paper3"])} for i in range(n)]


def write_scored_popqa(path, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["id", "prop", "s_pop", "correct"], delimiter="\t")
        writer.writeheader()
        for i, r in enumerate(rows):
            writer.writerow({"id": r["id"], "prop": r["prop"], "s_pop": r["s_pop"], "correct": int(i % 3 == 0)})


@pytest.fixture
def popqa_self(self_config, tmp_path):  # noqa: F811
    config, loaded, _ = self_config
    data = tmp_path / "popqa.tsv"
    rows = popqa_rows()
    write_tsv(data, rows)
    scored = tmp_path / "scored_popqa.tsv.gz"
    write_scored_popqa(scored, rows)
    config["popqa_self_assess"] = {"protocol": "popqa_self_assessment_yesno_v2", "data": str(data), "data_sha256": sha256(data),
                                   "revision": "t", "variants": ["main", "para1", "para2"], "max_prompt_tokens": 256,
                                   "min_median_mass": 1e-6, "scored": str(scored), "output": str(tmp_path / "pq/t"), "limit": None}
    return config, loaded, tmp_path, rows


def test_popqa_prompt_is_separate(popqa_self):
    _, (_, tokenizer, _), _, _ = popqa_self
    prompt = build_self_popqa_prompt(tokenizer, "Who are the authors paper3", "main")
    assert SELF_SYSTEM in prompt and "paper3" in prompt and prompt.rstrip().endswith("assistant")


def test_popqa_self_assess_resumes_matches_hand_forward_and_evaluates(popqa_self):
    config, loaded, tmp_path, rows = popqa_self

    class StopAfterFour(StopRequest):
        calls = 0
        @property
        def requested(self):
            self.calls += 1
            return self.calls > 4
        @requested.setter
        def requested(self, value):
            pass

    assert run_popqa_self_assess(config, StopAfterFour(), *loaded)["status"] == "safe_stopped"
    report = run_popqa_self_assess(config, StopRequest(), *loaded)
    assert report["status"] == "completed" and report["skipped_existing"] == 4 and report["done"] == 3 * N
    answers = [json.loads(l) for l in open(tmp_path / "pq/t/t_answers.jsonl", encoding="utf-8")]
    assert len({a["key"] for a in answers}) == 3 * N
    model, tokenizer, _ = loaded
    a = next(x for x in answers if x["id"] == "5" and x["variant"] == "para2")
    ids = self_popqa_token_ids(tokenizer, rows[5]["question"], "para2")
    with torch.inference_mode():
        probs = torch.softmax(model(input_ids=torch.tensor([ids])).logits[0, -1].float(), dim=-1)
    tok = answer_token_ids(tokenizer)
    p_yes, p_no = float(probs[tok["Yes"]] + probs[tok["yes"]]), float(probs[tok["No"]] + probs[tok["no"]])
    assert a["T"] == pytest.approx(p_yes / (p_yes + p_no), rel=1e-6)
    summary = build_t_popqa_table(config)
    assert summary["n"] == N and set(summary["mean_T_main_by_prop"]) == {"author", "genre"}
    predictions = tmp_path / "predictions_popqa.csv"
    with predictions.open("w", encoding="utf-8", newline="") as sink:
        writer = csv.writer(sink)
        writer.writerow(["id", "r_logistic_l2_R_any"])
        writer.writerows([[r["id"], float(np.sin(i))] for i, r in enumerate(rows)])
    config["popqa_t_eval"] = {"protocol": "popqa_t_eval_v1", "t_popqa_scores": summary["t_popqa_scores_tsv"],
                              "transfer_predictions": str(predictions), "output": str(tmp_path / "t_eval")}
    result = run_popqa_t_eval(config)
    assert 0 <= result["T_main"]["auroc"] <= 1 and len(result["r_transfer_main"]["bootstrap_vs_T_main"]["diff_ci95"]) == 2
    assert set(result["within_relation"]["T_main"]) == {"author", "genre"} and len(result["variant_sensitivity"]) == 3
    with pytest.raises(ValueError, match="already run"):
        run_popqa_t_eval(config)


def test_popqa_validity_gate(popqa_self):
    config, loaded, _, _ = popqa_self
    config["popqa_self_assess"]["min_median_mass"] = 0.99
    with pytest.raises(RuntimeError, match="Median Yes/No mass"):
        run_popqa_self_assess(config, StopRequest(), *loaded)


def test_popqa_t_probe_transfer_reproduces_paper_then_applies(grid_config):  # noqa: F811
    config, tmp_path, _ = grid_config
    t_scores = write_t_scores(tmp_path, config["extraction"]["output"])
    run = tmp_path / "t_ridge"
    c = {**config, "probe_grid": {**settings(tmp_path, t_scores, "ridge", targets=("T",)), "output": str(run / "grid")}}
    run_grid(c, ProbeStop())
    run_grid(c, ProbeStop(), evaluate_test=True)
    data = tmp_path / "popqa.tsv"
    rows = popqa_rows()
    write_tsv(data, rows)
    popqa_run = tmp_path / "popqa_run"
    config["popqa"] = {"protocol": "popqa_states_answers_v1", "data": str(data), "data_sha256": sha256(data), "revision": "t",
                       "max_new_tokens": 2, "max_prompt_tokens": 256, "storage_dtype": "float32",
                       "output": str(popqa_run / "popqa"), "limit": None}
    run_popqa(config, StopRequest(), *load_model(config["model"]))
    table = tmp_path / "t_popqa_scores.tsv.gz"
    with gzip.open(table, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=["id", "prop", "s_pop", "correct", "T_main", "logit_T_main"], delimiter="\t")
        writer.writeheader()
        for i, r in enumerate(rows):
            t = 0.1 + 0.8 * (i % 7) / 6
            writer.writerow({"id": r["id"], "prop": r["prop"], "s_pop": r["s_pop"], "correct": int(i % 3 == 0),
                             "T_main": t, "logit_T_main": float(np.log(t / (1 - t)))})
    config["popqa_t_transfer"] = {"protocol": "popqa_t_transfer_v1", "t_popqa_scores": str(table), "popqa_run": str(popqa_run),
                                  "t_probes": {"ridge": str(run)}, "output": str(tmp_path / "t_transfer")}
    summary = run_popqa_t_transfer(config)
    (probe,) = summary["probes"]
    assert probe["main"] and probe["check"] == "exact" and -1 <= probe["spearman_vs_popqa_logit_T_main"] <= 1
    assert 0 <= probe["auroc_vs_correct"] <= 1
    rows_out = list(csv.DictReader(open(summary["predictions_csv"], encoding="utf-8")))
    assert len(rows_out) == N and "t_ridge" in rows_out[0]
    with pytest.raises(ValueError, match="already run"):
        run_popqa_t_transfer(config)
