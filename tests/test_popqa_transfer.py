"""Plan 2 transfer end to end on tiny data: restored probes must reproduce paper test scores first."""
import csv
import json
from pathlib import Path

import pytest

pytest.importorskip("nameparser")
from test_grid import grid_config, settings  # noqa: F401  (fixture reuse)
from test_popqa import write_tsv
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop
from prevalence_guided_rag.stages.probing.engine import train_layerwise
from prevalence_guided_rag.stages.probing.grid import run_grid
from prevalence_guided_rag.stages.stage2_extract import StopRequest
from prevalence_guided_rag.stages.stage11_popqa import run_popqa, score_popqa, sha256
from prevalence_guided_rag.stages.stage12_popqa_transfer import run_transfer


def test_transfer_end_to_end(grid_config):  # noqa: F811
    config, tmp_path, scored = grid_config
    ridge = tmp_path / "ridge"
    train_layerwise(config["extraction"]["output"], ridge / "probes", [0.1, 1.0, 10.0], evaluate_test=True)
    r_run = tmp_path / "rl2"
    r_config = {**config, "probe_grid": {**settings(tmp_path, scored, "logistic_l2"), "output": str(r_run / "grid")}}
    run_grid(r_config, ProbeStop())
    run_grid(r_config, ProbeStop(), evaluate_test=True)
    data = tmp_path / "popqa.tsv"
    write_tsv(data, [{"id": str(i), "subj": "s", "prop": "author" if i % 2 else "genre", "obj": "o", "s_pop": str(3 * i + 1),
                      "o_pop": "1", "question": f"Who are the authors paper{i}", "possible_answers": json.dumps(["paper3", "2001"])}
                     for i in range(60)])
    popqa_run = tmp_path / "popqa_run"
    config["popqa"] = {"protocol": "popqa_states_answers_v1", "data": str(data), "data_sha256": sha256(data), "revision": "t",
                       "max_new_tokens": 3, "max_prompt_tokens": 256, "storage_dtype": "float32",
                       "output": str(popqa_run / "popqa"), "limit": None}
    run_popqa(config, StopRequest(), *load_model(config["model"]))
    score_popqa(config)
    # Make both classes present so AUROC is defined for the tiny model's answers.
    import gzip
    path = popqa_run / "popqa/scored_popqa.tsv.gz"
    with gzip.open(path, "rt", encoding="utf-8") as source:
        rows = list(csv.DictReader(source, delimiter="\t"))
    for i, row in enumerate(rows):
        row["correct"] = "1" if i % 3 == 0 else "0"
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=list(rows[0]), delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    paper_summary = tmp_path / "paper_scored_summary.json"
    paper_summary.write_text(json.dumps({"label_rule": {"main_label": "R_any"}}))
    config["popqa_transfer"] = {"protocol": "popqa_transfer_v1", "popqa_run": str(popqa_run), "paper_scored_summary": str(paper_summary),
                                "p_probes": {"ridge": str(ridge)}, "r_probes": {"logistic_l2": str(r_run)},
                                "output": str(tmp_path / "transfer")}
    summary = run_transfer(config)
    main = [p for p in summary["probes"] if p["main"]]
    assert {(p["kind"], p["estimator"]) for p in main} == {("p", "ridge"), ("r", "logistic_l2")}
    assert all(p["check"] == "exact" for p in summary["probes"]) and len(summary["probes"]) == 3
    for p in summary["probes"]:
        assert -1 <= p["spearman_vs_log_s_pop"]["value"] <= 1 and 0 <= p["auroc_vs_correct"] <= 1
    rows = list(csv.DictReader(open(summary["predictions_csv"], encoding="utf-8")))
    assert len(rows) == 60 and {"p_ridge", "r_logistic_l2_R_any", "r_logistic_l2_R_strict"} <= set(rows[0])
    with pytest.raises(ValueError, match="already evaluated"):
        run_transfer(config)



def test_within_relation_spearman_skips_constant_scores():
    import numpy as np
    from prevalence_guided_rag.stages.stage12_popqa_transfer import within_relation_spearman
    props = np.array(["a"] * 30 + ["b"] * 30 + ["c"] * 5)
    log_pop = np.tile(np.arange(30.0), 2).tolist() + [1.0] * 5
    score = np.r_[np.arange(30.0), np.ones(30), np.arange(5.0)]  # "b" is saturated, "c" is too small
    value, skipped = within_relation_spearman(score, np.array(log_pop), props)
    assert value == 1.0 and skipped == 1
    assert within_relation_spearman(np.ones(65), np.array(log_pop), props) == (None, 2)
