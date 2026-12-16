"""STEP 08 on tiny data: grouped PopQA split, PopQA-source grids, 2×2 cross evaluation, three-T comparison."""
import csv
import gzip
import json
import math

import h5py
import numpy as np
import pytest

from test_grid import grid_config, settings, write_t_scores  # noqa: F401  (fixture reuse)
from test_popqa import write_tsv
from prevalence_guided_rag.models import load_model
from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop
from prevalence_guided_rag.stages.probing.engine import train_layerwise
from prevalence_guided_rag.stages.probing.grid import run_grid
from prevalence_guided_rag.stages.stage2_extract import StopRequest
from prevalence_guided_rag.stages.stage11_popqa import run_popqa, sha256
from prevalence_guided_rag.stages.stage16_popqa_split import assign, groups_of, run_popqa_split
from prevalence_guided_rag.stages.stage17_cross_eval import run_cross_eval
from prevalence_guided_rag.stages.stage18_t_variants import run_t_variants
from prevalence_guided_rag.pr_report import auroc

N = 90


def popqa_rows():
    # Repeated subjects and one repeated question text, so grouping matters.
    return [{"id": str(i), "subj": f"s{i // 3}", "prop": "author" if i % 2 else "genre", "obj": "o", "s_pop": str(5 * i + 3),
             "o_pop": "1", "question": "Who are the authors paper7" if i in (10, 50) else f"q{i} Who are the authors paper{i % 30}",
             "possible_answers": json.dumps(["paper3"])} for i in range(N)]


def write_gz(path, fields, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as sink:
        writer = csv.DictWriter(sink, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def test_grouping_never_splits_a_group():
    rows = popqa_rows()
    group = groups_of(rows)
    assert group["10"] == group["50"]  # same question text joins two subjects
    assert group["0"] == group["1"] == group["2"]  # same subject
    split = assign(group, [.7, .15, .15], 42)
    assert split == assign(group, [.7, .15, .15], 42)  # reproducible
    for g in set(group.values()):
        assert len({split[i] for i in group if group[i] == g}) == 1
    counts = {s: sum(v == s for v in split.values()) for s in ("train", "validation", "test")}
    assert sum(counts.values()) == N and counts["train"] > counts["validation"] > 0 and counts["test"] > 0


@pytest.fixture
def step08(grid_config):  # noqa: F811
    config, tmp_path, scored = grid_config
    rows = popqa_rows()
    data = tmp_path / "popqa.tsv"
    write_tsv(data, rows)
    config["popqa"] = {"protocol": "popqa_states_answers_v1", "data": str(data), "data_sha256": sha256(data), "revision": "t",
                       "max_new_tokens": 2, "max_prompt_tokens": 256, "storage_dtype": "float32",
                       "output": str(tmp_path / "pq_run/popqa"), "limit": None}
    run_popqa(config, StopRequest(), *load_model(config["model"]))
    rng = np.random.default_rng(1)
    correct = {r["id"]: int(i % 3 == 0) for i, r in enumerate(rows)}
    write_gz(tmp_path / "scored_popqa.tsv.gz", ["id", "prop", "s_pop", "correct"],
             [{"id": r["id"], "prop": r["prop"], "s_pop": r["s_pop"], "correct": correct[r["id"]]} for r in rows])
    tvals = {r["id"]: [float(np.clip(rng.uniform(), .02, .98)) for _ in range(3)] for r in rows}
    write_gz(tmp_path / "t_popqa_scores.tsv.gz", ["id", "correct", "T_main", "T_para1", "T_para2", "logit_T_main"],
             [{"id": i, "correct": correct[i], "T_main": t[0], "T_para1": t[1], "T_para2": t[2], "logit_T_main": math.log(t[0] / (1 - t[0]))}
              for i, t in tvals.items()])
    config["popqa_split"] = {"protocol": "popqa_grouped_split_v1", "data": str(data), "data_sha256": sha256(data),
                             "scored_popqa": str(tmp_path / "scored_popqa.tsv.gz"), "t_popqa_scores": str(tmp_path / "t_popqa_scores.tsv.gz"),
                             "ratios": [.7, .15, .15], "seed": 42, "output": str(tmp_path / "split")}
    return config, tmp_path, scored


def popqa_grid(tmp_path, estimator, target, name):
    return {"protocol": "layer_grid_v1", "source": "popqa", "states": str(tmp_path / "pq_run/popqa/popqa_states.h5"),
            "split_file": str(tmp_path / "split/popqa_split.json"), "estimator": estimator, "targets": [target],
            "layers": "all", "scored": str(tmp_path / "split/popqa_targets.tsv.gz"), "output": str(tmp_path / name / "grid"), "threads": 1}


def test_split_grids_cross_eval_and_t_variants(step08):
    config, tmp_path, scored = step08
    summary = run_popqa_split(config)
    assert summary["n"] == N and sum(c["rows"] for c in summary["counts"].values()) == N
    with pytest.raises(ValueError, match="already exists"):
        run_popqa_split(config)
    # PopQA-source grids: P ridge, R L2 (with s_pop baseline comparisons), T ridge.
    for est, target, name in (("ridge", "prevalence_popqa", "pq_p"), ("logistic_l2", "correct", "pq_r"), ("ridge", "T_popqa", "pq_t")):
        c = {**config, "probe_grid": popqa_grid(tmp_path, est, target, name)}
        assert run_grid(c, ProbeStop())["status"] == "selection_frozen"
        result = run_grid(c, ProbeStop(), evaluate_test=True)["targets"][target]
        if target == "correct":
            assert "citations_only_logistic" in result["comparisons"]  # popularity baseline = log1p(s_pop) here
    with pytest.raises(ValueError, match="does not match the PopQA target"):
        run_grid({**config, "probe_grid": popqa_grid(tmp_path, "ridge", "correct", "bad")}, ProbeStop())
    # Paper-side probes and their saved PopQA transfer predictions.
    ridge = tmp_path / "paper_ridge"
    train_layerwise(config["extraction"]["output"], ridge / "probes", [0.1, 1.0, 10.0], evaluate_test=True)
    t_scores = write_t_scores(tmp_path, config["extraction"]["output"])
    for name, est, sc, targets in (("paper_r", "logistic_l2", scored, ("R_any", "R_strict")), ("paper_t", "ridge", t_scores, ("T",))):
        c = {**config, "probe_grid": {**settings(tmp_path, sc, est, targets=targets), "output": str(tmp_path / name / "grid")}}
        run_grid(c, ProbeStop())
        run_grid(c, ProbeStop(), evaluate_test=True)
    with h5py.File(config["extraction"]["output"], "r") as h5:
        pids, cites = h5["sample_ids"].asstr()[:], h5["citation_count"][:]
    base = {r["paper_id"]: r for r in csv.DictReader(gzip.open(scored, "rt"), delimiter="\t")}
    paper_scored = tmp_path / "paper_scored.tsv.gz"
    write_gz(paper_scored, ["paper_id", "split", "citation_count", "R_any", "R_strict", "recall"],
             [{**{k: base[p][k] for k in ("paper_id", "split", "R_any", "R_strict")}, "citation_count": int(c), "recall": float(base[p]["R_any"]) * .5}
              for p, c in zip(pids, cites)])
    ids = [r["id"] for r in popqa_rows()]
    for path, cols in ((tmp_path / "transfer.csv", ["p_ridge", "r_logistic_l2_R_any"]), (tmp_path / "t_transfer.csv", ["t_ridge"])):
        with open(path, "w", newline="") as sink:
            w = csv.writer(sink)
            w.writerow(["id"] + cols)
            w.writerows([[i] + [float(np.sin(k + j)) for j in range(len(cols))] for k, i in enumerate(ids)])
    config["cross_eval"] = {"protocol": "cross_eval_2x2_v1", "popqa_split_run": str(tmp_path / "split"),
                            "popqa_states": str(tmp_path / "pq_run/popqa/popqa_states.h5"), "paper_scored": str(paper_scored),
                            "paper_t_scores": str(t_scores), "transfer_predictions": str(tmp_path / "transfer.csv"),
                            "t_transfer_predictions": str(tmp_path / "t_transfer.csv"),
                            "entries": [{"family": "P", "method": "ridge", "paper_run": str(ridge), "paper_column": "p_ridge", "popqa_run": str(tmp_path / "pq_p")},
                                        {"family": "R", "method": "logistic_l2", "paper_run": str(tmp_path / "paper_r"), "paper_column": "r_logistic_l2_R_any", "popqa_run": str(tmp_path / "pq_r")},
                                        {"family": "T", "method": "ridge", "paper_run": str(tmp_path / "paper_t"), "paper_column": "t_ridge", "popqa_run": str(tmp_path / "pq_t")}],
                            "output": str(tmp_path / "cross")}
    result = run_cross_eval(config)
    by = {e["family"]: e for e in result["entries"]}
    assert set(by["P"]["matrix"]) == {"papers→papers", "papers→popqa_test", "popqa→popqa_test", "popqa→papers"}
    assert "spearman_vs_popularity" in by["P"]["matrix"]["popqa→papers"]
    assert {"auroc_R_any", "auroc_R_strict"} <= set(by["R"]["matrix"]["popqa→papers"]) and "auroc_correct" in by["R"]["matrix"]["popqa→popqa_test"]
    assert by["T"]["papers→popqa_all_rows (beside the matrix)"]["n"] == N
    assert by["R"]["matrix"]["papers→popqa_test"]["n"] == result["n_popqa_test"] < N
    # Independent check of one papers→PopQA subset cell from the CSV.
    test_ids = sorted(r["id"] for r in csv.DictReader(gzip.open(tmp_path / "split/popqa_targets.tsv.gz", "rt"), delimiter="\t") if r["split"] == "test")
    tr = {r["id"]: float(r["r_logistic_l2_R_any"]) for r in csv.DictReader(open(tmp_path / "transfer.csv"))}
    y = {r["id"]: int(r["correct"]) for r in csv.DictReader(gzip.open(tmp_path / "split/popqa_targets.tsv.gz", "rt"), delimiter="\t")}
    assert by["R"]["matrix"]["papers→popqa_test"]["auroc_correct"] == pytest.approx(auroc(np.array([y[i] for i in test_ids]), np.array([tr[i] for i in test_ids])))
    with pytest.raises(ValueError, match="already run"):
        run_cross_eval(config)
    # Three direct-T prompts.
    t_rows = [r for r in csv.DictReader(gzip.open(t_scores, "rt"), delimiter="\t") if r["split"] == "test"]
    exp_paper = auroc(np.array([int(r["R_any"]) for r in t_rows]), np.array([float(r["T_main"]) for r in t_rows]))
    pq = list(csv.DictReader(gzip.open(tmp_path / "t_popqa_scores.tsv.gz", "rt"), delimiter="\t"))
    exp_pq = auroc(np.array([int(r["correct"]) for r in pq]), np.array([float(r["T_main"]) for r in pq]))
    config["t_variants"] = {"protocol": "t_variants_v1", "paper_t_scores": str(t_scores), "paper_scored": str(paper_scored),
                            "popqa_t_scores": str(tmp_path / "t_popqa_scores.tsv.gz"), "popqa_split_run": str(tmp_path / "split"),
                            "expected_main_auroc": {"papers_test": exp_paper, "popqa_all": exp_pq}, "output": str(tmp_path / "tv")}
    tv = run_t_variants(config)
    assert set(tv["results"]) == {"papers_test", "popqa_all", "popqa_test"}
    assert set(tv["results"]["popqa_test"]["pairs"]) == {"main−para1", "main−para2", "para1−para2"}
    assert "spearman_recall" in tv["results"]["papers_test"]["per_prompt"]["main"]
    config["t_variants"]["expected_main_auroc"] = {"papers_test": exp_paper + .1}
    config["t_variants"]["output"] = str(tmp_path / "tv2")
    with pytest.raises(ValueError, match="does not reproduce"):
        run_t_variants(config)
