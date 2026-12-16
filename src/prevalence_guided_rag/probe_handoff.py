"""Build a probe hand-off package for downstream use (e.g. a RAG retrieval gate) from frozen AICR artifacts.

Reads saved probe parameters, saved predictions and stored hidden states only: no fitting, no selection, no model
weights (the tokenizer alone is loaded to render example prompts). Every exported probe is re-applied to the stored
states and compared row by row with the predictions the frozen run saved.

    python -m prevalence_guided_rag.probe_handoff --runs RUNS --artifact PAPER_H5 --hf-home HF_CACHE --output DIR
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import shutil
import sys
import tarfile
from pathlib import Path

import numpy as np

MODEL, REVISION = "Qwen/Qwen3-32B", "9216db5781bf21249d130ec9da846c4624c16137"
POPQA_STATES = "qwen32-popqa-full-20261104/popqa/popqa_states.h5"
POPQA_ANSWERS = "qwen32-popqa-full-20261104/popqa/answers.jsonl"
POPQA_SPLIT = "qwen32-popqa-split-20261112/split"
CROSS = "qwen32-cross-eval-all-20261113/cross_eval/cross_eval_summary.json"
SAMPLE_N = 8

# name, family, domain, kind, run, target (grid) ; the paper P Ridge is an engine run with its own layout.
PROBES = [
    ("R_popqa_correct", "R", "popqa", "logistic", "qwen32-popqa-r-l2-20261112", "correct"),
    ("R_papers_R_any", "R", "papers", "logistic", "qwen32-r-logistic-l2-20261104", "R_any"),
    ("P_popqa", "P", "popqa", "ridge", "qwen32-popqa-p-ridge-20261112", "prevalence_popqa"),
    ("P_papers", "P", "papers", "ridge", "qwen32-fixed-ridge-20261029-continue01", None),
    ("T_popqa", "T", "popqa", "ridge", "qwen32-popqa-t-ridge-20261112", "T_popqa"),
    ("T_papers", "T", "papers", "ridge", "qwen32-t-ridge-fp32-20261105", "T"),
]
OUTPUT_MEANING = {
    "R_popqa_correct": "P(model's own greedy answer to the PopQA question is correct)  [sigmoid score]",
    "R_papers_R_any": "P(model's own greedy author list names at least one true author)  [sigmoid score]",
    "P_popqa": "predicted log1p(s_pop), s_pop = subject's Wikipedia monthly page views  [regression]",
    "P_papers": "predicted log1p(citation_count) of the paper  [regression]",
    "T_popqa": "predicted logit T = logsumexp(Yes logits) - logsumexp(No logits) for 'Do you know the correct answer to the following question? ...'  [regression]",
    "T_papers": "predicted logit T = logsumexp(Yes logits) - logsumexp(No logits) for 'Do you know the authors of the paper titled ...?'  [regression]",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_rows(path, delimiter=","):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter=delimiter))


def frozen_record(run):
    rec = read_json(run / "run.json")
    require(rec["record_sha256"] == fingerprint({k: v for k, v in rec.items() if k != "record_sha256"}), f"run record hash: {run}")
    require(digest(run / "config.json") == rec["config_sha256"], f"config changed: {run}")
    jobs = []
    for p in sorted((run / "logs").glob("stage*.json")):
        r = read_json(p)
        if "slurm" in r:
            jobs.append({"job_id": r["slurm"].get("SLURM_JOB_ID"), "status": r.get("status"), "exit_code": r.get("exit_code"),
                         "started_utc": r.get("started_utc")})
    jobs.sort(key=lambda j: j["started_utc"] or "")
    return rec, jobs


def locate(name, kind, run, target):
    """Frozen choice, parameter file, saved predictions (id -> (split, label, score)) for one probe."""
    if target is None:  # paper P Ridge, engine layout
        summary = read_json(run / "probes/summary.json")
        sel = summary["selection"]
        require(sel["test_used_for_selection"] is False, f"{name}: test used")
        layer, alpha = summary["selected_layer"], summary["selected_alpha"]
        params = run / f"probes/layer_{layer}.npz"
        with np.load(params, allow_pickle=False) as z:
            require(int(z["layer_index"]) == layer and float(z["alpha"]) == alpha, f"{name}: parameter file is not the frozen choice")
        rows = read_rows(run / f"probes/evaluation/layer_{layer}.csv")
        preds = {r["sample_id"]: (r["split"], float(r["target"]), float(r["prediction"])) for r in rows if int(r["layer_index"]) == layer}
        choice = {"selected_layer": layer, "alpha": alpha, "selection_rule": sel["selection_metric"], "selection_split": sel["selection_split"]}
        return choice, params, preds
    sel_doc, identity = read_json(run / "grid/selection.json"), read_json(run / "grid/identity.json")
    require(sel_doc["status"] == "selection_frozen", f"{name}: selection not frozen")
    sel = sel_doc["selections"][target]
    require(sel["test_used_for_selection"] is False, f"{name}: test used")
    require(sel_doc["identity_sha256"] == fingerprint(identity), f"{name}: identity fingerprint")
    summary = read_json(run / "grid/summary.json")
    require((summary["targets"][target]["selected_layer"], summary["targets"][target]["selected_candidate"])
            == (sel["selected_layer"], sel["selected_candidate"]), f"{name}: test summary not at frozen choice")
    cand = {c["id"]: c for c in identity["candidates"]}[sel["selected_candidate"]]
    params = run / f"grid/fits/{target}/layer_{sel['selected_layer']}/{sel['selected_candidate']}/seed_0/parameters.npz"
    complete = read_json(params.parent / "complete.json")
    require(complete.get("status") == "completed", f"{name}: fit record not completed")
    rows = read_rows(run / f"grid/predictions_{target}.csv")
    preds = {r["paper_id"]: (r["split"], float(r["y"]), float(r["score_mean"])) for r in rows}
    choice = {"selected_layer": sel["selected_layer"], "candidate": sel["selected_candidate"],
              **{k: v for k, v in cand.items() if k != "id"}, "selection_rule": identity["metric"],
              "selection_split": identity["selection_split"], "validation": sel["validation"]}
    return choice, params, preds


def apply_original(kind, params, X):
    """The frozen code paths: logistic in float64 + expit; Ridge via predict_saved_probe (float32 input)."""
    with np.load(params, allow_pickle=False) as p:
        if kind == "logistic":
            z = ((np.asarray(X, np.float64) - p["mean"]) / p["scale"]) @ p["coefficient"] + p["intercept"][0]
            return 1.0 / (1.0 + np.exp(-z))
        s = np.asarray(X, dtype=np.float32).copy()
        s -= p["mean"]
        s /= p["scale"]
        return s @ p["coefficient"] + p["intercept"]


def apply_export(probe, X):
    """What apply_probe.py does: float64 throughout."""
    z = ((np.asarray(X, np.float64) - probe["mean"]) / probe["scale"]) @ probe["coefficient"] + float(probe["intercept"])
    return 1.0 / (1.0 + np.exp(-z)) if str(probe["kind"]) == "logistic" else z


def load_layers(h5_path, id_key, layers):
    import h5py
    with h5py.File(h5_path, "r") as h:
        ids = h[id_key].asstr()[:].tolist()
        require(set(h["status"].asstr()[:].tolist()) == {"success"}, f"non-success rows in {h5_path}")
        require(h["layer_indices"][:].tolist() == list(range(64)), "layer_indices are not 0..63")
        pos = sorted(set(layers))
        out = np.empty((len(ids), len(pos), h["hidden_states"].shape[2]), dtype=np.float16)
        for i in range(0, len(ids), 512):
            out[i:i + 512] = h["hidden_states"][i:i + 512][:, pos, :]
        lengths = h["prompt_lengths"][:]
    return ids, {l: k for k, l in enumerate(pos)}, out, lengths


def metrics(kind, y, s):
    from sklearn.metrics import average_precision_score, r2_score, roc_auc_score
    from scipy.stats import spearmanr
    if kind == "logistic":
        return {"auroc": float(roc_auc_score(y.astype(int), s)), "ap": float(average_precision_score(y.astype(int), s)),
                "n": int(len(y)), "positives": int(y.sum())}
    return {"r2": float(r2_score(y, s)), "spearman": float(spearmanr(y, s).statistic), "n": int(len(y))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--artifact", required=True, help="paper hidden_states.h5")
    ap.add_argument("--popqa-data", required=True, help="PopQA test.tsv used for the states")
    ap.add_argument("--hf-home", required=True)
    ap.add_argument("--repo", required=True, help="repository root (apply_probe.py template and prompts.py)")
    ap.add_argument("--output", required=True)
    args = ap.parse_args(argv)
    runs, out = Path(args.runs), Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    for d in ("probes", "selftest", "ids", "prompts"):
        (out / d).mkdir()
    checks, record = [], {"model": MODEL, "revision": REVISION, "probes": {}, "inputs": {}}

    def check(ok, label):
        require(ok, label)
        checks.append(label)

    # 1. Locate frozen probes.
    found = {}
    for name, fam, dom, kind, run_name, target in PROBES:
        run = runs / run_name
        rec, jobs = frozen_record(run)
        check(bool(jobs) and all(j["exit_code"] == 0 for j in jobs) and jobs[-1]["status"] in ("stage_completed", "completed"),
              f"{name}: job receipts exit 0, last one completed")
        choice, params, preds = locate(name, kind, run, target)
        found[name] = (fam, dom, kind, run, choice, params, preds, rec, jobs)
        record["inputs"][str(params)] = digest(params)
    # 2. Stored states, one pass per file over the layers needed.
    need = {"popqa": [f[4]["selected_layer"] for f in found.values() if f[1] == "popqa"],
            "papers": [f[4]["selected_layer"] for f in found.values() if f[1] == "papers"]}
    states = {"popqa": load_layers(runs / POPQA_STATES, "ids", need["popqa"]),
              "papers": load_layers(args.artifact, "sample_ids", need["papers"])}
    record["inputs"][str(runs / POPQA_STATES)] = "not hashed (9 GB); identity via run records"
    # 3. Export and verify every probe on every saved row.
    summary_rows = []
    cross = {(e["family"], e["method"]): e for e in read_json(runs / CROSS)["entries"]}
    for name, (fam, dom, kind, run, choice, params, preds, rec, jobs) in found.items():
        ids, where, X3, _ = states[dom]
        layer = choice["selected_layer"]
        X = X3[:, where[layer], :]
        check(sorted(preds) == sorted(ids), f"{name}: saved predictions cover every stored row")
        order = [preds[i] for i in ids]
        saved = np.array([p[2] for p in order])
        with np.load(params, allow_pickle=False) as p:
            probe = {"kind": np.array(kind), "family": np.array(fam), "domain": np.array(dom),
                     "mean": np.asarray(p["mean"], np.float64), "scale": np.asarray(p["scale"], np.float64),
                     "coefficient": np.asarray(p["coefficient"], np.float64).ravel(),
                     "intercept": np.asarray(p["intercept"], np.float64).reshape(()),
                     "our_layer": np.array(layer), "hf_hidden_states_index": np.array(layer + 1)}
        check(probe["mean"].shape == probe["scale"].shape == probe["coefficient"].shape == (5120,), f"{name}: 5120-dim parameters")
        orig = apply_original(kind, params, X)
        exp = apply_export(probe, X)
        d_orig, d_exp = float(np.max(np.abs(orig - saved))), float(np.max(np.abs(exp - saved)))
        tol_orig, tol_exp = (1e-9, 1e-9) if kind == "logistic" else (1e-4, 1e-4)
        check(d_orig <= tol_orig, f"{name}: frozen code path reproduces saved predictions (max |diff| {d_orig:.2e})")
        check(d_exp <= tol_exp, f"{name}: exported float64 probe reproduces saved predictions (max |diff| {d_exp:.2e})")
        test = np.array([p[0] == "test" for p in order])
        y = np.array([p[1] for p in order])
        m_saved, m_exp = metrics(kind, y[test], saved[test]), metrics(kind, y[test], exp[test])
        key = "auroc" if kind == "logistic" else "spearman"
        check(abs(m_saved[key] - m_exp[key]) < 1e-6, f"{name}: test {key} unchanged with exported probe")
        np.savez(out / "probes" / f"{name}.npz", **probe)
        method = "logistic_l2" if kind == "logistic" else "ridge"
        e = cross[(fam, method)]
        other = "papers→popqa_test" if dom == "papers" else "popqa→papers"
        tkey = {"P": "spearman_vs_popularity", "T": "spearman_vs_logit_T",
                "R": "auroc_correct" if dom == "papers" else "auroc_R_any"}[fam]
        meta = {"name": name, "family": fam, "trained_on": dom, "kind": kind, "output": OUTPUT_MEANING[name],
                "our_layer_0based": layer, "hf_hidden_states_index": layer + 1, **{k: v for k, v in choice.items()},
                "scaler": "StandardScaler fitted on the training split only (mean, scale = population std)",
                "formula": ("sigmoid(((x - mean) / scale) @ coefficient + intercept)" if kind == "logistic"
                            else "((x - mean) / scale) @ coefficient + intercept"),
                "test_in_domain": m_saved,
                "transfer": {"cell": other, "metric": tkey, "value": e["matrix"][other][tkey]},
                "max_abs_diff_vs_saved": {"frozen_code_path": d_orig, "exported_float64": d_exp},
                "source_run": run.name, "code_commit": rec["code_commit"], "jobs": jobs,
                "parameter_file_sha256": digest(params)}
        (out / "probes" / f"{name}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        record["probes"][name] = meta
        summary_rows.append(meta)
    # 4. Paper R_any labels: training labels (score-full) vs the v2 scoring used in cross-evaluation.
    v1 = {r["paper_id"]: r["R_any"] for r in read_rows(runs / "qwen32-score-full-20261104/scored/scored.tsv.gz", "\t")}
    v2 = {r["paper_id"]: r["R_any"] for r in read_rows(runs / "qwen32-score-full-v2-20261104/scored/scored.tsv.gz", "\t")}
    record["paper_R_any_v1_vs_v2"] = {"papers": len(v1), "same_ids": set(v1) == set(v2),
                                      "label_differences": sum(v1[i] != v2.get(i) for i in v1)}
    # 5. ID lists (PopQA with question text, papers with split only).
    split = read_json(runs / POPQA_SPLIT / "popqa_split.json")
    data = {r["id"]: r for r in read_rows(args.popqa_data, "\t")}
    check(set(data) == set(split["assignment"]), "PopQA data IDs = split IDs")
    with (out / "ids" / "popqa_split.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["id", "split", "group", "subj", "prop", "question"])
        for i in sorted(data, key=int):
            w.writerow([i, split["assignment"][i], split["group"][i], data[i]["subj"], data[i]["prop"], data[i]["question"]])
    import h5py
    with h5py.File(args.artifact, "r") as h:
        pids, psplit = h["sample_ids"].asstr()[:].tolist(), h["split"].asstr()[:].tolist()
    with (out / "ids" / "papers_split.tsv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["paper_id", "split"])
        w.writerows(zip(pids, psplit))
    counts = {s: sum(v == s for v in split["assignment"].values()) for s in ("train", "validation", "test")}
    # 6. Self-test samples: first SAMPLE_N test rows per domain, stored fp16 states at the probes' HF indices.
    answers = {json.loads(l)["id"]: json.loads(l) for l in open(runs / POPQA_ANSWERS, encoding="utf-8")}
    for dom in ("popqa", "papers"):
        ids, where, X3, lengths = states[dom]
        split_of = split["assignment"] if dom == "popqa" else dict(zip(pids, psplit))
        pick = sorted((k for k, i in enumerate(ids) if split_of[i] == "test"), key=lambda k: ids[k])[:SAMPLE_N]
        layers = sorted(where)
        sample = {"ids": np.array([ids[k] for k in pick]), "hf_index": np.array([l + 1 for l in layers]),
                  "states": X3[pick][:, [where[l] for l in layers], :]}
        for name, (fam, d, kind, *_rest) in found.items():
            if d == dom:
                probe = dict(np.load(out / "probes" / f"{name}.npz", allow_pickle=False))
                lay = int(probe["our_layer"])
                sample[f"expected__{name}"] = apply_export(probe, sample["states"][:, layers.index(lay), :])
        if dom == "popqa":
            sample["questions"] = np.array([data[ids[k]]["question"] for k in pick])
            sample["prompt_lengths"] = np.array([int(lengths[k]) for k in pick])
        np.savez(out / "selftest" / f"selftest_{dom}.npz", **sample)
    # 7. Rendered PopQA prompts (tokenizer only) for the self-test questions; lengths must match the extraction.
    os.environ["HF_HOME"] = args.hf_home
    sys.path.insert(0, str(Path(args.repo) / "src"))
    from transformers import AutoTokenizer
    from prevalence_guided_rag.prompts import POPQA_SYSTEM, build_popqa_prompt, popqa_token_ids
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    sample = np.load(out / "selftest" / "selftest_popqa.npz", allow_pickle=False)
    rendered = []
    for i, q, n in zip(sample["ids"].tolist(), sample["questions"].tolist(), sample["prompt_lengths"].tolist()):
        text, toks = build_popqa_prompt(tok, q), popqa_token_ids(tok, q)
        check(len(toks) == n == answers[i]["prompt_tokens"], f"rendered prompt length = extraction length ({i})")
        rendered.append({"id": i, "question": q, "prompt_text": text, "token_ids": toks, "n_tokens": len(toks),
                         "last_token_index": len(toks) - 1, "last_token": tok.convert_ids_to_tokens(toks[-1])})
    (out / "prompts" / "popqa_prompt_examples.json").write_text(json.dumps(rendered, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "prompts" / "popqa_prompt_example.txt").write_text(rendered[0]["prompt_text"], encoding="utf-8")
    record.update({"popqa_system_prompt": POPQA_SYSTEM, "popqa_split_counts": counts, "checks": checks,
                   "tokenizer_last_token": rendered[0]["last_token"],
                   "software": {"python": sys.version.split()[0], "numpy": np.__version__}})
    (out / "verification.json").write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy(Path(args.repo) / "src/prevalence_guided_rag/handoff_apply_probe.py", out / "apply_probe.py")
    (out / "README.md").write_text(readme(summary_rows, record, rendered[0], counts, sorted(l + 1 for l in states['popqa'][1])), encoding="utf-8")
    # 8. Checksums and one archive.
    files = sorted(p for p in out.rglob("*") if p.is_file())
    (out / "FILES.sha256").write_text("".join(f"{digest(p)}  {p.relative_to(out)}\n" for p in files), encoding="utf-8")
    with tarfile.open(out.parent / f"{out.name}.tar.gz", "w:gz") as tar:
        tar.add(out, arcname=out.name)
    print(json.dumps({"checks": len(checks), "probes": {r["name"]: r["test_in_domain"] for r in summary_rows},
                      "max_abs_diff": {r["name"]: r["max_abs_diff_vs_saved"] for r in summary_rows},
                      "paper_R_any_v1_vs_v2": record["paper_R_any_v1_vs_v2"]}, indent=1))


def readme(rows, record, example, counts, hf_popqa):
    def fmt_metric(m):
        return ", ".join(f"{k} {v:.3f}" for k, v in m.items() if k in ("auroc", "ap", "r2", "spearman"))
    table = "\n".join(
        f"| `{r['name']}` | {r['trained_on']} | {r['kind']} | {r['our_layer_0based']} | **{r['hf_hidden_states_index']}** | "
        f"{('C = ' + format(r['C'], 'g')) if 'C' in r else ('alpha = ' + format(r['alpha'], 'g'))} | {fmt_metric(r['test_in_domain'])} | "
        f"{r['transfer']['cell'].replace('_test', ' test')}: {r['transfer']['metric'].split('_')[0]} {r['transfer']['value']:.3f} |"
        for r in rows)
    lab = record["paper_R_any_v1_vs_v2"]
    return f"""# Qwen3-32B linear probes: hand-off for the RAG gate

Model `{MODEL}` at revision `{REVISION}`, bf16, SDPA attention. All probes are frozen: layer and
regularisation were chosen on a validation split, and test was read once afterwards. Nothing here was refit.

## Which probe to use as the gate

**Recommended: `R_popqa_correct`.** It was trained on PopQA (Wikipedia-entity questions) to predict whether the
model's own answer is correct. That is the same kind of question as NQ / TriviaQA / HotpotQA / PopQA.

`R_papers_R_any` is the probe you asked for: L2 logistic, layer 62, R_any. It was trained on a different task:
"Who are the authors of the paper titled ...?". There, R_any means at least one listed author is correct. On
the PopQA test split it reaches AUROC 0.794, against 0.903 for `R_popqa_correct`. Use it as a comparison only.

P and T probes are included in the same format, so you can compare all three as gates.

| Probe | Trained on | Kind | Our layer (0-based block) | **HF `hidden_states` index** | Regularisation | In-domain test | Cross-domain test |
|---|---|---|---|---|---|---|---|
{table}

## 1. Layer indexing

Our layer `L` is the output of transformer block `L` (0-based) = **HF `output_hidden_states[L + 1]`**, because
index 0 is the embeddings. Our layer 63 is HF index 64, the final entry, which has the final RMSNorm applied.

- For an array of shape `(n, 65, 5120)` in HF order: `R_popqa_correct` reads `[:, 52, :]` and `R_papers_R_any`
  reads `[:, 63, :]`.
- Every probe file stores both numbers: `our_layer` and `hf_hidden_states_index`. `apply_probe.py` uses
  `hf_hidden_states_index`.
- Please confirm your index 0 is the embeddings. If your array counts from the first block instead, use `our_layer`.

## 2. Token position and prompt

**Position.** The state is taken at the last prompt token, in a single forward pass with no padding, after
`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`. With thinking off, Qwen3's template
ends the prompt with an empty think block. The last token is therefore `"\\n\\n"` (byte-level BPE token
`{example['last_token']}`), the token after `</think>`. It is not the question's last word.

**PopQA prompt** (the PopQA probes were trained on this):
- system: `{record['popqa_system_prompt']}`
- user: the PopQA `question`, verbatim
- no other turns

The fully rendered text and token IDs for 8 test questions are in `prompts/popqa_prompt_examples.json`. Their token
counts were checked against the stored extraction. `prompts/popqa_prompt_example.txt` holds one rendered prompt.

**Paper prompt** (the `*_papers` probes were trained on this):
- system: "You are a knowledgeable assistant. Answer factually and concisely. When asked for authors, return a
  semicolon separated list of full names only, with no additional text."
- user: "Who are the authors of the paper titled '{{title}}' which was published in {{year}}? Return a semicolon
  separated list of author names only."

**dtype and preprocessing.** The forward pass ran in bf16. States were stored as float16. There is no other
normalisation: the probe's own StandardScaler (`mean`, `scale`) is the only preprocessing. Cast to float64 before
applying it.

### How to check that your states match ours

`selftest/selftest_popqa.npz` holds our fp16 states for 8 PopQA test questions, at HF indices {', '.join(map(str, hf_popqa))}. It
also holds the question text and the prompt lengths.

1. Run your extractor on those 8 questions with your prompt.
2. Compare your state at each HF index with ours.

Same prompt and same indexing should give cosine ≥ 0.999. That is the threshold we used for bf16 re-extraction
checks. If a different index matches best, the indexing is shifted. If no index matches, the prompt or token
position differs. If your prompt differs from ours (system line, template, position), the probe is being used out
of distribution. It may still rank usefully, but please treat its scores as unvalidated.

## 3. Labels and splits

**PopQA `correct`** (target of `R_popqa_correct`):
- Answer: greedy decoding, max 32 new tokens, same prompt.
- Rule: correct if any `possible_answers` alias, after normalisation, is a substring of the normalised answer.
- Normalisation: NFKC, lowercase, every Unicode punctuation character replaced by a space, whitespace collapsed.

**Paper R_any** (target of `R_papers_R_any`):
- Answer: greedy decoding, max 96 new tokens.
- Rule: at least one generated name matches a true author under the `NameMatcher` rule (strong match, levels 1–4).
- Training labels: `qwen32-score-full-20261104`, compared with the v2 rescoring used elsewhere. Same IDs:
  {lab['same_ids']}. Label differences: {lab['label_differences']} of {lab['papers']}.

**C** was chosen on a fixed validation split, not by cross-validation.
- Selection rule: highest mean validation AUROC, then AUPRC, then the lowest layer.
- Ridge probes use the same rule with R², then Spearman.

**Splits.** PopQA uses a grouped split: union-find over a shared subject or identical question text, seed 42,
70/15/15. Sizes: {counts['train']:,} train, {counts['validation']:,} validation, {counts['test']:,} test.
- `ids/popqa_split.tsv` gives the split of every PopQA row with `id`, `subj`, `prop` and `question`.
- **Your 3,500 questions include PopQA. Please evaluate the PopQA probes only on our `test` rows, or on questions
  that are not in PopQA at all.** The `train` rows were used to fit; the `validation` rows were used to choose
  layer and C.
- Match by `id` if your PopQA rows keep the original IDs; otherwise match by `question` text.
- Paper splits are in `ids/papers_split.tsv`. Those papers are unrelated to your Wikipedia questions.

## 4. Applying a probe

```bash
python apply_probe.py selftest                                    # reproduces stored expected scores (needs only numpy)
python apply_probe.py score --probe probes/R_popqa_correct.npz --states states.npy --ids ids.json --out scores.csv
```

`states.npy` can be `(n, 65, 5120)` in HF order, or `(n, 5120)` already taken at the probe's HF index. In Python:

```python
import numpy as np
p = np.load("probes/R_popqa_correct.npz")
x = states[:, int(p["hf_hidden_states_index"]), :].astype(np.float64)
score = 1 / (1 + np.exp(-(((x - p["mean"]) / p["scale"]) @ p["coefficient"] + p["intercept"])))
```

R scores rank questions by the model's chance of answering correctly; higher means "probably knows it, retrieval
less needed". They are not calibrated on your data. Pick any gate threshold on your own validation questions, not
on test.

## Files

- `probes/*.npz`: `mean`, `scale`, `coefficient` (5,120 each, float64), `intercept`, `kind`, `our_layer`,
  `hf_hidden_states_index`. Load with `np.load(..., allow_pickle=False)`.
- `probes/*.json`: frozen choice, selection rule, test metrics, source run, Slurm job IDs, parameter-file hash.
- `selftest/`: our states and expected scores for 8 test rows per domain.
- `prompts/`: rendered PopQA prompts.
- `ids/`: split membership.
- `verification.json`: every check run when this package was built. In particular, each exported probe was
  re-applied to our stored states for every train, validation and test row and matched the saved predictions.
- `FILES.sha256`: checksums.
"""


if __name__ == "__main__":
    main()
