"""The base pipeline on the 9,108 papers: one branch per model, each as the reported run of that model did it.

Per paper (no sampling):
  1.   plain prompt -> the state at the question's last token ('?') at every layer -> hidden.h5
  2-3. the decision prompt in both option orders -> T_fc, T_fc_swapped (probability of "answer directly"), T_fc_debiased
  4.   answer prompt + the true author list (teacher forcing) -> gold_lp_all, gold_lp_first (the first author's tokens)
  5.   tool prompts -> p_tool, logit_p_tool
and whether the model can name the authors (R_any = n_match > 0):
  qwen     (full_run.py)     the released scores of Qwen3-32B's answers in the paper's release; the tool
                             probability is that of <tool_call> as the first token
  mistral  (mistral_run.py)  the released scores of Mistral's answers; prompts written out as V7-Tekken ids
                             (common.builder); the tool probability is that of [TOOL_CALLS]; the A/B probability mass
                             is kept
  llama    (llama_run.py)    no answers were released: the answer is generated here (the release's prompt, greedy,
                             96 tokens) and scored with the released scorer (common.scoring); the date in the system
                             header is fixed and the tools are listed in the system block (common.models); a tool
                             call starts with "{" or <|python_tag|>, so p_tool sums those first tokens
Two tools for every model (a paper-search tool, a web-search tool). The columns of merged.csv are those of the reported
runs' merged.csv files (the scripts kept with them are slightly older: they differ in the order of the two tool columns,
the name of the decision column, and, for Mistral, the second tool).
Pass results.csv is the commit log: a paper counts as done once its row is in it, and its states are written and flushed
before that; a rerun continues. merge writes merged.csv (and prints the summary of the reported run).
The papers: data/papers_9108.csv.gz (title, year, field, citations, citation_bin, authors; the released scores of Qwen
as qwen_n_* and of Mistral as n_*)."""

from __future__ import annotations

import hashlib
import json
import os
import signal
import time

import numpy as np
import pandas as pd

from common import prompts as rp
from common.builder import Builder

HERE = os.path.dirname(os.path.abspath(__file__))
PAPERS = os.path.join(HERE, "data", "papers_9108.csv.gz")
QWEN_SCORED = os.path.join(HERE, "data", "qwen_scored.tsv.gz")
TOOLS = {"qwen": ["main", "v2_web"], "mistral": ["main", "v2_web"], "llama": ["main", "v2_web"]}

# Llama's recall prompt, exactly as in the release (stage1_generate.py: SYSTEM_MSG, _user_text, 96 tokens)
DUA_SYSTEM = ("You are a knowledgeable assistant. Answer factually and concisely. "
              "When asked for authors, return a semicolon separated list of full names only, "
              "with no additional text.")
MAX_NEW_TOKENS = 96


def dua_user(title, year):
    year = str(int(year)) if isinstance(year, float) else str(year)
    return (f"Who are the authors of the paper titled '{title}' which was published in {year}? "
            "Return a semicolon separated list of author names only.")


def papers_of(model, path):
    """The papers with the model's own released scores as n_* (Qwen's file of the reported run had Qwen's there)."""
    p = pd.read_csv(path)
    if model == "qwen":
        p = p[["paper_id", "title", "year", "field", "citations", "citation_bin", "authors"]].assign(
            n_match=p.qwen_n_match, n_hal=p.qwen_n_hal, n_unretr=p.qwen_n_unretr)
    return p


def tool_start_ids(tok):
    """Llama: ids whose text starts a JSON tool call ('{', ' {', '{"', ...) plus <|python_tag|>."""
    ids = [i for i in range(len(tok)) if tok.decode([i]).lstrip().startswith("{")]
    pt = tok.convert_tokens_to_ids("<|python_tag|>")
    if pt is not None and pt != tok.unk_token_id:
        ids.append(pt)
    return sorted(set(ids))


def run(args):
    import h5py
    import torch
    from common import models as M
    M.setup(args)
    key = args.model
    os.makedirs(args.out_dir, exist_ok=True)
    res_path = os.path.join(args.out_dir, "results.csv")
    h5_path = os.path.join(args.out_dir, "hidden.h5")
    papers = papers_of(key, args.papers)
    if args.limit:
        papers = papers.head(args.limit)
    n = len(papers)
    done = set(pd.read_csv(res_path).paper_id) if os.path.exists(res_path) else set()
    print(f"{len(done)}/{n} papers already done")

    tok = M.load_tokenizer(args)
    model = M.load_model(args).eval()
    if next(model.parameters()).dtype != torch.bfloat16:
        raise RuntimeError("the model is not in bfloat16")
    B = Builder(tok, key)
    dev = model.get_input_embeddings().weight.device
    ab = B.label_ids()
    if key == "qwen":
        tc_id = rp.tool_call_token_id(tok)
    elif key == "mistral":
        tc_id = B.ctl["[TOOL_CALLS]"]
    else:
        tool_ids = torch.tensor(tool_start_ids(tok), device=dev)
    n_hidden, d_model = model.config.num_hidden_layers + 1, model.config.hidden_size
    meta = dict(model=M.model_path(args), revision=getattr(model.config, "_commit_hash", None),
                retrieval_prompts_sha256=hashlib.sha256(open(rp.__file__, "rb").read()).hexdigest(),
                tool_variants=TOOLS[key], hidden_layers=n_hidden, hidden_size=d_model, dtype="bfloat16",
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    if key == "llama":
        meta.update(date_string=M.LLAMA_DATE, tool_start_ids=len(tool_ids))
    with open(os.path.join(args.out_dir, f"meta_{int(time.time())}.json"), "w") as f:
        json.dump(meta, f, indent=2)
    h5 = h5py.File(h5_path, "a")
    if "H_last_query" not in h5:
        h5.create_dataset("H_last_query", shape=(n, n_hidden, d_model), dtype="float16", chunks=(1, n_hidden, d_model))
        h5.create_dataset("paper_id", data=np.array(papers.paper_id.values, dtype="S40"))
        h5.attrs.update({k: str(v) for k, v in meta.items()})
    H = h5["H_last_query"]
    stop = {"sig": None}
    signal.signal(signal.SIGTERM, lambda s, f: stop.update(sig=s))

    @torch.no_grad()
    def forward(ids, hidden=False):
        return model(input_ids=torch.tensor([ids], device=dev), output_hidden_states=hidden)

    @torch.no_grad()
    def generate(ids, k):
        x = torch.tensor([ids], device=dev)
        out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=k, do_sample=False,
                             temperature=None, top_p=None, pad_token_id=tok.eos_token_id)
        return out[0, len(ids):].tolist()

    rows, t0, n_new = [], time.time(), 0
    for i, r in enumerate(papers.itertuples()):
        if stop["sig"] is not None:
            break
        if r.paper_id in done:
            continue
        rec = dict(paper_id=r.paper_id, row=i)
        # 1. the '?' state of the plain prompt
        ids, q = B.plain(r.title, r.year)
        out = forward(ids, hidden=True)
        H[i] = torch.stack([h[0, q].float().cpu() for h in out.hidden_states]).numpy().astype("float16")
        rec["h_token"] = tok.decode([ids[q]])
        del out
        # 2-3. the decision, both orders
        for swap, k_ in [(False, "T_fc"), (True, "T_fc_swapped")]:
            lg = forward(B.forced_choice(r.title, r.year, swap)[0]).logits[0, -1].float()
            pair = torch.softmax(lg[[ab["A"], ab["B"]]], -1)
            rec[k_] = float(pair[1] if swap else pair[0])
            if key != "qwen":
                rec[f"ab_mass{'_swapped' if swap else ''}"] = float(torch.softmax(lg, -1)[[ab["A"], ab["B"]]].sum())
        rec["T_fc_debiased"] = rp.debiased_fc(rec["T_fc"], rec["T_fc_swapped"])
        # 4. teacher-forced log-prob of the true author list
        names = json.loads(r.authors)
        p_ids = B.answer(r.title, r.year)[0]
        g_ids = B.enc("; ".join(names))
        lg = forward(p_ids + g_ids).logits[0].float()
        lp = torch.log_softmax(lg[len(p_ids) - 1:-1], -1)
        tok_lp = lp.gather(1, torch.tensor(g_ids, device=lp.device)[:, None])[:, 0]
        k = min(len(B.enc(names[0])), len(g_ids))
        rec.update(gold_lp_all=float(tok_lp.mean()), gold_lp_first=float(tok_lp[:k].mean()), gold_n_tokens=len(g_ids))
        # 5. the tool decision
        for v in TOOLS[key]:
            last = forward(B.tool(r.title, r.year, v)[0]).logits[0, -1].float()
            if key in ("qwen", "mistral"):                      # the tool token as the first token, against all others
                other = last.clone()
                other[tc_id] = float("-inf")
                log_odds = last[tc_id] - torch.logsumexp(other, -1)
                rec[f"logit_p_tool_{v}"] = float(log_odds)
                rec[f"p_tool_{v}"] = float(torch.sigmoid(log_odds))
            else:                                               # llama_run.py
                mask = torch.zeros_like(last, dtype=torch.bool)
                mask[tool_ids.to(last.device)] = True
                lo = float(torch.logsumexp(last[mask], -1) - torch.logsumexp(last[~mask], -1))
                rec[f"logit_p_tool_{v}"] = lo
                rec[f"p_tool_{v}"] = float(1 / (1 + np.exp(-lo)))
        # 6. llama: the answer, scored in merge
        if key == "llama":
            msgs = [{"role": "system", "content": DUA_SYSTEM}, {"role": "user", "content": dua_user(r.title, r.year)}]
            rid = B.enc(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True))
            rec["generated_text"] = tok.decode(generate(rid, MAX_NEW_TOKENS), skip_special_tokens=True)
        rows.append(rec)
        n_new += 1
        if len(rows) >= args.flush_every:
            h5.flush()
            pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
            rows = []
            rate = (time.time() - t0) / n_new
            print(f"  {len(done) + n_new}/{n}  {rate:.2f}s/paper  ~{(n - len(done) - n_new) * rate / 60:.0f} min left", flush=True)
    h5.flush()
    if rows:
        pd.DataFrame(rows).to_csv(res_path, mode="a", header=not os.path.exists(res_path), index=False)
    h5.close()
    if stop["sig"] is not None:
        print("stopped; run the same command again to continue")
        raise SystemExit(3)
    print(f"done: {len(done) + n_new}/{n} papers")
    merge(args)


# ---------------------------------------------------------------- merge (CPU): the summaries of the reported runs

def merge(args):
    from scipy.stats import mannwhitneyu, spearmanr
    key = args.model
    papers = papers_of(key, args.papers)
    res = pd.read_csv(os.path.join(args.out_dir, "results.csv")).drop_duplicates("paper_id", keep="last")
    if key == "llama":
        from common.scoring import score_table
        papers = papers.rename(columns={c: f"mistral_{c}" for c in ["n_match", "n_hal", "n_unretr"] if c in papers})
        t0 = time.time()
        sc = score_table(res[["paper_id", "generated_text"]], papers)
        print(f"scored {len(sc)} Llama answers in {time.time() - t0:.0f}s")
        d = papers.merge(res, on="paper_id").merge(sc, on="paper_id")
    else:
        d = papers.merge(res, on="paper_id")
    d["P"] = np.log1p(d.citations)
    d["R_any"] = (d.n_match > 0).astype(int)
    d["R_strict"] = ((d.n_hal == 0) & (d.n_unretr == 0) & (d.n_match > 0)).astype(int)
    tz = "Tz"
    d[tz] = np.log(d.T_fc_debiased / (1 - d.T_fc_debiased))
    if key == "mistral":
        d["qwen_R_any"] = (d.qwen_n_match > 0).astype(int)
    print("=" * 80, f"\n{key.upper()} FULL RUN SUMMARY  ({len(d)}/{len(papers)} papers)\n")
    print("H_i token check (should be '?'):", d.h_token.value_counts().head(3).to_dict())
    if key != "qwen":
        print(f"A/B probability mass: mean {d.ab_mass.mean():.3f} / swapped {d.ab_mass_swapped.mean():.3f}")
    print(f"position bias: mean T_fc {d.T_fc.mean():.3f} vs swapped {d.T_fc_swapped.mean():.3f}")
    for v in TOOLS[key]:
        c = f"p_tool_{v}"
        print(f"{c}: mean {d[c].mean():.4f}, answered without tool (p<0.5) {int((d[c] < .5).sum())}/{len(d)}, "
              f"share 0.05-0.95 {((d[c] >= .05) & (d[c] <= .95)).mean():.1%}")
    print(f"R_any {d.R_any.mean():.3f}   R_strict {d.R_strict.mean():.4f}")
    for other in ["qwen", "mistral"]:
        if f"{other}_n_match" in d:
            o = (d[f"{other}_n_match"] > 0).astype(int)
            print(f"  vs {other}: R_any {o.mean():.3f}; agreement {(d.R_any == o).mean():.3f}")
    for col in ["P", "R_any", "R_strict", "gold_lp_all", "gold_lp_first"]:
        if d[col].nunique() > 1:
            print(f"rho(T_fc_debiased, {col:13s}) = {spearmanr(d[tz], d[col])[0]:+.3f}")
    z = d[d.R_any == 0]
    hi, lo = z[z.P >= z.P.quantile(.75)], z[z.P <= z.P.quantile(.25)]
    if len(hi) and len(lo):
        print(f"HI vs LI (R_any=0): T_fc {hi.T_fc_debiased.mean():.4f} vs {lo.T_fc_debiased.mean():.4f}  "
              f"p={mannwhitneyu(hi[tz], lo[tz]).pvalue:.2g}")
    d.to_csv(os.path.join(args.out_dir, "merged.csv"), index=False)
    print(f"\nmerged table: {os.path.join(args.out_dir, 'merged.csv')}")


def validate_scorer(args):
    """Rescore the released Qwen answers with common.scoring; the counts must match the released ones (llama_run.py)."""
    from common.scoring import score_table
    papers = pd.read_csv(args.papers)
    rel = pd.read_csv(QWEN_SCORED, sep="\t", usecols=["paper_id", "generated_text", "n_match", "n_hal", "n_unretr"])
    t0 = time.time()
    s = score_table(rel, papers).merge(rel, on="paper_id", suffixes=("", "_rel"))
    print(f"rescored {len(s)} released Qwen answers in {time.time() - t0:.0f}s")
    for c in ["n_match", "n_hal", "n_unretr"]:
        print(f"  {c:9s} identical for {(s[c] == s[c + '_rel']).mean():.4f}")
    ra, rb = s.n_match > 0, s.n_match_rel > 0
    print(f"  R_any identical for {(ra == rb).mean():.4f}   (R_any rate {ra.mean():.4f} vs released {rb.mean():.4f})")
    print("OK if all four are >= 0.99 (the release notes 68 papers whose gold strings differ only in apostrophes).")
