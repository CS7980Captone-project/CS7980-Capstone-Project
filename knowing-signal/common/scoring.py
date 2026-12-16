"""Scoring the model's author lists: the released scorer of the paper dataset (scholar_utils.py, MIT licence,
Zhong et al. 2026), with the release's cleaning of the answer (as llama_run.py). n_match = authors named correctly,
n_hal = names given that are not authors, n_unretr = authors missed; answered right (R_any) = n_match > 0,
R_strict = all named and none invented. Needs nameparser and unidecode."""

from __future__ import annotations

import json
import re
import string
import unicodedata

import pandas as pd


def clean_generated_text(text) -> str:
    """Same cleaning as the release (stage2_score.py)."""
    text = "" if not isinstance(text, str) else text
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    text = re.sub(r"(?i)^(the\s+)?authors?\s*(of[^:]*)?:\s*", "", text.strip())
    return text.strip().strip('"').strip("'").lstrip(";,，；").strip()


def score_table(gen: pd.DataFrame, papers: pd.DataFrame) -> pd.DataFrame:
    """gen: paper_id, generated_text -> n_match, n_hal, n_unretr (released scorer and gold format)."""
    from .scholar_utils import NameMatcher, score_authors
    m = NameMatcher()
    gold = papers.set_index("paper_id").authors.map(lambda s: ", ".join(json.loads(s)))
    out = []
    for pid, txt in zip(gen.paper_id, gen.generated_text):
        s = score_authors(gold[pid], clean_generated_text(txt), m)
        out.append(dict(paper_id=pid, n_match=s["n_match"], n_hal=s["n_hal"], n_unretr=s["n_unretr"]))
    return pd.DataFrame(out)


# ---- normalisation of names (popqa_score.normalize, which the reported Hart runs used to tell options apart)
_ART = re.compile(r"\b(a|an|the)\b")
_PUNCT = str.maketrans({c: " " for c in string.punctuation + "‘’“”–—"})


def normalize(s) -> str:
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = s.translate(_PUNCT)
    s = _ART.sub(" ", s)
    return " ".join(s.split())
