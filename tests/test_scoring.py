"""Matcher parity cases ported from upstream tests/test_probing_utils.py, plus our label columns."""
import json

import pytest

pytest.importorskip("nameparser")
pytest.importorskip("unidecode")

from prevalence_guided_rag.scoring import (MATCH_LEVEL_THRESHOLD, NameMatcher, NameSplitter, SCORED_COLUMNS,
                                           _match_level_value, clean_generated_text, score_authors, score_paper)

MATCHER = NameMatcher()
SPLITTER = NameSplitter()


def level(gt, llm):
    res = MATCHER.find_matches(gt, llm)
    return _match_level_value(res["matches"][0]["match_level"]) if res["matches"] else None


@pytest.mark.parametrize("text,expected", [
    ("", []), ("   ", []),
    ("Alice Smith, Bob Jones, Carol Lee", ["Alice Smith", "Bob Jones", "Carol Lee"]),
    ("Alice Smith and Bob Jones", ["Alice Smith", "Bob Jones"]),
    ("Clare Dyer", ["Clare Dyer"]),
    ("Alice Smith; Bob Jones; Carol Lee", ["Alice Smith", "Bob Jones", "Carol Lee"]),
    ("Wurman, Peter; Mountz, Mick", ["Peter Wurman", "Mick Mountz"]),
    ("Smith, John, Doe, Jane", ["John Smith", "Jane Doe"]),
    ("Wurman, Peter, Mountz, Mick", ["Peter Wurman", "Mick Mountz"]),
    ("Bree, S., Snoek, S.", ["S. Bree", "S. Snoek"]),
    ("J. Hollifield", ["J. Hollifield"]),
])
def test_splitter(text, expected):
    assert SPLITTER.split(text) == expected


def test_splitter_counts_and_suffixes():
    assert len(SPLITTER.split("Alice Smith; Bob Jones and Carol Lee")) == 3
    jr = SPLITTER.split("Robert Smith, Jr., Tom Jones")
    assert len(jr) == 2 and any("Jr." in n for n in jr)
    assert len(SPLITTER.split("William Brown, III, Alice Kim")) == 2
    particles = SPLITTER.split("Jan van der Berg, Marie de Groot")
    assert len(particles) == 2 and any("van der Berg" in n for n in particles)
    gt1 = ("S. Bree, S. Snoek, S. V. Diest, L. Elbers, F. Hilbers, Suzanne Duijst, J. Vliet, "
           "R. V. D. Wijngaard, C. Cailotto, W. Jonge, G. Boeckxstaens")
    assert len(SPLITTER.split(gt1)) == 11
    assert len(SPLITTER.split("Pepijn Rijnbout, M. D. Graaf, M. M. Bekker, B. Schouten")) == 4


def test_match_levels():
    assert level(["Clare Dyer"], "Clare Dyer") == 1
    assert level(["Mika Kivimäki"], "Mika Kivimaki") <= 3
    assert level(["Mary St.Clair"], "Mary StClair") is not None
    assert level(["J. Pentti"], "Jaana Pentti") == 4
    assert level(["Jaana Pentti"], "J. Pentti") is not None
    assert level(["John Smith"], "Alice Smith") == 5
    assert level(["M. Bekker"], "Tilde Bekker") is None
    assert level(["Jensen Amanda"], "Amanda Jensen") is not None
    assert level(["M. D. Graaf"], "Marc de Graaf") <= MATCH_LEVEL_THRESHOLD
    assert level(["B. Schouten"], "Ben Schouten") is not None
    res = MATCHER.find_matches(["S. Bree", "S. Snoek"], "Amanda Jensen, Amanda Drucker")
    assert (len(res["matches"]), len(res["unmatched_gt"]), len(res["hallucinated_llm"])) == (0, 2, 2)


@pytest.mark.parametrize("gt,llm,counts", [
    ("Clare Dyer", "Clare Dyer", (1, 0, 0)),
    ("John Smith", "Alice Smith", (0, 1, 1)),
    ("J. Hollifield", "Robert E. Slavin", (0, 1, 1)),
    ("Pepijn Rijnbout, M. D. Graaf, M. M. Bekker, B. Schouten",
     "Ben Schouten, Tilde Bekker, Alissa N. Antle, Marc de Graaf, Peter Sturm", (2, 3, 2)),
    ("M. Kivimäki, J. Pentti, J. Deanfield",
     "Mika Kivimäki, G. David Batty, Solja T. Nyberg, Archana Singh-Manoux, Markus Jokela, Ichiro Kawachi, "
     "Marianna Virtanen, Martin J. Shipley, Mark Hamer, Töres Theorell, Jaana Pentti, Jussi Vahtera", (2, 10, 1)),
    ("Alice Smith, Bob Jones", "", (0, 0, 2)),
    ("Alice Smith, Bob Jones", "Alice Smith; Bob Jones", (2, 0, 0)),
])
def test_score_authors_counts(gt, llm, counts):
    r = score_authors(gt, llm, MATCHER)
    assert (r["n_match"], r["n_hal"], r["n_unretr"]) == counts


def test_score_authors_rates():
    r = score_authors("Pepijn Rijnbout, M. D. Graaf, M. M. Bekker, B. Schouten",
                      "Ben Schouten, Tilde Bekker, Alissa N. Antle, Marc de Graaf, Peter Sturm", MATCHER)
    assert (r["hr2"], r["hr4"], r["hr5"]) == (round(5 / 7, 6), 0.6, 0.5)
    assert score_authors("Alice Smith, Bob Jones", "", MATCHER)["hr2"] == 1.0


def test_clean_generated_text():
    assert clean_generated_text("<think>x</think>Authors: A. B; C. D") == "A. B; C. D"
    # Upstream only strips "Authors:"/"Authors of ...:" preambles, not other phrasings.
    assert clean_generated_text("The authors are: A. B") == "The authors are: A. B"
    assert clean_generated_text('"; Alice Smith"') == "Alice Smith"


def test_score_paper_labels():
    authors = json.dumps(["Pepijn Rijnbout", "M. D. Graaf", "M. M. Bekker", "B. Schouten"])
    row, detail = score_paper("Ben Schouten; Tilde Bekker; Alissa N. Antle; Marc de Graaf; Peter Sturm", authors)
    assert (row["n_match"], row["n_hal"], row["n_unretr"], row["n_pred"], row["n_gt"]) == (2, 3, 2, 5, 4)
    assert (row["recall"], row["precision"], row["hr5"]) == (0.5, 0.4, 0.5)
    assert (row["R_any"], row["R_strict"], row["first_author_ok"], row["empty_answer"]) == (1, 0, 0, 0)
    assert {m["match_level"].split("_")[0] for m in detail["matches"]} <= {"L1", "L2", "L3", "L3.5", "L4", "L5"}
    perfect, _ = score_paper("Pepijn Rijnbout; M. D. Graaf", json.dumps(["Pepijn Rijnbout", "M. D. Graaf"]))
    assert (perfect["R_any"], perfect["R_strict"], perfect["first_author_ok"], perfect["recall"]) == (1, 1, 1, 1.0)
    empty, _ = score_paper("", json.dumps(["Pepijn Rijnbout"]))
    assert (empty["R_any"], empty["empty_answer"], empty["precision"], empty["recall"]) == (0, 1, "", 0.0)
    weak, _ = score_paper("Alice Smith", json.dumps(["John Smith"]))
    assert (weak["R_any"], weak["n_hal"], weak["n_unretr"]) == (0, 1, 1)
    assert set(row) <= set(SCORED_COLUMNS)


def test_score_paper_rejects_bad_ground_truth():
    for bad in ("[]", json.dumps("A B"), json.dumps([""])):
        with pytest.raises(ValueError):
            score_paper("A B", bad)
