"""The report's dependency-light metrics must equal sklearn's, ties included."""
import numpy as np
import pytest

from prevalence_guided_rag.pr_report import auprc, auroc, bootstrap, roc_curve

sklearn_metrics = pytest.importorskip("sklearn.metrics")


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_auroc_auprc_match_sklearn_with_ties(seed):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, 500)
    s = np.round(rng.normal(size=500) + y, 1)  # rounding creates ties
    assert auroc(y, s) == pytest.approx(sklearn_metrics.roc_auc_score(y, s), abs=1e-12)
    assert auprc(y, s) == pytest.approx(sklearn_metrics.average_precision_score(y, s), abs=1e-12)
    fpr, tpr = roc_curve(y, s)
    ref_fpr, ref_tpr, _ = sklearn_metrics.roc_curve(y, s, drop_intermediate=False)
    np.testing.assert_allclose(fpr, ref_fpr)
    np.testing.assert_allclose(tpr, ref_tpr)


def test_bootstrap_is_deterministic_and_paired():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    s = rng.normal(size=300) + y
    a, b = bootstrap(y, s, s, b=200), bootstrap(y, s, s, b=200)
    assert a == b and a["diff_vs_citations_ci95"] == [0.0, 0.0]
    assert a["auroc_ci95"][0] < auroc(y, s) < a["auroc_ci95"][1]
    assert np.isnan(auroc([1, 1], [0.2, 0.3]))
