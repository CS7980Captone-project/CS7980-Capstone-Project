"""OLS protocol, parameter identity and shared-engine isolation checks."""
import json

import numpy as np
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from prevalence_guided_rag import prevalence as p, probe_ols as o
from prevalence_guided_rag.probe_checkpoints import CorruptProbeCheckpoint, validate_parameters
from test_prevalence_contracts import synthetic_artifact


@pytest.mark.parametrize('mode', ['full', 'duplicate', 'constant', 'all_constant'])
def test_svd_prediction_and_minimum_norm(tmp_path, mode):
    rng = np.random.default_rng(44)
    X = rng.normal(size=(30, 5))
    if mode == 'duplicate':
        X[:, 4] = X[:, 0]
    elif mode == 'constant':
        X[:, 4] = 3
    elif mode == 'all_constant':
        X[:] = 3
    y = rng.normal(size=30)
    model = o.OLSProbe().fit(X, y)
    Z = model.scaler.transform(X)
    A = Z - Z.mean(axis=0)
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    inv = np.divide(1., s, out=np.zeros_like(s), where=s > model.rcond_ * s[0])
    beta = Vt.T @ (inv * (U.T @ (y - y.mean())))
    np.testing.assert_allclose(model.coef_, beta, atol=1e-10, rtol=1e-9)
    np.testing.assert_allclose(model.predict(X), A @ beta + y.mean(), atol=1e-10)
    assert model.diagnostics_['residual_sse'] == pytest.approx(np.sum((model.predict(X)-y)**2))
    if mode == 'duplicate':
        assert model.rank_ < 5
        assert model.coef_[0] == pytest.approx(model.coef_[4], abs=1e-10)
    path = tmp_path / 'params.npz'
    o.save(path, model, 3)
    restored = o.restore(o.validate(path, 3, 5))
    np.testing.assert_array_equal(restored.predict(X), model.predict(X))
    with pytest.raises(CorruptProbeCheckpoint):
        o.validate(path, 4, 5)
    with pytest.raises(CorruptProbeCheckpoint):
        validate_parameters(path, 3, 5, [1])


def test_scaler_is_train_only_and_float64():
    X = np.arange(60, dtype=float).reshape(20, 3)
    model = o.OLSProbe().fit(X, np.arange(20.))
    before = model.scaler.mean_.copy()
    model.predict(np.full((3, 3), 1e8))
    np.testing.assert_array_equal(before, X.mean(axis=0))
    np.testing.assert_array_equal(before, model.scaler.mean_)
    assert model.coef_.dtype == np.float64


def test_ridge_default_numerics_and_parameters(tmp_path):
    rng = np.random.default_rng(3)
    X = rng.normal(size=(30, 5)).astype('float32')
    y = rng.normal(size=30)
    actual = p.build_probe(10).fit(X, y)
    expected = make_pipeline(StandardScaler(), Ridge(alpha=10, solver='lsqr', tol=1e-8)).fit(X, y)
    np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
    path = tmp_path / 'ridge.npz'
    p.save_probe(path, actual, 0, 10)
    validate_parameters(path, 0, 5, [10])
    with pytest.raises(CorruptProbeCheckpoint):
        o.validate(path, 0, 5)


def test_preflight_resume_never_reads_test_or_freezes_global_selection(tmp_path, monkeypatch):
    artifact, output = tmp_path/'states.h5', tmp_path/'ols'
    synthetic_artifact(artifact)
    original = p._features
    reads = []
    def features(h5, idx, position):
        assert 'test' not in set(h5['split'].asstr()[idx])
        reads.append(position)
        return original(h5, idx, position)
    monkeypatch.setattr(p, '_features', features)
    options = dict(estimator='ols', preflight_layers=[0, 2], evaluate_test=False)
    partial = p.train_layerwise(artifact, output, [], max_layers=1, **options)
    assert partial['status'] == 'safe_stopped'
    final = p.train_layerwise(artifact, output, [], resume=True, **options)
    assert final['status'] == 'preflight_completed'
    assert [r['layer_index'] for r in final['layers']] == [0, 2]
    assert not final['test_evaluated'] and not final['global_selection_frozen']
    assert not (output/'selection.json').exists() and not (output/'summary.json').exists()
    assert not (output/'layer_1.npz').exists()
    monkeypatch.setattr(o.OLSProbe, 'fit', lambda *a: pytest.fail('resume refitted'))
    assert p.train_layerwise(artifact, output, [], resume=True, **options)['status'] == 'preflight_completed'
    with pytest.raises(ValueError, match='identity mismatch'):
        p.train_layerwise(artifact, output, [], resume=True, estimator='ols', preflight_layers=[0, 1], evaluate_test=False)
    (output/'layer_0.npz').write_bytes(b'corrupt')
    with pytest.raises(CorruptProbeCheckpoint):
        p.train_layerwise(artifact, output, [], resume=True, **options)


@pytest.mark.parametrize('options', [dict(alphas=[1]), dict(alphas=[], cv={}),
    dict(alphas=[], legacy_audit={}), dict(alphas=[], preflight_layers=[0], evaluate_test=True),
    dict(alphas=[], preflight_layers=[123], evaluate_test=False)])
def test_ols_rejects_ambiguous_protocol(tmp_path, options):
    artifact = tmp_path/'states.h5'
    synthetic_artifact(artifact)
    with pytest.raises(ValueError):
        p.train_layerwise(artifact, tmp_path/'out', estimator='ols', **options)


def test_formal_ols_freezes_then_evaluates_without_refitting(tmp_path, monkeypatch):
    artifact, output = tmp_path/'states.h5', tmp_path/'formal-ols'
    synthetic_artifact(artifact)
    selected = p.train_layerwise(artifact, output, [], estimator='ols', evaluate_test=False)
    assert selected['status'] == 'selection_frozen' and selected['n_layers'] == 3
    assert selected['selection']['estimator'] == 'ols'
    assert 'alphas' not in selected['selection']
    assert not (output/'evaluation').exists()
    before = (output/'selection.json').read_bytes()
    monkeypatch.setattr(o.OLSProbe, 'fit', lambda *a: pytest.fail('frozen evaluation refitted'))
    final = p.train_layerwise(artifact, output, [], estimator='ols', evaluate_test=True, resume=True)
    assert final['status'] == 'completed' and final['selected_alpha'] is None
    assert (output/'selection.json').read_bytes() == before
    assert len(list((output/'evaluation').glob('*.csv'))) == 3
