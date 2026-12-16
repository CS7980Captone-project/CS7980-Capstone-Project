"""Allocated MLP protocol, leakage, epoch recovery and shared-engine regressions."""
import json
from pathlib import Path

import numpy as np
import pytest
from sklearn.preprocessing import StandardScaler

from test_prevalence_contracts import synthetic_artifact
from prevalence_guided_rag import prevalence as p
from prevalence_guided_rag.stages import stage7_mlp
from prevalence_guided_rag.stages.probing import fit
from prevalence_guided_rag.stages.probing.estimators import mlp
from prevalence_guided_rag.stages.probing.checkpoints import ProbeStop, SafeProbeStop, CorruptProbeCheckpoint, read_json
from prevalence_guided_rag.stages.probing.reporting import verify_results
from prevalence_guided_rag.site_runtime import gpu_stage

DEV = {'development': True, 'width': 8, 'max_epochs': 3, 'patience': 2, 'batch_size': 8}


def test_compatibility_imports_have_one_implementation():
    from prevalence_guided_rag.stages.probing import engine, checkpoints
    from prevalence_guided_rag import probe_checkpoints, probe_ols
    from prevalence_guided_rag.stages.probing.estimators import ols
    assert p is engine and probe_checkpoints is checkpoints and probe_ols is ols


def test_inner_ids_stable_disjoint_and_independent_of_order():
    ids = [f'paper-{i}' for i in range(6375)]
    a = fit.inner_split(ids)
    assert a == fit.inner_split(list(reversed(ids)))
    assert len(a['fit_ids'])==5419 and len(a['stop_ids'])==956
    assert not set(a['fit_ids']) & set(a['stop_ids'])
    assert set(a['fit_ids']) | set(a['stop_ids']) == set(ids)


def test_epoch_resume_restores_optimizer_rng_and_best(tmp_path):
    import torch
    rng = np.random.default_rng(1)
    X = rng.normal(size=(32, 8)); y = rng.normal(size=32)
    scaler = StandardScaler().fit(X[:24])
    settings = {**stage7_mlp.DEFAULTS, **DEV, 'max_epochs': 5, 'patience': 10}
    candidate = settings['configs'][0]
    binding = {'identity_sha256': 'a'*64}
    expected, detail = mlp.fit_candidate(X[:24], y[:24], X[24:], y[24:], scaler, tmp_path/'whole', binding, settings, candidate, 17, ProbeStop())
    with pytest.raises(SafeProbeStop):
        mlp.fit_candidate(X[:24], y[:24], X[24:], y[24:], scaler, tmp_path/'resume', binding, settings, candidate, 17, ProbeStop(), epoch_cap=2)
    actual, resumed = mlp.fit_candidate(X[:24], y[:24], X[24:], y[24:], scaler, tmp_path/'resume', binding, settings, candidate, 17, ProbeStop())
    np.testing.assert_array_equal(actual.predict(X), expected.predict(X))
    assert resumed['history'] == detail['history'] and resumed['best_epoch'] == detail['best_epoch']
    for value in actual.model.state_dict().values(): assert torch.isfinite(value).all()
    with pytest.raises(CorruptProbeCheckpoint):
        mlp.load_best(tmp_path/'resume'/resumed['best_file'], {'identity_sha256': 'b'*64})


def test_mlp_preflight_no_test_or_global_selection(tmp_path, monkeypatch):
    artifact, output = tmp_path/'states.h5', tmp_path/'pilot'
    synthetic_artifact(artifact)
    original = p._features
    def guarded(h5, idx, pos):
        assert 'test' not in set(h5['split'].asstr()[idx])
        return original(h5, idx, pos)
    monkeypatch.setattr(p, '_features', guarded)
    settings = {**DEV, 'pilot': True}
    options = dict(estimator='mlp', mlp=settings, evaluate_test=False, preflight_layers=[0,2])
    result = p.train_layerwise(artifact, output, [], max_layers=1, **options)
    assert result['status']=='safe_stopped'
    result = p.train_layerwise(artifact, output, [], resume=True, **options)
    assert result['status']=='preflight_completed' and result['estimator']=='mlp' and result['n_layers']==2
    assert not result['test_evaluated'] and not result['global_selection_frozen']
    assert not (output/'selection.json').exists() and not (output/'summary.json').exists()
    assert not (output/'layer_1.parameters.json').exists()
    assert len(list((output/'checkpoints').glob('layer_*/c00/seed_*/complete.json')))==6
    result = p.train_layerwise(artifact, output, [], resume=True, **options)
    assert result['status']=='preflight_completed'
    with pytest.raises(ValueError,match='identity mismatch'):
        p.train_layerwise(artifact, output, [], resume=True, **{**options,'preflight_layers':[0,1]})


def test_mlp_full_shared_selection_and_selected_only_test(tmp_path, monkeypatch):
    artifact, output = tmp_path/'states.h5', tmp_path/'full'
    synthetic_artifact(artifact)
    result = p.train_layerwise(artifact, output, [], estimator='mlp', mlp=DEV, evaluate_test=False)
    assert result['status']=='selection_frozen' and result['n_layers']==3
    selected = read_json(output/'selection.json')
    assert selected['seeds']==[17,42,2026] and len(selected['selected_parameters'])==3
    assert selected['fit_split']=='inner_fit_only' and not selected['test_used_for_selection']
    assert len(list((output/'checkpoints').glob('layer_*/c*/seed_*/complete.json')))==18
    before = (output/'selection.json').read_bytes()
    monkeypatch.setattr(mlp, 'fit_candidate', lambda *a, **k: pytest.fail('evaluation refitted MLP'))
    result = p.train_layerwise(artifact, output, [], estimator='mlp', mlp=DEV, resume=True, evaluate_test=True)
    assert result['status']=='completed' and len(result['seed_metrics'])==3
    assert (output/'selection.json').read_bytes()==before
    assert len(list((output/'evaluation').glob('*.csv')))==3
    assert result['prediction_rows']==120
    assert verify_results(output)['status']=='mlp_metrics_verified'
    # A missing predetermined seed cannot be silently omitted at resume.
    first = next((output/'checkpoints').glob('layer_*/c*/seed_*/complete.json'))
    first.unlink()
    with pytest.raises((CorruptProbeCheckpoint, FileNotFoundError)):
        p.train_layerwise(artifact, output, [], estimator='mlp', mlp=DEV, resume=True, evaluate_test=True)


def test_test_targets_cannot_affect_mlp_selection(tmp_path):
    a, b = tmp_path/'a.h5', tmp_path/'b.h5'
    synthetic_artifact(a); synthetic_artifact(b, perturb_test=True)
    first = p.train_layerwise(a, tmp_path/'one', [], estimator='mlp', mlp=DEV, evaluate_test=False)
    second = p.train_layerwise(b, tmp_path/'two', [], estimator='mlp', mlp=DEV, evaluate_test=False)
    for name in ('selected_layer','selected_candidate_id'):
        assert first['selection'][name]==second['selection'][name]


@pytest.mark.parametrize('change',[{'seeds':[17]}, {'configs':[]}, {'device':'auto'}])
def test_mlp_protocol_changes_are_rejected(tmp_path, change):
    path = tmp_path/'states.h5'; _,_,manifest = synthetic_artifact(path)
    with pytest.raises(ValueError):stage7_mlp.normalize({**DEV, **change}, manifest)


def test_gpu_stage_is_estimator_specific():
    assert gpu_stage('stage4',{'probe':{'estimator':'mlp','mlp':{'device':'cuda'}},'model':{}})
    assert not gpu_stage('stage4',{'probe':{'estimator':'mlp','mlp':{'device':'cpu'}},'model':{'require_single_gpu':True}})
    assert not gpu_stage('stage4',{'probe':{'estimator':'ridge'},'model':{'require_single_gpu':True}})


def test_pilot_counts_neural_fits_and_records_numerical_policy(tmp_path):
    artifact, output = tmp_path/'states.h5', tmp_path/'pilot-counts'
    synthetic_artifact(artifact)
    result = p.train_layerwise(artifact, output, [], estimator='mlp', mlp={**DEV,'pilot':True},
                              preflight_layers=[0,2], evaluate_test=False)
    progress = read_json(output/'progress.json')
    assert progress['fitted_candidates']==6 and progress['resumed_candidates']==0
    assert result['identity']['numerical_policy']['dtype']=='float32'
    assert result['identity']['numerical_policy']['cublas_workspace']==':4096:8'
