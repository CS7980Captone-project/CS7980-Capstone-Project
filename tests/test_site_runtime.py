"""Portable control plane contracts with synthetic/tiny offline artifacts only."""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import yaml
from test_workflow_checks import artifact_config
from test_stages import tiny_config
from prevalence_guided_rag.config import PROJECT_ROOT, load_config, load_site
from prevalence_guided_rag.site_runtime import freeze_run, read_run, execution, render_job, digest
from prevalence_guided_rag.stages.stage4_probe import run_probes


@pytest.fixture
def portable(artifact_config, tmp_path):
    artifact, config = artifact_config
    base = tmp_path / "site files"
    base.mkdir()
    site = dict(site_version=1, name="offline-test", workspace_root="../storage root", python=sys.executable,
                hf_home="${workspace}/hf-cache", scheduler=dict(cpus=1, partition="verified-cpu", account="test-project",
                  memory="4G", time="00:10:00", signal_seconds=60, gpu={}))
    path = base / "site.yaml"
    path.write_text(yaml.safe_dump(site), encoding="utf-8")
    cfg = tmp_path / "experiment.yaml"
    cfg.write_text(yaml.safe_dump(config), encoding="utf-8")
    return artifact, config, cfg, path, tmp_path / "runs/one"


def test_missing_site_does_not_fall_back_to_explorer():
    with pytest.raises(ValueError, match="workspace_root"):
        load_site(PROJECT_ROOT / "configs/sites/aicr.example.yaml")


def test_ordered_inheritance_and_unknown_substitution(portable):
    artifact, _, cfg, site, run = portable
    fixed = load_config(PROJECT_ROOT / "configs/experiments/qwen32.yaml")
    cv = load_config(PROJECT_ROOT / "configs/experiments/qwen32_cv.yaml")
    old = load_config(PROJECT_ROOT / "configs/qwen32.yaml")
    assert fixed["model"] == old["model"] and fixed["split"] == old["split"]
    assert cv["probe"]["cv"]["n_splits"] == 5
    fixed["dataset"]["path"] = "${unset}/papers.csv"
    cfg.write_text(yaml.safe_dump(fixed))
    with pytest.raises(ValueError, match="Unresolved"):
        freeze_run(cfg, site, run, artifact)


def test_freeze_independent_of_cwd_and_live_config_edits(portable, monkeypatch, tmp_path):
    artifact, config, cfg, site, run = portable
    monkeypatch.chdir(tmp_path)
    # Fixtures may live on another Windows drive; scientific relative configs
    # still resolve from code root, regardless of the invoking cwd.
    assert load_config('configs/experiments/qwen32.yaml')['split']['seed'] == 42
    r = freeze_run(cfg, site, run, artifact)
    with pytest.raises(FileExistsError):
        freeze_run(cfg, site, run, artifact)
    cfg.write_text("invalid live yaml: [")
    site.write_text("invalid live yaml: [")
    actual, frozen_site, checked = read_run(run)
    assert actual["dataset"] == config["dataset"]
    assert actual["extraction"]["output"] == str(artifact.resolve())
    assert actual["probe"]["output"] == str(run / "probes")
    assert Path(frozen_site["workspace_root"]).name == "storage root"
    assert checked == r


@pytest.mark.parametrize("name", ["config.json", "site.json", "run.json"])
def test_changed_frozen_metadata_refused(portable, name):
    artifact, _, cfg, site, run = portable
    freeze_run(cfg, site, run, artifact)
    (run / name).write_text('{}')
    with pytest.raises((ValueError, KeyError)):
        read_run(run)


def test_code_and_dataset_changes_refused(portable, monkeypatch):
    import prevalence_guided_rag.site_runtime as rt
    artifact, config, cfg, site, run = portable
    freeze_run(cfg, site, run, artifact)
    real = rt.implementation
    monkeypatch.setattr(rt, "implementation", lambda: {})
    with pytest.raises(ValueError, match="runtime code changed"): read_run(run)
    monkeypatch.setattr(rt, "implementation", real)
    Path(config["dataset"]["path"]).write_text('changed')
    with pytest.raises(ValueError, match="dataset changed"): read_run(run)


def test_two_runs_share_readonly_artifact_and_record_source(portable, monkeypatch):
    artifact, config, cfg, site, run = portable
    before = digest(artifact)
    one = freeze_run(cfg, site, run, artifact)
    other = run.with_name("two")
    freeze_run(cfg, site, other, artifact)
    for output in [run, other]:
        with execution(output, "stage4") as (settings, record):
            assert os.environ["HF_HUB_CACHE"].endswith('hf-cache' + os.sep + 'hub')
            result = run_probes(settings)
            record.update(status=result["status"])
        assert json.loads(next((output / "logs").glob('*.json')).read_text())["input_manifest_sha256"]
    assert digest(artifact) == before
    for layer in range(2):
        with np.load(run / f'probes/layer_{layer}.npz', allow_pickle=False) as a, np.load(other / f'probes/layer_{layer}.npz', allow_pickle=False) as b:
            for key in a.files: np.testing.assert_array_equal(a[key], b[key])


def test_generated_cpu_job_no_gpu_and_gpu_fails_unconfigured(portable, tmp_path):
    artifact, config, cfg, site, run = portable
    freeze_run(cfg, site, run, artifact)
    script = render_job(run, 'stage4', resume=True, evaluate_test=True)
    text = script.read_text()
    assert '--gres' not in text and '--gpus' not in text and '--partition=verified-cpu' in text
    assert '--resume --evaluate-test' in text and '--no-requeue' in text
    bash = 'F:/Program Files/Git/bin/bash.exe' if os.name == 'nt' else shutil.which('bash')
    if bash: subprocess.run([bash, '-n', str(script)], check=True)
    with pytest.raises(FileExistsError): render_job(run, 'stage4')
    config['model']['require_single_gpu'] = True
    cfg.write_text(yaml.safe_dump(config))
    gpu_run = run.with_name('gpu')
    freeze_run(cfg, site, gpu_run, artifact)
    with pytest.raises(ValueError, match='GPU request'): render_job(gpu_run, 'stage2')


def test_aicr_rejects_unallocated_execution(portable, monkeypatch):
    artifact, _, cfg, site, run = portable
    settings = yaml.safe_load(site.read_text());settings['name']='aicr'
    site.write_text(yaml.safe_dump(settings))
    freeze_run(cfg, site, run, artifact)
    monkeypatch.delenv('SLURM_JOB_ID',raising=False)
    with pytest.raises(RuntimeError, match='allocated compute'):
        with execution(run,'stage4'): pytest.fail('must not reach training')


@pytest.mark.parametrize('key', ['partition','account','memory','time'])
def test_unfilled_scheduler_refused_before_job_creation(portable, key):
    artifact, _, cfg, site, run = portable
    settings=yaml.safe_load(site.read_text());settings['scheduler'][key]=None
    site.write_text(yaml.safe_dump(settings))
    freeze_run(cfg,site,run,artifact)
    with pytest.raises(ValueError, match='scheduler resource'): render_job(run,'stage4')
    assert not (run/'stage4.sbatch').exists()


def test_input_identity_and_environment_restoration(portable, monkeypatch):
    artifact, _, cfg, site, run = portable
    freeze_run(cfg,site,run,artifact)
    monkeypatch.setenv('HF_HOME','caller-cache')
    with execution(run,'stage3') as (_, record): record['status']='completed'
    assert os.environ['HF_HOME']=='caller-cache'
    artifact.with_suffix('.manifest.json').write_text('{}')
    with pytest.raises(ValueError,match='artifact manifest changed'): read_run(run)


def test_render_verified_gpu_values_without_hardware_use(portable):
    artifact,config,cfg,site,run=portable
    config['model']['require_single_gpu']=True
    cfg.write_text(yaml.safe_dump(config))
    settings=yaml.safe_load(site.read_text())
    settings['scheduler']['gpu']=dict(gres='gpu:verified:1',constraint='verified80',expected_name_regex='SyntheticGPU',minimum_memory_mib=80000)
    site.write_text(yaml.safe_dump(settings))
    freeze_run(cfg,site,run,artifact)
    text=render_job(run,'stage2').read_text()
    assert '--gres=gpu:verified:1' in text and '--constraint=verified80' in text
    cpu=render_job(run,'stage4').read_text()
    assert '--gres' not in cpu and '--constraint' not in cpu


def test_cli_snapshot_stage3_and_probe_resume(portable, tmp_path):
    artifact, config, cfg, site, run = portable
    config['probe'].update(protocol='train_only_kfold_v1',cv=dict(n_splits=5,shuffle=True,random_state=42,prior_test_results_observed=True))
    cfg.write_text(yaml.safe_dump(config))
    freeze_run(cfg, site, run, artifact)
    cli=[sys.executable,str(PROJECT_ROOT/'scripts/prevalence_pipeline.py')]
    def invoke(stage,*args):
        return subprocess.run(cli+[stage,'--run',str(run),*args],cwd=tmp_path,capture_output=True,text=True,timeout=90)
    assert invoke('stage3').returncode==0
    first=invoke('stage4','--resume','--max-layers','1','--selection-only')
    assert first.returncode==75,first.stderr
    done=invoke('stage4','--resume','--selection-only')
    assert done.returncode==0,done.stderr
    selection=(run/'probes/selection.json').read_bytes()
    assert not (run/'probes/summary.json').exists()
    test=invoke('stage4','--resume','--evaluate-test')
    assert test.returncode==0,test.stderr
    assert selection==(run/'probes/selection.json').read_bytes()
    assert json.loads((run/'probes/summary.json').read_text())['n_layers']==2


def test_existing_schema2_relocation_preserves_manifest(tiny_config, tmp_path):
    from prevalence_guided_rag.stages.stage2_extract import run_extraction
    from prevalence_guided_rag.stages.stage3_accept import check_hidden_states
    artifact=run_extraction(tiny_config)
    prior = artifact.read_bytes()
    manifest = artifact.with_suffix('.manifest.json').read_bytes()
    target=tmp_path/'new storage';target.mkdir()
    moved=target/'relocated.h5';moved.write_bytes(prior)
    for suffix in ['.manifest.json','.splits.json']:
        shutil.copy2(artifact.with_suffix(suffix),moved.with_suffix(suffix))
    data=target/'papers.csv';shutil.copy2(tiny_config['dataset']['path'],data)
    settings=copy.deepcopy(tiny_config);settings['dataset']['path']=str(data)
    settings['extraction']['output']=str(moved)
    result=check_hidden_states(moved,settings,require_full=True)
    assert result['status']=='passed'
    assert moved.with_suffix('.manifest.json').read_bytes()==manifest and artifact.read_bytes()==prior


def test_multi_gpu_resource_rejected(portable):
    artifact,config,cfg,site,run=portable
    config['model']['require_single_gpu']=True
    cfg.write_text(yaml.safe_dump(config))
    settings=yaml.safe_load(site.read_text())
    settings['scheduler']['gpu']=dict(gres='gpu:verified:2',expected_name_regex='GPU',minimum_memory_mib=80000)
    site.write_text(yaml.safe_dump(settings))
    freeze_run(cfg,site,run,artifact)
    with pytest.raises(ValueError,match='exactly one GPU'): render_job(run,'stage2')


def test_mlp_workspace_precedes_gpu_initialization_boundary(portable, monkeypatch):
    import prevalence_guided_rag.site_runtime as runtime
    artifact, config, cfg, site, run = portable
    config['probe'].update(estimator='mlp', protocol='mlp_fixed_holdout_v1', mlp={'device':'cuda','pilot':True})
    cfg.write_text(yaml.safe_dump(config))
    freeze_run(cfg, site, run, artifact)
    monkeypatch.setenv('CUBLAS_WORKSPACE_CONFIG','previous-value')
    observed=[]
    def preflight(_site):
        observed.append(os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
        assert observed[-1]==':4096:8'
    monkeypatch.setattr(runtime,'gpu_preflight',preflight)
    with execution(run,'stage4'):
        assert observed==[':4096:8']
    assert os.environ['CUBLAS_WORKSPACE_CONFIG']=='previous-value'
