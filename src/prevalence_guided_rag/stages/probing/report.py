"""Evidence-bound MLP verification, comparisons and exports; never fit or load weights."""
import argparse
import csv
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ... import aicr_ridge_report as base
from ...data import validate_splits
from .. import stage7_mlp
from .reporting import verify_results, verify_selection


def validate_source(run, artifact_receipt, expected_job, selection_only=False, allow_synthetic=False):
    run = Path(run).resolve()
    frozen, config = base.read_json(run/'run.json'), base.read_json(run/'config.json')
    if (base.fingerprint({k:v for k,v in frozen.items() if k!='record_sha256'}) != frozen['record_sha256']
            or base.digest(run/'config.json') != frozen['config_sha256']
            or base.digest(run/'site.json') != frozen['site_sha256']):
        raise ValueError('MLP frozen run/config/site changed')
    output = Path(config['probe']['output'])
    identity = base.read_json(output/'run_identity.json')
    artifact = Path(frozen['artifact'])
    manifest, receipt = base.read_json(artifact.with_suffix('.manifest.json')), base.read_json(artifact_receipt)
    if (config['probe'].get('estimator') != 'mlp' or config['probe'].get('protocol') != stage7_mlp.PROTOCOL
            or config['probe'].get('preflight_layers') is not None or config['probe'].get('alphas')
            or identity['mlp'] != stage7_mlp.normalize(config['probe'].get('mlp'), manifest)
            or identity['code_commit'] != frozen['code_commit'] or identity['numerical_policy'] != stage7_mlp.NUMERICAL_POLICY
            or identity['artifact_manifest_sha256'] != base.fingerprint(manifest)
            or identity['artifact_file_sha256'] != receipt['artifact_file_sha256']
            or identity['artifact_manifest_sha256'] != receipt['artifact_manifest_sha256']
            or not receipt['formal_full_dataset_acceptance']):
        raise ValueError('MLP scientific input identity changed')
    validate_splits(manifest['splits'], manifest['sample_ids'])
    if not allow_synthetic and (identity['mlp']['development'] or len(manifest['sample_ids']) != 9108
            or manifest['layer_indices'] != list(range(64)) or manifest['hidden_dim'] != 5120
            or {k:len(v) for k,v in manifest['splits'].items()} != {'train':6375,'validation':1366,'test':1367}
            or manifest['sample_ids'] != manifest['plan']['sample_ids']):
        raise ValueError('Report requires complete formal MLP input')
    if identity['layer_indices'] != manifest['layer_indices'] or identity['n_samples'] != len(manifest['sample_ids']):
        raise ValueError('MLP layer/sample scope changed')
    audit = verify_selection(output, manifest)
    filename = 'selection_summary.json' if selection_only else 'summary.json'
    summary = base.read_json(output/filename)
    status = 'selection_frozen' if selection_only else 'completed'
    if (summary['status'] != status or str(summary['slurm_job_id']) != str(expected_job)
            or summary['identity'] != identity or summary['code_commit'] != frozen['code_commit']
            or summary['identity_sha256'] != base.fingerprint(identity)
            or summary['n_samples'] != len(manifest['sample_ids']) or summary['n_layers'] != len(manifest['layer_indices'])
            or summary['selection'] != audit['selection']):
        raise ValueError('MLP summary or expected job mismatch')
    records = [base.read_json(p) for p in (run/'logs').glob('stage4-*.json')]
    if not any(r.get('status') == status and r.get('exit_code') == 0 and r.get('code_commit') == frozen['code_commit']
               and r.get('config_sha256') == frozen['config_sha256'] and r.get('site_sha256') == frozen['site_sha256']
               and str(r.get('slurm',{}).get('SLURM_JOB_ID')) == str(expected_job) for r in records):
        raise ValueError('MLP scientific stage receipt missing')
    if selection_only:
        if (output/'summary.json').exists() or list((output/'evaluation').glob('*.csv')):
            raise ValueError('Selection-only acceptance cannot include test outputs')
        verified = {'status':'mlp_selection_verified','completed_fits':audit['completed_fits'],
                    'selection_sha256':audit['selection_sha256'],'test_evaluated':False}
    else:
        if summary['artifact'] != str(artifact) or summary['test_evaluated'] is not True:
            raise ValueError('MLP evaluation artifact/scope changed')
        verified = verify_results(output, manifest)
    return dict(run=run,probes=output,identity=identity,manifest=manifest,summary=summary,
                selection=audit['selection'],layers=audit['layers'],chosen=audit['chosen'],verified=verified)


def comparison_rows(mlp, ridge, ols):
    rows=[]
    for source,name in [(ridge,'Ridge'),(ols,'OLS')]:
        for split in ('train','validation','test'):
            m=source['summary']['selected_layer_metrics']
            rows.append(dict(estimator=name,seed='',split=split,layer=source['summary']['selected_layer'],
                             candidate=str(source['summary'].get('selected_alpha') or 'OLS'),
                             r2=m[split+'_r2'],rho=m[split+'_spearman'],r2_sd='',rho_sd='',fit_rows=6375))
    for r in mlp['summary']['seed_metrics']:
        for split in ('train','validation','test'):
            rows.append(dict(estimator='MLP',seed=r['seed'],split=split,layer=r['layer_index'],candidate=r['candidate_id'],
                             r2=r[split]['r2'],rho=r[split]['spearman'],r2_sd='',rho_sd='',fit_rows=5419))
    for split,m in mlp['summary']['aggregate_metrics'].items():
        rows.append(dict(estimator='MLP mean ± sample SD',seed='all3',split=split,
                         layer=mlp['summary']['selected_layer'],candidate=mlp['summary']['selected_candidate_id'],
                         r2=m['r2']['mean'],rho=m['spearman']['mean'],r2_sd=m['r2']['sample_sd'],
                         rho_sd=m['spearman']['sample_sd'],fit_rows=5419))
    return rows


def create_charts(mlp, ridge, ols, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir()
    charts={}
    def save(fig,name):
        for suffix in ('png','svg','pdf'):fig.savefig(output/f'{name}.{suffix}',dpi=170,bbox_inches='tight')
        charts[name]=output/f'{name}.png';plt.close(fig)
    for metric,label in [('r2','R²'),('spearman','Spearman ρ')]:
        fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
        for src,name,color in [(ridge,'Ridge',base.ORANGE),(ols,'OLS',base.MUTED)]:
            ax.plot([int(r['layer_index']) for r in src['metrics']],
                    [base.numeric(r['validation_'+metric]) for r in src['metrics']],label=name,color=color)
        layers=mlp['layers']; values=[];sds=[]
        candidate=mlp['summary']['selected_candidate_id']
        # Same shared configuration at every layer, selected before test.
        for l in layers:
            v=[r['validation'][metric] for r in l['seed_records'] if r['candidate_id']==candidate]
            values.append(np.mean(v));sds.append(np.std(v,ddof=1))
        x=np.array([l['layer_index'] for l in layers]);v=np.array(values);sd=np.array(sds)
        ax.plot(x,v,label=f'MLP {candidate}: seed mean',color=base.TEAL)
        ax.fill_between(x,v-sd,v+sd,color=base.TEAL,alpha=.16,label='MLP ± seed SD')
        ax.axvline(mlp['summary']['selected_layer'],color=base.TEAL,ls='--',alpha=.6)
        ax.set(xlabel='Text layer (0-based)',ylabel=label,title='Validation comparison; prior test exposure disclosed')
        ax.legend(frameon=False);save(fig,'validation_'+metric)
    fig,ax=plt.subplots(figsize=(10,5.4),layout='constrained')
    for r in mlp['chosen']['seed_records']:
        if r['candidate_id'] != mlp['summary']['selected_candidate_id']:continue
        ax.plot([h['epoch'] for h in r['history']],[h['stop_mse'] for h in r['history']],label=f"seed {r['seed']} (best {r['best_epoch']})")
    ax.set(xlabel='Epoch',ylabel='Inner-stop MSE',title='Selected layer/config: stopping uses train-internal data only')
    ax.legend(frameon=False);save(fig,'early_stopping')
    fig,axes=plt.subplots(1,3,figsize=(12,4),layout='constrained')
    for ax,seed in zip(axes,mlp['identity']['mlp']['seeds'],strict=True):
        rows=[r for r in base.read_csv(mlp['probes']/'evaluation'/f'seed_{seed}.csv') if r['split']=='test']
        y=np.array([float(r['target']) for r in rows]);p=np.array([float(r['prediction']) for r in rows])
        ax.scatter(y,p,s=7,alpha=.3,color=base.TEAL);lo=min(y.min(),p.min());hi=max(y.max(),p.max())
        ax.plot([lo,hi],[lo,hi],color=base.MUTED,lw=.8);ax.set(title=f'Seed {seed}',xlabel='Target log1p(citations)',ylabel='Prediction')
    save(fig,'test_seed_predictions')
    return charts


def generate(mlp_run,ridge_run,ols_run,artifact_receipt,mlp_job,ridge_job,ols_job,output,font,allow_synthetic=False):
    mlp=validate_source(mlp_run,artifact_receipt,mlp_job,allow_synthetic=allow_synthetic)
    ridge=base.validate_source(ridge_run,artifact_receipt,ridge_job)
    ols=base.validate_source(ols_run,artifact_receipt,ols_job)
    if ridge['estimator']!='ridge' or ols['estimator']!='ols' or any(src['manifest']!=mlp['manifest'] for src in (ridge,ols)):
        raise ValueError('MLP/Ridge/OLS must share the identical accepted representation')
    output=Path(output);output.mkdir(parents=True,exist_ok=False)
    charts=create_charts(mlp,ridge,ols,output/'figures')
    rows=comparison_rows(mlp,ridge,ols)
    with (output/'comparison_metrics.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    s=mlp['summary'];test=s['aggregate_metrics']['test']
    def slide(title,bullets,chart=None):return dict(title=title,subtitle='Qwen fixed-split follow-up · mean metrics, no ensemble',bullets=bullets,chart=chart)
    specs=[
      slide('Qwen：Ridge / OLS / MLP',[
        f"MLP test R²\n{base.pretty(test['r2']['mean'])} ± {base.pretty(test['r2']['sample_sd'])}\n三seed均值 / sample SD",
        f"MLP test ρ\n{base.pretty(test['spearman']['mean'])} ± {base.pretty(test['spearman']['sample_sd'])}\n不是ensemble指标",
        f"冻结层 {s['selected_layer']} / {s['selected_candidate_id']}\n历史test已查看。\n无显著性/因果结论。"]),
      slide('共同输入与拟合范围差异', ['同一9108篇论文。\n同一64层×5120维表示。\n目标log1p(citations)。',
        'MLP inner-fit 5419。\nInner-stop 956。\nScaler只拟合inner-fit。',
        'Ridge/OLS拟合6375。\nMLP无train+val重拟合。\n不能仅归因于非线性。']),
      slide('事先固定的MLP协议',['5120→64→1 / ReLU。\nAdamW / float32。\n无AMP / TF32。',
        '两个learning rates。\n三个固定seed。\n64×2×3=384 fits。',
        'Train内部早停。\nValidation共享选层/配置。\n随后只评估选中三seed。']),
      slide('逐层Validation R²',['MLP带为seed SD，\n不是置信区间。\n各方法按各自validation选层。'],'validation_r2'),
      slide('逐层Validation Spearman ρ',['不按test选择seed。\n固定MLP共享配置。\n不隐去负分。'],'validation_spearman'),
      slide('早停与最佳checkpoint',['仅用inner-stop MSE。\n恢复最佳epoch。\n外层validation不决定epoch。'],'early_stopping'),
      slide('冻结层：三个seed的test预测',['分别保存三份预测。\n均值指标不等于\n平均预测的指标。'],'test_seed_predictions'),
      slide('验收与解释边界',[f"科学作业 {mlp_job}\n384 fits完整核验。\n27324预测行复核。",
        '来源/选择/参数hash核验。\nSSE与rank独立复算。\n历史线性结果不覆盖。',
        '历史test暴露已披露。\n没有生成/评分/CV。\n后续实验另行批准。'])]
    layout=base.create_deck(specs,charts,output,Path(font))
    (output/'qwen_fixed_ridge_baseline.pptx').rename(output/'qwen_mlp_ridge_ols_comparison.pptx')
    (output/'ridge_slides_preview.pdf').rename(output/'mlp_comparison_slides_preview.pdf')
    # Override the reused renderer's old title without changing its legacy API.
    from pptx import Presentation
    deck=Presentation(output/'qwen_mlp_ridge_ols_comparison.pptx')
    deck.core_properties.title='Prevalence-Guided RAG · Qwen Ridge / OLS / MLP comparison'
    deck.save(output/'qwen_mlp_ridge_ols_comparison.pptx')
    report='# Qwen Ridge / OLS / MLP comparison\n\n'
    report+='|Method / seed|Split|Layer|R²|ρ|R² SD|ρ SD|Fit rows|\n|---|---|---:|---:|---:|---:|---:|---:|\n'
    for r in rows:
        report+=f"|{r['estimator']} {r['seed']}|{r['split']}|{r['layer']}|{r['r2']}|{r['rho']}|{r['r2_sd']}|{r['rho_sd']}|{r['fit_rows']}|\n"
    report+='\nMLP uses inner-fit5419, inner-stop956; Ridge/OLS fit6375. No refit or ensemble.\n'
    report+='Historical test exposure disclosed. Mean±sample SD measures seed variation, not a confidence interval.\n'
    report+='Ridge LSQR/float32 and OLS gelsd/float64 also differ in numerical protocol. No causal/significance claim.\n'
    report+='Editable PPTX and same-content PDF/PNG previews; native PowerPoint/LibreOffice rendering not verified.\n'
    (output/'REPORT.md').write_text(report,encoding='utf-8')
    (output/'NEXT_TASKS.md').write_text('Review the three-method results and archive/backup identities.\nAny matched-data linear comparison, new architecture, CV, Mistral, generation or scoring requires a separate protocol and budget.\nDo not retune this run after inspecting test.\n',encoding='utf-8')
    sources=[mlp['run']/'run.json',mlp['probes']/'summary.json',mlp['probes']/'selection.json']
    sources += [mlp['probes']/'evaluation'/f'seed_{seed}.csv' for seed in mlp['identity']['mlp']['seeds']]
    sources += [src['probes']/name for src in (ridge,ols) for name in ('summary.json','selection.json')]
    receipt=dict(status='mlp_comparison_report_generated_and_verified',observed_utc=datetime.now(timezone.utc).isoformat(),
                 report_job_id=os.environ.get('SLURM_JOB_ID'),mlp_job_id=str(mlp_job),ridge_job_id=str(ridge_job),ols_job_id=str(ols_job),
                 source_files_sha256={str(p):base.digest(p) for p in sources},verification=mlp['verified'],
                 layout_validation=layout,metrics=rows,model_fit_in_report=False,ensemble=False,
                 prior_test_results_observed=True,fit_scope_differs=True,synthetic=allow_synthetic,
                 report_python=sys.executable,report_source_sha256={str(Path(__file__)):base.digest(Path(__file__)),str(Path(base.__file__)):base.digest(Path(base.__file__))})
    (output/'report-receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    files=sorted(p for p in output.rglob('*') if p.is_file())
    (output/'FILES.sha256').write_text(''.join(base.digest(p)+'  '+str(p.relative_to(output))+'\n' for p in files))
    with zipfile.ZipFile(output/'mlp_ridge_ols_report_bundle.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[output/'FILES.sha256']:z.write(p,p.relative_to(output))
    return receipt


def completed_job(job):
    if not re.fullmatch(r'[0-9]+',str(job)):raise ValueError('Expected real Job ID')
    status=subprocess.check_output(['sacct','-nPX','-j',str(job),'-o','JobID,State,ExitCode'],text=True)
    if not any(r.split('|')[:3]==[str(job),'COMPLETED','0:0'] for r in status.splitlines()):
        raise ValueError('Expected completed parent allocation')


def export_english(source, output, font, allow_synthetic=False):
    """Translate a verified report's presentation; reuse figures, never predict."""
    source, output = Path(source).resolve(), Path(output)
    original = base.read_json(source/'report-receipt.json')
    if (original.get('status') != 'mlp_comparison_report_generated_and_verified'
            or original.get('synthetic') is not False and not allow_synthetic
            or original['verification']['status'] != 'mlp_metrics_verified'):
        raise ValueError('Expected accepted real MLP comparison report')
    for line in (source/'FILES.sha256').read_text().splitlines():
        checksum, name = line.split('  ', 1)
        path = (source/name).resolve()
        if not path.is_relative_to(source) or base.digest(path) != checksum:
            raise ValueError('Source report checksum changed: '+name)
    rows = original['metrics']
    mlp = next(r for r in rows if r['estimator']=='MLP mean ± sample SD' and r['split']=='test')
    ridge = next(r for r in rows if r['estimator']=='Ridge' and r['split']=='test')
    ols = next(r for r in rows if r['estimator']=='OLS' and r['split']=='test')
    def slide(title, bullets, chart=None):
        return dict(title=title, subtitle='Qwen fixed-split follow-up | Historical test exposure disclosed',
                    bullets=bullets, chart=chart)
    specs = [
      slide('Qwen: Ridge, OLS and MLP probes', [
        f"Ridge: layer {ridge['layer']}\nTest R² {ridge['r2']:.3f}\nSpearman ρ {ridge['rho']:.3f}",
        f"OLS: layer {ols['layer']}\nTest R² {ols['r2']:.3f}\nSpearman ρ {ols['rho']:.3f}",
        f"MLP: layer {mlp['layer']} / {mlp['candidate']}\nR² {mlp['r2']:.3f} ± {mlp['r2_sd']:.3f}\nρ {mlp['rho']:.3f} ± {mlp['rho_sd']:.3f}\nMean ± sample SD; 3 seeds"]),
      slide('Shared inputs; different fitting scopes', [
        'Same 9,108 papers.\nSame 64-layer, 5,120-\ndimensional representations.\nTarget: log1p(citations).',
        'MLP: 5,419 fitting rows.\n956 inner-stopping rows.\nScaler fitted only on\nthe inner-fitting subset.',
        'Ridge/OLS: 6,375 fit rows.\nMLP has no train+val refit.\nDifferences cannot isolate\nnonlinearity alone.']),
      slide('Prespecified MLP protocol', [
        '5120 → 64 → 1, ReLU.\nAdamW; float32.\nNo AMP or TF32.',
        'Two learning rates.\nThree fixed seeds.\n64 × 2 × 3 = 384 fits.',
        'Train-internal early stop.\nValidation selects one\nshared layer/configuration.\nThen test the three seeds.']),
      slide('Layerwise validation R²', [
        'MLP band: seed SD,\nnot a confidence interval.\nEach method selects its\nlayer using validation.'], 'validation_r2'),
      slide('Layerwise validation Spearman ρ', [
        'No test-based seed choice.\nOne shared MLP configuration.\nNegative scores are retained.'], 'validation_spearman'),
      slide('Early stopping and best checkpoints', [
        'Inner-stop MSE only.\nRestore the best epoch.\nOuter validation does not\ndetermine stopping epochs.'], 'early_stopping'),
      slide('Frozen layer: test predictions by seed', [
        'Three separate prediction sets.\nMean metrics differ from\nmetrics of averaged predictions.\nNo ensemble is reported.'], 'test_seed_predictions'),
      slide('Acceptance and interpretation limits', [
        f"Scientific job {original['mlp_job_id']}\nAll 384 fits audited.\n27,324 prediction rows\nindependently checked.",
        'Source/selection/weight\nchecksums verified.\nSSE R² and rank correlation\nindependently recomputed.',
        'Prior test exposure disclosed.\nNo causal/significance claim.\nNo generation, scoring or CV.\nFuture studies need approval.'])]
    output.mkdir(parents=True, exist_ok=False)
    shutil.copytree(source/'figures', output/'figures')
    charts={name:output/'figures'/f'{name}.png' for name in
            ('validation_r2','validation_spearman','early_stopping','test_seed_predictions')}
    layout=base.create_deck(specs, charts, output, Path(font), word_wrap=True)
    deck_path=output/'qwen_mlp_ridge_ols_comparison_en.pptx'
    (output/'qwen_fixed_ridge_baseline.pptx').rename(deck_path)
    (output/'ridge_slides_preview.pdf').rename(output/'mlp_comparison_slides_preview_en.pdf')
    from pptx import Presentation
    deck=Presentation(deck_path)
    deck.core_properties.title='Qwen Ridge / OLS / MLP comparison — English'
    for s in deck.slides:
        for shape in s.shapes:
            if shape.has_text_frame:
                if re.search(r'[\u3400-\u9fff]',shape.text):raise ValueError('Untranslated slide text')
                for paragraph in shape.text_frame.paragraphs:
                    for run in paragraph.runs:run.font.name='Calibri'
    deck.save(deck_path)
    layout['native_text_font']='Calibri'
    for name in ('comparison_metrics.csv','REPORT.md','NEXT_TASKS.md'):
        shutil.copy2(source/name, output/name)
    receipt={'status':'mlp_english_report_exported','observed_utc':datetime.now(timezone.utc).isoformat(),
             'report_job_id':os.environ.get('SLURM_JOB_ID'),'source_report':str(source),
             'source_report_receipt_sha256':base.digest(source/'report-receipt.json'),
             'source_files_manifest_sha256':base.digest(source/'FILES.sha256'),
             'language':'en','metrics_unchanged':True,'model_fit':False,'model_prediction':False,
             'synthetic':original['synthetic'],'layout_validation':layout,
             'native_text_font':'Calibri','native_powerpoint_rendering_verified':False,
             'export_source_sha256':base.digest(Path(__file__))}
    (output/'english-export-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    files=sorted(p for p in output.rglob('*') if p.is_file())
    (output/'FILES.sha256').write_text(''.join(base.digest(p)+'  '+str(p.relative_to(output))+'\n' for p in files))
    with zipfile.ZipFile(output/'mlp_ridge_ols_report_bundle_en.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in files+[output/'FILES.sha256']:z.write(p,p.relative_to(output))
    return receipt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('mlp-run','artifact-receipt','mlp-job','output'):p.add_argument('--'+name,required=True)
    for name in ('ridge-run','ols-run','ridge-job','ols-job','font'):p.add_argument('--'+name)
    mode=p.add_mutually_exclusive_group();mode.add_argument('--selection-only',action='store_true');mode.add_argument('--verify-only',action='store_true')
    a=p.parse_args()
    if not os.environ.get('SLURM_JOB_ID') or socket.gethostname().split('.')[0]=='login':
        raise SystemExit('MLP verification/exports require approved compute allocation')
    # A post-stage audit inside its own still-running allocation is permitted;
    # final success must also be checked externally after that allocation ends.
    if str(a.mlp_job)!=os.environ['SLURM_JOB_ID']:completed_job(a.mlp_job)
    if a.selection_only or a.verify_only:
        result=validate_source(a.mlp_run,a.artifact_receipt,a.mlp_job,selection_only=a.selection_only)['verified']
        Path(a.output).write_text(json.dumps(result,indent=2)+'\n')
    else:
        if not all((a.ridge_run,a.ols_run,a.ridge_job,a.ols_job)):p.error('Comparison requires both linear baselines and Job IDs')
        completed_job(a.ridge_job);completed_job(a.ols_job)
        result=generate(a.mlp_run,a.ridge_run,a.ols_run,a.artifact_receipt,a.mlp_job,a.ridge_job,a.ols_job,a.output,
                        a.font or '/usr/share/fonts/google-droid-sans-fonts/DroidSansFallbackFull.ttf')
    print(json.dumps({k:v for k,v in result.items() if k not in ('layout_validation','metrics')},ensure_ascii=False))
