"""MLP result inspection: per-seed recomputation, no training or ensemble."""
import csv
from pathlib import Path

import numpy as np

from .records import manifest_fingerprint, digest, load_record, read_json
from .evaluation import aggregate_seeds


def independent_metrics(target, prediction):
    """Recompute using SSE and rank correlation, independently of fit metrics."""
    from scipy.stats import rankdata
    if len(target) < 2 or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError('Nonfinite or insufficient MLP predictions')
    constant_y, constant_p = np.ptp(target) == 0, np.ptp(prediction) == 0
    return {'r2': None if constant_y else float(1-np.sum((target-prediction)**2)/np.sum((target-target.mean())**2)),
            'spearman': None if constant_y or constant_p else float(np.corrcoef(rankdata(target), rankdata(prediction))[0, 1]),
            'r2_status': 'constant_target' if constant_y else 'defined',
            'spearman_status': 'constant_target' if constant_y else 'constant_prediction' if constant_p else 'defined'}


def verify_selection(output, manifest=None):
    """Audit the entire completed grid and reconstruct the validation-only choice."""
    from .records import checked_layer, inner_split
    from .selection import mlp_selection
    output = Path(output)
    identity = read_json(output/'run_identity.json')
    sha = manifest_fingerprint(identity)
    settings = identity['mlp']
    if (identity.get('estimator') != 'mlp' or identity.get('protocol') != 'mlp_fixed_holdout_v1'
            or identity.get('preflight_layers') is not None or settings['pilot']
            or settings['seeds'] != [17, 42, 2026]
            or settings['configs'] != [{'id': 'c00', 'learning_rate': .001}, {'id': 'c01', 'learning_rate': .0003}]
            or identity['fit_split'] != 'inner_fit_only' or identity['selection_split'] != 'validation'
            or identity['test_used_for_selection'] is not False):
        raise ValueError('Full MLP protocol/grid required')
    inner = read_json(output/'inner_split.json')
    if manifest is not None and inner != inner_split(manifest['splits']['train']):
        raise ValueError('MLP canonical inner split changed')
    inner_sha = manifest_fingerprint(inner)
    layers = []
    for layer in identity['layer_indices']:
        record = checked_layer(output, layer, sha, settings)
        if record is None or record['inner_split_sha256'] != inner_sha:
            raise ValueError('Missing MLP layer or changed inner split')
        for candidate in settings['configs']:
            rows = [r for r in record['seed_records'] if r['candidate_id'] == candidate['id']]
            expected = {'candidate_id': candidate['id']}
            for metric in ('r2', 'spearman'):
                values = [r['validation'][metric] for r in rows]
                if any(v is None or not np.isfinite(v) for v in values):
                    raise ValueError('Undefined MLP candidate validation')
                expected[metric] = float(np.mean(values))
            if next(r for r in record['candidates'] if r['candidate_id']==candidate['id']) != expected:
                raise ValueError('MLP candidate mean changed')
            for row in rows:
                binding = row['binding']
                if (binding['identity_sha256'] != sha or binding['inner_split_sha256'] != inner_sha
                        or binding['layer_index'] != layer or binding['candidate_id'] != row['candidate_id']
                        or binding['seed'] != row['seed'] or row['status'] != 'completed'):
                    raise ValueError('MLP fit binding changed')
        best = max(record['candidates'], key=lambda r:(r['r2'], r['spearman'], -[c['id'] for c in settings['configs']].index(r['candidate_id'])))
        if record['selected_candidate_id'] != best['candidate_id'] or record['validation'] != {k:best[k] for k in ('r2','spearman')}:
            raise ValueError('MLP per-layer validation choice changed')
        layers.append(record)
    chosen, expected = mlp_selection(layers, identity, sha, identity['artifact_manifest_sha256'])
    selection = read_json(output/'selection.json')
    frozen = read_json(output/'selection_summary.json')
    if (selection != expected or frozen['selection'] != selection or frozen['identity'] != identity
            or frozen['status'] != 'selection_frozen' or frozen['test_evaluated'] is not False
            or frozen['n_layers'] != len(layers)):
        raise ValueError('MLP frozen selection changed')
    return {'status': 'mlp_selection_verified', 'layers': layers, 'chosen': chosen,
            'completed_fits': sum(len(r['seed_records']) for r in layers), 'identity': identity,
            'selection': selection, 'selection_sha256': manifest_fingerprint(selection), 'test_evaluated': False}


def verify_results(output, manifest=None):
    output = Path(output)
    summary, selection, identity = [read_json(output/name) for name in ('summary.json', 'selection.json', 'run_identity.json')]
    sha = manifest_fingerprint(identity)
    if (summary.get('status') != 'completed' or summary.get('protocol') != 'mlp_fixed_holdout_v1'
            or summary['identity'] != identity or summary['identity_sha256'] != sha
            or summary['selection'] != selection or selection['identity_sha256'] != sha
            or selection['test_used_for_selection'] is not False):
        raise ValueError('MLP source/selection mismatch')
    rows = []
    ids_reference = None
    for seed in identity['mlp']['seeds']:
        path = output/'evaluation'/f'seed_{seed}.csv'
        record = load_record(path.with_suffix('.json'), sha)
        if not record or record['selection_sha256'] != manifest_fingerprint(selection) or record['predictions_sha256'] != digest(path):
            raise ValueError('MLP prediction checkpoint changed')
        parameter = next(v for v in selection['selected_parameters'] if v['seed']==seed)
        from .records import candidate_directory
        parameter_path = candidate_directory(output, selection['selected_layer'], selection['selected_candidate_id'], seed)/parameter['best_file']
        if record['parameter_sha256'] != parameter['best_sha256'] or digest(parameter_path) != parameter['best_sha256']:
            raise ValueError('MLP evaluated parameter mismatch')
        with path.open(encoding='utf-8', newline='') as f:
            predictions = list(csv.DictReader(f))
        ids = [(r['sample_id'], r['split']) for r in predictions]
        if len(ids) != summary['n_samples'] or len(set(x[0] for x in ids)) != len(ids):
            raise ValueError('Missing or duplicate MLP prediction IDs')
        if ids_reference is not None and ids != ids_reference:
            raise ValueError('MLP seeds have different prediction IDs/splits')
        ids_reference = ids
        if manifest is not None:
            expected = {pid:split for split, group in manifest['splits'].items() for pid in group}
            if dict(ids) != expected or summary['split_counts'] != {k:len(v) for k,v in manifest['splits'].items()}:
                raise ValueError('MLP prediction canonical IDs/splits changed')
            targets = {r['sample_id']:float(r['target']) for r in predictions}
            import math
            citations=np.array(manifest['citation_counts'],dtype=np.int64)
            actual=np.array([targets[pid] for pid in manifest['sample_ids']],dtype=np.float64)
            if not np.all((actual==np.log1p(citations)) | (actual==np.array([math.log1p(int(c)) for c in citations]))):
                raise ValueError('MLP target differs from source citation count')
        if record['metrics'] != next(r for r in summary['seed_metrics'] if r['seed']==seed):
            raise ValueError('MLP summary per-seed metrics changed')
        row = {'seed': seed}
        for split, expected_count in summary['split_counts'].items():
            part = [r for r in predictions if r['split']==split]
            if len(part) != expected_count or any(int(r['seed'])!=seed or int(r['layer_index'])!=selection['selected_layer'] or r['candidate_id']!=selection['selected_candidate_id'] for r in part):
                raise ValueError('MLP prediction scope mismatch')
            row[split] = independent_metrics(np.array([float(r['target']) for r in part]), np.array([float(r['prediction']) for r in part]))
            for key in ('r2', 'spearman'):
                expected = record['metrics'][split][key]
                actual = row[split][key]
                if (actual is None)!=(expected is None) or (actual is not None and not np.isclose(actual, expected, rtol=1e-9, atol=1e-10)):
                    raise ValueError('MLP saved predictions disagree with metrics')
        rows.append(row)
    aggregate = aggregate_seeds(rows, identity['mlp']['seeds'])
    for split in aggregate:
        for metric in aggregate[split]:
            a,b=aggregate[split][metric],summary['aggregate_metrics'][split][metric]
            if a['status'] != b['status'] or any((a[k] is None)!=(b[k] is None) or (a[k] is not None and not np.isclose(a[k], b[k],rtol=1e-9,atol=1e-10)) for k in ('mean','sample_sd')):
                raise ValueError('MLP seed aggregation changed')
    return {'status': 'mlp_metrics_verified', 'seeds': identity['mlp']['seeds'], 'aggregate_metrics': aggregate,
            'prediction_rows': summary['n_samples']*len(rows), 'ensemble': False, 'model_fit': False}
