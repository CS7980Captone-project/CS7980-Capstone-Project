"""Shared finite-value regression metrics."""
import numpy as np
from scipy.stats import spearmanr

def metrics(target, prediction):
    from sklearn.metrics import r2_score
    if len(target) < 2 or not np.isfinite(target).all() or not np.isfinite(prediction).all():
        raise ValueError("Metrics require at least two finite predictions and targets")
    constant_target = np.ptp(target) == 0
    constant_prediction = np.ptp(prediction) == 0
    r2 = None if constant_target else float(r2_score(target, prediction))
    rho = None if constant_target or constant_prediction else float(spearmanr(target, prediction).statistic)
    return {"r2": r2, "spearman": rho,
            "r2_status": "constant_target" if constant_target else "defined",
            "spearman_status": ("constant_target" if constant_target else
                                "constant_prediction" if constant_prediction else "defined")}




def aggregate_seeds(rows, seeds):
    """Metric mean/SD is deliberately different from an ensemble prediction."""
    if [r['seed'] for r in rows] != seeds:
        raise ValueError('All predetermined MLP seeds required')
    result = {}
    for split in ('train', 'validation', 'test'):
        result[split] = {}
        for key in ('r2', 'spearman'):
            values = [r[split][key] for r in rows]
            defined = all(v is not None and np.isfinite(v) for v in values)
            result[split][key] = {'mean': float(np.mean(values)) if defined else None,
                                 'sample_sd': float(np.std(values, ddof=1)) if defined else None,
                                 'status': 'defined' if defined else 'undefined_in_at_least_one_seed'}
    return result


def evaluate_mlp(h5, ids, indices, y, chosen, selection, settings, output, identity_sha, features, stop, progress):
    from pathlib import Path
    from ...artifacts import manifest_fingerprint
    from .checkpoints import load_record, digest, atomic_csv, commit_record, SafeProbeStop, CorruptProbeCheckpoint
    from .fit import candidate_directory
    from .estimators.mlp import load_best
    output = Path(output)
    results = []
    for parameter in selection['selected_parameters']:
        if stop.requested:
            raise SafeProbeStop()
        seed = parameter['seed']
        directory = candidate_directory(output, chosen['layer_index'], chosen['selected_candidate_id'], seed)
        path = directory/parameter['best_file']
        if digest(path) != parameter['best_sha256']:
            raise CorruptProbeCheckpoint('Selected MLP parameters changed')
        destination = output/'evaluation'/f'seed_{seed}.csv'
        record_path = destination.with_suffix('.json')
        record = load_record(record_path, identity_sha)
        if record:
            if (record['selection_sha256'] != manifest_fingerprint(selection) or
                    record['predictions_sha256'] != digest(destination) or record['parameter_sha256'] != digest(path)):
                raise CorruptProbeCheckpoint('MLP evaluation checkpoint changed')
            results.append(record['metrics'])
            continue
        model = load_best(path, parameter['binding'], settings['device'])
        source = next(r for r in chosen['seed_records'] if r['seed']==seed and r['candidate_id']==chosen['selected_candidate_id'])
        row = {'seed': seed, 'layer_index': chosen['layer_index'], 'candidate_id': chosen['selected_candidate_id'],
               'best_epoch': source['best_epoch'], 'train_fit': source['train_fit'], 'inner_stop': source['inner_stop']}
        predictions = []
        for split, idx in indices.items():
            prediction = model.predict(features(h5, idx, chosen['position']))
            row[split] = metrics(y[idx], prediction)
            for i, value in zip(idx, prediction, strict=True):
                predictions.append({'seed': seed, 'sample_id': ids[i], 'split': split,
                     'layer_index': chosen['layer_index'], 'candidate_id': chosen['selected_candidate_id'],
                     'target': float(y[i]), 'prediction': float(value)})
        atomic_csv(destination, list(predictions[0]), predictions)
        commit_record(record_path, {'identity_sha256': identity_sha, 'selection_sha256': manifest_fingerprint(selection),
                      'parameter_sha256': digest(path), 'predictions_sha256': digest(destination), 'metrics': row})
        results.append(row)
        progress()
    return results, aggregate_seeds(results, settings['seeds'])
