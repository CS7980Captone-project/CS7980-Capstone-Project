"""Neural candidate adapter; uses the shared engine's data, stop and progress lifecycle."""
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

from ...artifacts import manifest_fingerprint, write_json
from .checkpoints import CorruptProbeCheckpoint, SafeProbeStop, commit_record, digest, load_record, read_json
from .evaluation import metrics
from .estimators import mlp
from .records import inner_split, candidate_directory, checked_layer


def fit_layer(output, layer, position, identity_sha, settings, X_train, y_train, train_ids, X_validation,
              y_validation, stop, on_epoch=None, epoch_cap=None):
    output = Path(output)
    split = inner_split(train_ids)
    split_sha = manifest_fingerprint(split)
    mapping = {pid: i for i, pid in enumerate(train_ids)}
    fit_idx = np.array([mapping[x] for x in split['fit_ids']])
    stop_idx = np.array([mapping[x] for x in split['stop_ids']])
    scaler = StandardScaler().fit(np.asarray(X_train[fit_idx], dtype=np.float64))
    scaler_sha = manifest_fingerprint({'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist()})
    split_path = output/'inner_split.json'
    if split_path.exists() and read_json(split_path) != split:
        raise CorruptProbeCheckpoint('Inner MLP split changed')
    if not split_path.exists():
        write_json(split_path, split)
    records, candidates = [], []
    for config in settings['configs']:
        group = []
        for seed in settings['seeds']:
            if stop.requested:
                raise SafeProbeStop()
            directory = candidate_directory(output, layer, config['id'], seed)
            binding = {'identity_sha256': identity_sha, 'layer_index': layer, 'candidate_id': config['id'],
                       'seed': seed, 'inner_split_sha256': split_sha, 'scaler_sha256': scaler_sha}
            record = load_record(directory/'complete.json', identity_sha)
            source = 'checkpoint' if record else 'fitted'
            if record:
                if record['binding'] != binding or digest(directory/record['best_file']) != record['best_sha256']:
                    raise CorruptProbeCheckpoint('MLP candidate identity/hash changed')
            else:
                model, details = mlp.fit_candidate(X_train[fit_idx], y_train[fit_idx], X_train[stop_idx],
                           y_train[stop_idx], scaler, directory, binding, settings, config, seed,
                           stop, on_epoch=on_epoch, epoch_cap=epoch_cap)
                record = commit_record(directory/'complete.json', {'identity_sha256': identity_sha, 'binding': binding,
                            'candidate_id': config['id'], 'seed': seed, **details,
                            'train': metrics(y_train, model.predict(X_train)),
                            'train_fit': metrics(y_train[fit_idx], model.predict(X_train[fit_idx])),
                            'inner_stop': metrics(y_train[stop_idx], model.predict(X_train[stop_idx])),
                            'validation': metrics(y_validation, model.predict(X_validation))})
            for name in ('r2', 'spearman'):
                if record['validation'][name] is None:
                    raise ValueError('Undefined MLP validation metric cannot select a candidate')
            records.append(record)
            group.append(record)
            if on_epoch:
                on_epoch({'event': 'candidate_complete', 'source': source, 'epoch': record['epochs'],
                          'seed': seed, 'candidate_id': config['id']})
        candidates.append({'candidate_id': config['id'],
                  'r2': float(np.mean([r['validation']['r2'] for r in group])),
                  'spearman': float(np.mean([r['validation']['spearman'] for r in group]))})
    chosen = max(candidates, key=lambda c: (c['r2'], c['spearman'], -[x['id'] for x in settings['configs']].index(c['candidate_id'])))
    selected = [r for r in records if r['candidate_id'] == chosen['candidate_id']]
    parameters = {'identity_sha256': identity_sha, 'layer_index': layer, 'inner_split_sha256': split_sha,
                  'seed_parameters': [{'candidate_id': r['candidate_id'], 'seed': r['seed'],
                                       'best_file': r['best_file'], 'best_sha256': r['best_sha256']} for r in records]}
    path = output/f'layer_{layer}.parameters.json'
    write_json(path, parameters)
    return {'layer_index': layer, 'position': position, 'alpha': None,
            'selected_candidate_id': chosen['candidate_id'], 'validation': {k: chosen[k] for k in ('r2', 'spearman')},
            'train': {k: float(np.mean([r['train'][k] for r in selected])) if all(r['train'][k] is not None for r in selected) else None for k in ('r2', 'spearman')},
            'candidates': candidates, 'seed_records': records, 'parameter_sha256': digest(path),
            'inner_split_sha256': split_sha}
