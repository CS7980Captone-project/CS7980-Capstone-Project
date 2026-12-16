"""Dependency-light shared checkpoint records and neural grid identities.

Reporting reads metadata/hashes only; it does not import torch, sklearn or h5py.
"""
import hashlib
import json
from pathlib import Path


def manifest_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class CorruptProbeCheckpoint(ValueError):
    pass


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CorruptProbeCheckpoint(f"Unreadable checkpoint {path}: {exc}") from exc


def load_record(path, identity_sha256, parameter_path=None):
    if not path.exists():
        return None  # An orphan temporary/NPZ without the commit record is pending.
    record = read_json(path)
    if record.get("identity_sha256") != identity_sha256 or record.get("status") != "completed":
        raise CorruptProbeCheckpoint(f"Checkpoint identity/status mismatch: {path}")
    if parameter_path is not None and (not parameter_path.exists() or digest(parameter_path) != record.get("parameter_sha256")):
        raise CorruptProbeCheckpoint(f"Checkpoint parameter digest mismatch: {parameter_path}")
    if record.get("record_sha256") != manifest_fingerprint({k: v for k, v in record.items() if k != "record_sha256"}):
        raise CorruptProbeCheckpoint(f"Checkpoint record digest mismatch: {path}")
    return record


def inner_split(ids):
    ordered = sorted(ids, key=lambda x: (hashlib.sha256(('mlp-inner-v1|split_seed=2026|'+x).encode('utf-8')).hexdigest(), x))
    count = max(2, round(len(ids)*.15))
    if len(ids)-count < 2:
        raise ValueError('Insufficient inner fitting rows')
    stop_ids = set(ordered[:count])
    return {'algorithm': 'sha256:mlp-inner-v1|split_seed=2026|', 'fit_ids': [x for x in ordered if x not in stop_ids],
            'stop_ids': ordered[:count]}


def candidate_directory(output, layer, candidate_id, seed):
    return Path(output)/'checkpoints'/f'layer_{layer}'/candidate_id/f'seed_{seed}'


def checked_layer(output, layer, identity_sha, settings):
    output = Path(output)
    params = output/f'layer_{layer}.parameters.json'
    record = load_record(output/'checkpoints'/f'layer_{layer}.json', identity_sha, params)
    if record is None:
        return None
    expected = [(c['id'], seed) for c in settings['configs'] for seed in settings['seeds']]
    if [(r['candidate_id'], r['seed']) for r in record['seed_records']] != expected:
        raise CorruptProbeCheckpoint('Incomplete MLP layer seed/config grid')
    for r in record['seed_records']:
        directory = candidate_directory(output, layer, r['candidate_id'], r['seed'])
        committed = load_record(directory/'complete.json', identity_sha)
        if committed != r or digest(directory/r['best_file']) != r['best_sha256']:
            raise CorruptProbeCheckpoint('MLP complete candidate changed')
    return record


