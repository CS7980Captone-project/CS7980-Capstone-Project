"""Float32 MLP with train-internal stopping and atomic epoch-boundary resume."""
import os
import random
import time
from pathlib import Path

import numpy as np

from ..checkpoints import CorruptProbeCheckpoint, SafeProbeStop, commit_record, digest, load_record


def configure(device, seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    if device not in ('cpu', 'cuda'):
        raise ValueError('MLP device must be cpu or cuda')
    if device == 'cuda' and (not torch.cuda.is_available() or torch.cuda.device_count() != 1):
        raise RuntimeError('MLP CUDA requires exactly one visible GPU')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    return torch


def network(dimension, width):
    import torch
    return torch.nn.Sequential(torch.nn.Linear(dimension, width), torch.nn.ReLU(), torch.nn.Linear(width, 1)).float()


def atomic_torch(path, value):
    import torch
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('wb') as f:
        torch.save(value, f)
        f.flush()
        os.fsync(f.fileno())
    temporary.replace(path)


def rng_state(generator):
    import torch
    n = np.random.get_state()
    return {'python': random.getstate(), 'numpy': [n[0], torch.tensor(n[1].astype(np.int64)), int(n[2]), int(n[3]), float(n[4])],
            'torch': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else [],
            'sampler': generator.get_state()}


def restore_rng(value, generator):
    import torch
    random.setstate(value['python'])
    n = value['numpy']
    np.random.set_state((n[0], n[1].numpy().astype(np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(value['torch'])
    if value['cuda']:
        torch.cuda.set_rng_state_all(value['cuda'])
    generator.set_state(value['sampler'])


class SavedMLP:
    def __init__(self, payload, device):
        torch = configure(device, payload['seed'])
        self.model = network(payload['dimension'], payload['width']).to(device)
        self.model.load_state_dict(payload['model'])
        self.model.eval()
        self.mean = payload['mean'].numpy()
        self.scale = payload['scale'].numpy()
        self.device, self.payload = device, payload

    def predict(self, X):
        import torch
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != len(self.mean) or not np.isfinite(X).all():
            raise ValueError('Invalid MLP prediction features')
        X = ((X-self.mean)/self.scale).astype(np.float32)
        parts = []
        with torch.inference_mode():
            for i in range(0, len(X), 1024):
                parts.append(self.model(torch.from_numpy(X[i:i+1024]).to(self.device)).flatten().cpu().numpy())
        result = np.concatenate(parts)
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite MLP prediction')
        return result


def load_best(path, expected, device='cpu'):
    import torch
    try:
        value = torch.load(path, map_location='cpu', weights_only=True)
        if value['binding'] != expected:
            raise ValueError('MLP checkpoint identity mismatch')
        for key in ('mean', 'scale'):
            if value[key].shape != (value['dimension'],) or not torch.isfinite(value[key]).all():
                raise ValueError('Invalid MLP scaler')
        if not (value['scale'] > 0).all() or any(not torch.isfinite(x).all() for x in value['model'].values()):
            raise ValueError('Nonfinite MLP model')
        return SavedMLP(value, device)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        raise CorruptProbeCheckpoint(f'Invalid MLP checkpoint: {path}: {exc}') from exc


def fit_candidate(X_fit, y_fit, X_stop, y_stop, scaler, directory, binding, settings, candidate, seed,
                  stop, on_epoch=None, epoch_cap=None):
    """No outer-validation/test input. Resume restores optimizer, best and all RNGs."""
    device = settings['device']
    torch = configure(device, seed)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dimension = X_fit.shape[1]
    model = network(dimension, settings['width']).to(device)
    weights, biases = [], []
    for name, parameter in model.named_parameters():
        (weights if name.endswith('weight') else biases).append(parameter)
    optimizer = torch.optim.AdamW([{'params': weights, 'weight_decay': settings['weight_decay']},
                                  {'params': biases, 'weight_decay': 0.}],
                                 lr=candidate['learning_rate'], betas=(.9, .999), eps=1e-8,
                                 amsgrad=False, foreach=False, fused=False)
    generator = torch.Generator(device='cpu').manual_seed(seed)
    checkpoint_path = directory/'latest.json'
    latest = load_record(checkpoint_path, binding['identity_sha256'])
    epoch, best_score, best_path, patience, history = 0, None, None, 0, []
    if latest:
        path = directory/latest['file']
        if digest(path) != latest['file_sha256'] or latest['binding'] != binding:
            raise CorruptProbeCheckpoint('Latest MLP checkpoint identity/hash changed')
        state = torch.load(path, map_location='cpu', weights_only=True)
        required = {'model', 'optimizer', 'rng', 'epoch', 'best_score', 'best_file', 'patience', 'history', 'binding'}
        if not required <= state.keys() or state['binding'] != binding:
            raise CorruptProbeCheckpoint('Incomplete MLP resume state')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        epoch, best_score, patience, history = state['epoch'], state['best_score'], state['patience'], state['history']
        best_path = directory/state['best_file'] if state['best_file'] else None
        if best_path is not None and digest(best_path) != latest['best_sha256']:
            raise CorruptProbeCheckpoint('Best MLP checkpoint changed')
        restore_rng(state['rng'], generator)
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    to_tensor = lambda X: torch.from_numpy(((np.asarray(X, dtype=np.float64)-mean)/scale).astype(np.float32)).to(device)
    a, b = to_tensor(X_fit), torch.as_tensor(np.asarray(y_fit, dtype=np.float32), device=device).reshape(-1, 1)
    c, d = to_tensor(X_stop), torch.as_tensor(np.asarray(y_stop, dtype=np.float32), device=device).reshape(-1, 1)
    # Default MSE is the frozen P protocol; 'bce' (R labels) trains weighted BCE on logits and stops on unweighted log loss.
    if settings.get('loss', 'mse') == 'bce':
        weight = torch.tensor([float(settings['pos_weight'])], device=device)
        train_loss = lambda p, t: torch.nn.functional.binary_cross_entropy_with_logits(p, t, pos_weight=weight)
        stop_loss = torch.nn.functional.binary_cross_entropy_with_logits
    elif settings.get('loss', 'mse') == 'mse':
        train_loss = stop_loss = torch.nn.functional.mse_loss
    else:
        raise ValueError('MLP loss must be mse or bce')
    started = time.monotonic()
    while epoch < settings['max_epochs'] and patience < settings['patience']:
        if stop.requested:
            raise SafeProbeStop()
        order = torch.randperm(len(a), generator=generator)
        model.train()
        loss_total = 0.
        for first in range(0, len(order), settings['batch_size']):
            if stop.requested:
                raise SafeProbeStop()
            indices = order[first:first+settings['batch_size']].to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(a[indices])
            loss = train_loss(prediction, b[indices])
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite MLP training loss')
            loss.backward()
            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):
                raise ValueError('Nonfinite MLP gradient')
            optimizer.step()
            loss_total += float(loss.detach())*len(indices)
        model.eval()
        with torch.inference_mode():
            score = float(stop_loss(model(c), d))
        if not np.isfinite(score):
            raise ValueError('Nonfinite MLP stopping score')
        epoch += 1
        if best_score is None or best_score-score > settings['min_delta']:
            best_score, patience = score, 0
            best_path = directory/f'best-{epoch}.pt'
            atomic_torch(best_path, {'binding': binding, 'model': {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                        'mean': torch.from_numpy(mean.copy()), 'scale': torch.from_numpy(scale.copy()),
                        'dimension': dimension, 'width': settings['width'], 'seed': seed,
                        'epoch': epoch, 'stop_mse': score})
        else:
            patience += 1
        history.append({'epoch': epoch, 'fit_mse': loss_total/len(a), 'stop_mse': score})
        epoch_path = directory/f'epoch-{epoch}.pt'
        atomic_torch(epoch_path, {'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'rng': rng_state(generator),
                     'epoch': epoch, 'best_score': best_score, 'best_file': best_path.name, 'patience': patience,
                     'history': history, 'binding': binding})
        commit_record(checkpoint_path, {'identity_sha256': binding['identity_sha256'], 'binding': binding,
                      'file': epoch_path.name, 'file_sha256': digest(epoch_path), 'best_file': best_path.name,
                      'best_sha256': digest(best_path), 'epoch': epoch, 'best_score': best_score, 'patience': patience})
        # Only superseded files owned by this candidate, after the atomic commit.
        for pattern in ('epoch-*.pt', 'best-*.pt'):
            for old in directory.glob(pattern):
                if old not in (epoch_path, best_path):
                    old.unlink()
        if on_epoch:
            on_epoch({'epoch': epoch, 'seed': seed, 'candidate_id': candidate['id'], 'stop_mse': score})
        if epoch_cap is not None and epoch >= epoch_cap and epoch < settings['max_epochs'] and patience < settings['patience']:
            raise SafeProbeStop()
    if best_path is None:
        raise ValueError('MLP has no complete finite epoch')
    return load_best(best_path, binding, device), {'best_file': best_path.name, 'best_sha256': digest(best_path),
           'best_epoch': int(torch.load(best_path, map_location='cpu', weights_only=True)['epoch']),
           'epochs': epoch, 'stop_mse': best_score, 'history': history, 'fit_seconds_this_attempt': time.monotonic()-started}
