"""Approved MLP protocol and policy, routed through the shared probe engine."""
from copy import deepcopy

PROTOCOL = 'mlp_fixed_holdout_v1'
NUMERICAL_POLICY = {'dtype': 'float32', 'activation': 'ReLU', 'loss': 'MSE(mean)',
    'optimizer': 'AdamW', 'betas': [.9, .999], 'eps': 1e-8, 'foreach': False, 'fused': False,
    'bias_weight_decay': 0., 'dropout': 0., 'tf32': False, 'amp': False,
    'initializer': 'Linear.reset_parameters uniform +/-1/sqrt(fan_in)',
    'deterministic_algorithms': True, 'cublas_workspace': ':4096:8',
    'scaler_fit': 'inner_fit_only', 'target': 'unchanged log1p(citations)'}
DEFAULTS = {'device': 'cpu', 'width': 64, 'batch_size': 128, 'max_epochs': 200,
            'patience': 15, 'min_delta': 1e-4, 'weight_decay': 1e-3,
            'seeds': [17, 42, 2026], 'configs': [{'id': 'c00', 'learning_rate': .001},
                                                {'id': 'c01', 'learning_rate': .0003}],
            'pilot': False, 'development': False}


def normalize(value, manifest):
    value = value or {}
    if not isinstance(value, dict) or set(value)-set(DEFAULTS):
        raise ValueError('Unknown MLP setting')
    settings = {**deepcopy(DEFAULTS), **deepcopy(value)}
    if settings['device'] not in ('cpu', 'cuda') or type(settings['pilot']) is not bool or type(settings['development']) is not bool:
        raise ValueError('Invalid MLP device/scope')
    if settings['seeds'] != DEFAULTS['seeds']:
        raise ValueError('The approved three model seeds cannot be changed')
    expected = DEFAULTS['configs'][:1] if settings['pilot'] else DEFAULTS['configs']
    if 'configs' not in value:
        settings['configs'] = deepcopy(expected)
    if settings['configs'] != expected:
        raise ValueError('MLP candidate grid differs from the approved scope')
    if settings['development']:
        if len(manifest['sample_ids']) > 256 or 'synthetic' not in str(manifest.get('model', {})).lower():
            raise ValueError('Development MLP settings require small synthetic input')
    else:
        if manifest['hidden_dim'] != 5120 or len(manifest['splits']['train']) != 6375:
            raise ValueError('Formal MLP requires the approved dimensions/train split')
        for key in ('width', 'batch_size', 'max_epochs', 'patience', 'min_delta', 'weight_decay'):
            if settings[key] != DEFAULTS[key]:
                raise ValueError('MLP training settings differ from the approved protocol')
    for key in ('width', 'batch_size', 'max_epochs', 'patience'):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError('MLP counts must be positive integers')
    if settings['min_delta'] < 0 or settings['weight_decay'] < 0:
        raise ValueError('MLP stopping/regularization values must be nonnegative')
    return settings


def run(artifact, output, settings, **options):
    from .probing.engine import train_layerwise
    return train_layerwise(artifact, output, [], estimator='mlp', mlp=settings, **options)
