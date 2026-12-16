"""Validation-only comparison keys; no test input."""
import numpy as np

def _score_key(scores):
    return (scores["r2"] if scores["r2"] is not None else -np.inf,
            scores["spearman"] if scores["spearman"] is not None else -np.inf)


def mlp_selection(trained, identity, identity_sha, manifest_sha):
    """Shared layer/config chosen by mean validation, never the best seed."""
    from .records import manifest_fingerprint
    chosen = max(trained, key=lambda r: (*_score_key(r['validation']), -r['layer_index']))
    seeds = [r for r in chosen['seed_records'] if r['candidate_id'] == chosen['selected_candidate_id']]
    settings = identity['mlp']
    if [r['seed'] for r in seeds] != settings['seeds']:
        raise ValueError('Incomplete MLP seed selection')
    selection = {'estimator': 'mlp', 'protocol': 'mlp_fixed_holdout_v1', 'selected_layer': chosen['layer_index'],
       'selected_candidate_id': chosen['selected_candidate_id'], 'seeds': settings['seeds'],
       'selected_parameters': [{'seed': r['seed'], 'binding': r['binding'],
                                'best_file': r['best_file'], 'best_sha256': r['best_sha256']} for r in seeds],
       'selection_metric': 'mean validation R2 across all seeds, mean rho, lower layer, lower config ID',
       'fit_split': 'inner_fit_only', 'selection_split': 'validation', 'test_used_for_selection': False,
       'identity_sha256': identity_sha, 'artifact_manifest_sha256': manifest_sha,
       'inner_split_sha256': chosen['inner_split_sha256'],
       'candidate_table_sha256': manifest_fingerprint([{'layer': r['layer_index'], 'candidates': r['candidates']} for r in trained]),
       'aggregation': 'mean and sample SD of metrics, not ensemble predictions', 'refit': False,
       'prior_test_results_observed': True}
    return chosen, selection
