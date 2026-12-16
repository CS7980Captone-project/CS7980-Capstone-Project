"""OLS method stage, retaining the approved float64 numerical protocol."""
def run(artifact, output, alphas=None, **options):
    from .probing.engine import train_layerwise
    return train_layerwise(artifact, output, alphas, estimator='ols', **options)
