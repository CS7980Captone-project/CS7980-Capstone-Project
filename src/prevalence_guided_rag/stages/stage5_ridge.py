"""Ridge method stage, retaining the original shared engine and alpha protocol."""
def run(artifact, output, alphas, **options):
    from .probing.engine import train_layerwise
    return train_layerwise(artifact, output, alphas, estimator='ridge', **options)
