"""Original train-only sklearn Ridge protocol, unchanged."""
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

def build(alpha):
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="lsqr", tol=1e-8))
