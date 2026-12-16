"""Compatibility import; maintained implementation is under stages/probing."""
import sys
from .stages.probing.estimators import ols as _implementation
sys.modules[__name__] = _implementation
