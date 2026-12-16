"""Compatibility import; maintained implementation is under stages/probing."""
import sys
from .stages.probing import engine as _implementation
sys.modules[__name__] = _implementation
