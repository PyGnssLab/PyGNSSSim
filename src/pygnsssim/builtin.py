"""Imports every module that registers effects."""

from .propagation import atmosphere, relativity  # noqa: F401
from .receiver import clock, noise, strength  # noqa: F401
from .space import delays  # noqa: F401
