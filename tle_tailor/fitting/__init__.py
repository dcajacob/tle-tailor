"""
TLE fitting algorithms and utilities.

This module contains the various TLE fitting implementations using different
coordinate systems (Classical Orbital Elements, Equinoctial Elements) and
optimization methods (Finite Difference, JAX automatic differentiation).
"""

__all__ = ["FitError", "TleFitResult", "create_sgp4_sat", "fit_tle", "warmup_jax"]


def __getattr__(name):
    if name in __all__:
        from . import solver
        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")