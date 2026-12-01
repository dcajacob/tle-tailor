"""
TLE Tailor - Two-Line Element Set Generation Tools

A set of pure-python tools to generate Two Line Element Sets (TLEs) for Earth-orbiting satellites.
Supports TLE generation from ephemeris data, state vectors, and integration with GMAT.

For more information, see the project README.
"""

__version__ = "0.2.0"
__author__ = "Dan CaJacob"
__all__ = ["__version__", "__author__", "FitError", "TleFitResult", "fit_tle", "warmup_jax"]


def __getattr__(name):
    if name in ("FitError", "TleFitResult", "fit_tle", "warmup_jax"):
        from .fitting import solver
        return getattr(solver, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

