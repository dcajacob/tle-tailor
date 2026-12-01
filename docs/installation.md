# Installation & Platform Support

TLE Tailor requires **CPython 3.12–3.14** and installs **`gmatpy==0.2.1`** as a regular dependency, so you get headless numerical GMAT propagation right out of the box — no manual GMAT build, plugin editing, or runtime path setup required.

## Installing with `uv` or `pip`

=== "uv (recommended)"

    From an unpacked checkout or cloned repo:

    ```bash
    # Core install (bundled gmatpy + finite-difference solver + CLI)
    uv sync

    # With optional extras (jax autodiff, spacetrack lookups, plots, or all)
    uv sync --extra jax
    uv sync --extra all

    # Run commands directly without activating a virtualenv manually
    uv run tle-tailor example
    ```

=== "pip (existing virtualenv)"

    Create a virtual environment for TLE Tailor, then install from the source checkout (or a built wheel):

    ```bash
    # Core install
    python -m pip install --only-binary=gmatpy .

    # Include JAX autodiff, Space-Track lookup, and Matplotlib plotting
    python -m pip install --only-binary=gmatpy '.[all]'

    tle-tailor example
    ```

!!! note
    `--only-binary=gmatpy` (already enforced in `pyproject.toml` for `uv`) prevents pip from attempting an accidental C++ build from source if used on an unsupported interpreter or OS.

## Optional extras

The core package keeps heavyweight optional dependencies out of the base install:

| Extra | Packages installed | What it unlocks |
| --- | --- | --- |
| *(default)* | `gmatpy`, `numpy`, `scipy`, `sgp4`, `skyfield`, `pandas`, `pyarrow`, `astropy` | CLI, Python `fit_tle(..., method="fd")`, bundled `gmatpy`, Feather ephemeris fitting |
| `jax` | `jax`, `jaxlib` | Analytical `method="jax"` autodiff Jacobians & persistent compilation cache |
| `spacetrack` | `spacetrack`, `python-dotenv` | `tle-tailor spacetrack` catalog lookups and `tle-tailor-login` |
| `plots` | `matplotlib` | Convergence and residual plotting in example scripts/notebooks |
| `all` | All of the above | Complete toolkit |

*(The legacy `[gmat]` extra remains as a no-op compatibility alias since `gmatpy` is now installed by default.)*

## Platform & Python compatibility

- **Tested target:** Linux x86_64 on standard CPython **3.12–3.14** (primary CI runs on CPython 3.14).
- **Published `gmatpy 0.2.1` wheels:** Available on [PyPI](https://pypi.org/project/gmatpy/0.2.1/#files) for Linux x86_64/ARM64 and macOS 11+ (Intel/ARM64).
- **Outside the supported matrix:** Windows, PyPy, free-threaded CPython builds, and Python versions outside 3.12–3.14.

!!! warning "Avoid mixing GMAT installations in one process"
    `gmatpy` bundles its own headless GMAT runtime. Do not load a separate local GMAT C++ Python API in the same Python process; use the subprocess-isolated [`gmat` backend](local_gmat.md) when you need an external GMAT installation.

## Jupyter notebooks

To run the maintained workflow notebooks locally:

```bash
uv run --extra all --group notebooks jupyter lab tle_tailor/examples/notebooks/maintained
```

Select the project Python kernel when opening a notebook. For more details on script-backed vs. historical research notebooks, see [Scripts & notebooks](workflows.md).
