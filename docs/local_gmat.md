# Using an External Local GMAT Installation

Most users only ever need the bundled [`gmatpy`](gmatpy.md) backend. However, if you already maintain a local GMAT distribution — for example, to enable **Jupiter gravity**, choose **JGM3**, switch integrators (`PrinceDormand78`), or stay ABI-isolated on a different Python interpreter — select `--propagator gmat` (or `get_propagator("gmat", ...)`).

TLE Tailor spawns your configured GMAT Python API in a clean subprocess worker, collects UTC/EarthICRF states, converts them to TEME in the parent via Astropy, and fits the SGP4 TLE in your main Python 3.14 environment.

## Configure your local GMAT API

```bash
export GMAT_API_PATH=/path/to/GMAT/api      # directory containing load_gmat.py (or the file itself)
export GMAT_PYTHON=/path/to/gmat-python     # compatible Python binary (omit if same interpreter)
```

Or pass `api_path` / `python_executable` explicitly in Python or on the CLI (`--gmat-api-path` / `--gmat-python`). Missing or broken GMAT installations raise an explicit error rather than silently falling back to `gmatpy`.

## Usage examples

=== "Python"

    ```python
    from tle_tailor.propagation import CartesianState, get_propagator

    initial = CartesianState(
        [7000.0, 0.0, 0.0, 0.0, 5.3, 5.3],
        "2020-01-01T00:00:00Z",
        frame="EarthMJ2000Eq",
    )
    backend = get_propagator(
        "gmat",
        api_path="/path/to/GMAT/api",
        python_executable="/path/to/gmat-python",
        forces={"gravity_model": "EGM96", "degree": 70, "sun": True, "moon": True, "jupiter": True, "drag": True},
        integrator="RungeKutta89",
    )
    samples = backend.propagate(initial, [0, 120, 240])
    ```

=== "CLI / Example scripts"

    ```bash
    # Synthetic deployment example backed by local GMAT
    uv run python -m tle_tailor.examples.scripts.gmat_integration.gmatpy_state_to_tle \
      --propagator gmat --method fd

    # Maintained OPM workflows (70x70 EGM96, Sun/Moon/Jupiter, Jacchia-Roberts drag)
    uv run python -m tle_tailor.examples.scripts.gmat_integration.gmat_opm_prop_fd_example_script \
      --propagator gmat --no-plots
    ```

`LocalGmatPropagator` supports `gravity_model` (`"EGM96"` up to 360×360 or `"JGM3"` up to 70×70), `sun`, `moon`, `jupiter`, `srp`, `drag` (`f107`, `f107a`, `kp`), `integrator` (`"RungeKutta89"` or `"PrinceDormand78"`), `accuracy` (`1e-12`), `max_step_s` (`60.0`), and worker `timeout_s` (`300.0`).

!!! note "Legacy in-process GMAT scripts"
    Historical GMAT scripts (such as `tle_from_gmat_script`) import the external GMAT API directly inside the calling process; for those scripts, your active Python interpreter must match your GMAT binding ABI and must not already have `gmatpy` loaded. Output files go to `TLE_TAILOR_OUTPUT_DIR` (or `./output`).
