# Scripts & Notebooks

Every maintained notebook in TLE Tailor is a lightweight wrapper around its Python module under `tle_tailor/examples/scripts/`. That keeps solver changes, CLI tools, and Jupyter notebooks cleanly synchronized in one place.

```text
tle_tailor/examples/
├── scripts/                 Maintained Python modules and CLI drivers
├── notebooks/
│   ├── deployment.ipynb     Starter deployment notebook
│   └── maintained/          14 script-backed workflow companions
└── workflows.json           Shared public workflow manifest
```

## Running notebooks locally

```bash
uv run --extra all --group notebooks jupyter lab tle_tailor/examples/notebooks
```

Pick the project Python kernel when Jupyter opens. Each companion calls its underlying script module with an editable `arguments` list (`--no-plots` is enabled by default so notebooks run cleanly headless; drop `--no-plots` if you want interactive Matplotlib windows). Generated plots and metrics default to `./output` (or `$TLE_TAILOR_OUTPUT_DIR`).

## Running scripts directly from Python

Use `-m` module syntax from the project environment (which also works cleanly when installed from a wheel outside a checkout):

```bash
uv run python -m tle_tailor.examples.scripts.gmat_integration.gmatpy_state_to_tle
```

For quick CLI entrypoints without browsing module paths, start with `tle-tailor example` ([Deployment predictions](deployment.md)) or `tle-tailor fit-ephemeris` ([GPS & supplied ephemerides](ephemerides.md)).

## Maintained workflow catalog

The starter deployment notebook ([`deployment.ipynb`](../tle_tailor/examples/notebooks/deployment.ipynb)) wraps `tle_tailor.examples.scripts.deployment`. The 14 maintained companions map 1-to-1 as follows:

| Notebook companion | Python module (`python -m ...`) | Input / notes |
| --- | --- | --- |
| [TLEFit - COE - FD](../tle_tailor/examples/notebooks/maintained/basic_examples/tlefit_coe_fd.ipynb) | `tle_tailor.examples.scripts.basic_examples.tlefit_coe_fd_script` | Inline TLE (COE + FD proof-of-concept) |
| [TLEFit - COE - JAX](../tle_tailor/examples/notebooks/maintained/basic_examples/tlefit_coe_jax.ipynb) | `tle_tailor.examples.scripts.basic_examples.tlefit_coe_jax_script` | Inline TLE (COE + JAX proof-of-concept) |
| [TLEFit - EQN - FD](../tle_tailor/examples/notebooks/maintained/basic_examples/tlefit_eqn_fd.ipynb) | `tle_tailor.examples.scripts.basic_examples.tlefit_eqn_fd_script` | Inline TLE (GMAT/SGP4 default + FD) |
| [TLEFit - EQN - JAX](../tle_tailor/examples/notebooks/maintained/basic_examples/tlefit_eqn_jax.ipynb) | `tle_tailor.examples.scripts.basic_examples.tlefit_eqn_jax_script` | Inline TLE (GMAT/SGP4 default + JAX) |
| [TLEFit - EQN - No BStar](../tle_tailor/examples/notebooks/maintained/basic_examples/tlefit_eqn_no_bstar.ipynb) | `tle_tailor.examples.scripts.basic_examples.tlefit_eqn_no_bstar_script` | Inline TLE (fixed-B* validation case) |
| [GMAT OPM Prop FD Example](../tle_tailor/examples/notebooks/maintained/gmat_integration/gmat_opm_prop_fd_example.ipynb) | `tle_tailor.examples.scripts.gmat_integration.gmat_opm_prop_fd_example_script` | Inline ITRS OPM state + `gmatpy` (FD) |
| [GMAT OPM Prop JAX Example](../tle_tailor/examples/notebooks/maintained/gmat_integration/gmat_opm_prop_jax_example.ipynb) | `tle_tailor.examples.scripts.gmat_integration.gmat_opm_prop_jax_example_script` | Inline ITRS OPM state + `gmatpy` (JAX) |
| [TLE from GMAT](../tle_tailor/examples/notebooks/maintained/gmat_integration/tle_from_gmat.ipynb) | `tle_tailor.examples.scripts.gmat_integration.tle_from_gmat_script` | Legacy external GMAT API (`GMAT_API_PATH`) |
| [TLEFit - EQN - GPS FD - GPS Sat](../tle_tailor/examples/notebooks/maintained/gps_examples/tlefit_eqn_gps_fd.ipynb) | `tle_tailor.examples.scripts.gps_examples.tlefit_eqn_gps_fd_script` | Caller/checkout ephemeris (`gpsd6n22short.fth`) |
| [TLEFit - EQN - GPS JAX - GPS Sat match - import](../tle_tailor/examples/notebooks/maintained/gps_examples/tlefit_eqn_gps_jax_match.ipynb) | `tle_tailor.examples.scripts.gps_examples.tlefit_eqn_gps_jax_match_script` | Caller/checkout ephemeris |
| [TLEFit - EQN - GPS JAX - GPS Sat](../tle_tailor/examples/notebooks/maintained/gps_examples/tlefit_eqn_gps_jax.ipynb) | `tle_tailor.examples.scripts.gps_examples.tlefit_eqn_gps_jax_script` | Caller/checkout ephemeris |
| [TLEFit - EQN - GPS - GPS Sat - No BSTAR](../tle_tailor/examples/notebooks/maintained/gps_examples/tlefit_eqn_gps_no_bstar.ipynb) | `tle_tailor.examples.scripts.gps_examples.tlefit_eqn_gps_no_bstar_script` | Caller/checkout ephemeris (~130 m fit / 53d holdout limits) |
| [TLEFit - EQN - GPS FD - Icesat](../tle_tailor/examples/notebooks/maintained/icesat_examples/tlefit_eqn_gps_fd_icesat.ipynb) | `tle_tailor.examples.scripts.icesat_examples.tlefit_eqn_gps_fd_icesat_script` | Caller/checkout ephemeris (`icesat.fth`) |
| [TLEFit - EQN - GPS JAX - Icesat](../tle_tailor/examples/notebooks/maintained/icesat_examples/tlefit_eqn_gps_jax_icesat.ipynb) | `tle_tailor.examples.scripts.icesat_examples.tlefit_eqn_gps_jax_icesat_script` | Caller/checkout ephemeris (`icesat.fth`) |

!!! note "Source-only ephemerides & historical research notebooks"
    Historical ephemeris tables, `de421.bsp`, and exploratory research notebooks live in the source checkout (via `TLE_TAILOR_DATA_DIR` / `tle_tailor/data/`) and are excluded from built wheels to keep distributions lean and cleanly licensed. For external ephemeris data without touching package folders, use `tle-tailor fit-ephemeris` or set `TLE_TAILOR_DATA_DIR`.
