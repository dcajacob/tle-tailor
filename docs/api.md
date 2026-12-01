# Python API Reference

TLE Tailor exposes its high-level fitting API directly at `tle_tailor` and keeps heavyweight optional dependencies (JAX, Space-Track, Matplotlib) lazy-loaded until requested.

## Quick example: deployment state to TLE with hold-out check

```python
import numpy as np
import tle_tailor
from tle_tailor.examples.scripts.gmat_integration.gmatpy_state_to_tle import state_rms
from tle_tailor.propagation import CartesianState, TLEOrbit, get_propagator, propagate

# 1. Start from an osculating ECI deployment state (EarthMJ2000Eq, km and km/s)
initial = CartesianState(
    [6878.137, 0.0, 0.0, 0.0, -0.99, 7.55],
    "2024-01-01T00:00:00Z",
    frame="EarthMJ2000Eq",
)

# 2. Propagate a 3-hour fit window + 24-hour hold-out reference with bundled gmatpy
propagator = get_propagator(
    "gmatpy",
    forces={"degree": 70, "order": 70, "sun": True, "moon": True, "drag": True, "srp": False},
    spacecraft={"mass_kg": 15.0, "drag_area_m2": 0.087},
)
fit_samples = propagate(initial, np.arange(0.0, 12001.0, 120.0), propagator=propagator)
holdout_samples = propagate(initial, np.arange(12120.0, 86401.0, 120.0), propagator=propagator)

# 3. Fit an SGP4 TLE (hold B* fixed on short launch arcs for better 24 h holdout)
result = tle_tailor.fit_tle(
    fit_samples,
    method="fd",
    fixed_bstar=1e-4,
    satnum=99999,
    intldesg="24001A",
)

# 4. Inspect both the solver result and held-out behavior of the reparsed TLE
exported = TLEOrbit.from_lines(*result.tle_lines)
ho_pos_km, ho_vel_km_s = state_rms(exported, holdout_samples.timestamps, holdout_samples.states)

print("\n".join(result.tle_lines))
print(f"Fit RMS (exported):     {result.exported_position_rms_km * 1000:.1f} m")
print(f"Holdout RMS (24 h):     {ho_pos_km * 1000:.1f} m")
```

---

## Fitting API (`tle_tailor` / `tle_tailor.fitting`)

Top-level exports from `tle_tailor` (and `tle_tailor.fitting`):

- [`fit_tle`](#tle_tailorfit_tle) — equinoctial Levenberg-Marquardt SGP4 solver
- [`TleFitResult`](#tle_tailortlefitresult) — structured result container
- [`warmup_jax`](#tle_tailorwarmup_jax) — pre-import and compile the JAX Jacobian kernel
- [`FitError`](#tle_tailorfiterror) — raised when the observations or trial orbit cannot be propagated
- `create_sgp4_sat` (under `tle_tailor.fitting`) — construct a Skyfield `EarthSatellite` from 7 classical WGS72 mean elements and split `(jd, jdf)`

### `tle_tailor.fit_tle`

```python
tle_tailor.fit_tle(
    observations,
    states=None,
    *,
    method="fd",
    model="sgp4",
    fixed_bstar=None,
    initial_bstar=1e-6,
    fixed_bterm=None,
    initial_bterm=None,
    fixed_agom=None,
    initial_agom=0.01,
    sgp4_xp_lib_path=None,
    epoch_obs=0,
    central_diff=True,
    max_iter=35,
    max_damping_retries=20,
    lamda=1e-3,
    regularization="marquardt",
    rms_epsilon=0.002,
    percent_chg=1e-5,
    dx_limit=False,
    coe_limit=True,
    variances=(0.01, 0.01, 0.01, 0.001, 0.001, 0.001),
    satnum=99999,
    classification="U",
    intldesg="1800100",
    elnum=999,
    revnum=1,
    ops_mode="i",
    allow_fd_fallback=True,
    last_obs=None,
    obs_stride=1,
) -> TleFitResult
```

Fits an SGP4 or SGP4-XP (`ephemeris_type=4`) TLE in equinoctial mean elements (`[a, ke, he, le, pe, qe]` plus `bstar` for `sgp4`, or `[bterm, agom]` for `sgp4-xp`) to TEME position/velocity observations in km and km/s.

#### Inputs & selection

| Parameter | Default | Description |
| --- | --- | --- |
| `observations` | required | A TEME [`Ephemeris`](propagators.md#frames-time-sampling-rules), or a sequence of timezone-aware UTC timestamps when passing `states`. |
| `states` | `None` | Sequence of `(r_km, v_km_s)` pairs or array of shape `(N, 2, 3)` in TEME. Omit when passing an `Ephemeris`. |
| `epoch_obs` | `0` | Observation index (negative indexing allowed, after applying `obs_stride` and `last_obs`) whose timestamp defines the fitted TLE epoch. |
| `last_obs` | `None` | Truncate the strided series to the first `last_obs` samples before fitting (leaving trailing samples for hold-out). |
| `obs_stride` | `1` | Subsample factor (`samples[::obs_stride]`) applied before `last_obs`. |

#### Solver & derivative options

| Parameter | Default | Description |
| --- | --- | --- |
| `method` | `"fd"` | `"fd"` for central/forward finite differences (always available), or `"jax"` for analytical JAX forward-mode autodiff (`tle-tailor[jax]`; falls back to FD when `model="sgp4-xp"`). |
| `model` | `"sgp4"` | `"sgp4"` (Type 0/2) or `"sgp4-xp"` (Type 4 via external USSF `Sgp4Prop` binaries). |
| `fixed_bstar` | `None` | When set to a float (`model="sgp4"` only), holds SGP4 `B*` constant and solves the 6 equinoctial elements only. Recommended (`~1e-4`) on short 2–4 h launch arcs. |
| `initial_bstar` | `1e-6` | Seed value for free-`B*` solves (`model="sgp4"`). |
| `fixed_bterm` | `None` | When set to a float in `[-100, 100]` (`model="sgp4-xp"` only), holds SGP4-XP ballistic coefficient `BTERM` ($\mathrm{m^2/kg}$) constant. |
| `initial_bterm` | `None` | Seed value for free-`BTERM` solves (`model="sgp4-xp"`). `None` auto-seeds `0.0` for perigee altitude $\ge 2000\ \mathrm{km}$ and `0.02` below. |
| `fixed_agom` | `None` | When set to a float in `[-100, 100]` (`model="sgp4-xp"` only), holds SGP4-XP SRP `AGOM` ($\mathrm{m^2/kg}$) constant. |
| `initial_agom` | `0.01` | Seed value for free-`AGOM` solves (`model="sgp4-xp"`). |
| `sgp4_xp_lib_path` | `None` | Path to external USSF `Sgp4Prop` binaries (or root archive directory); falls back to `SGP4_XP_LIB_PATH` / `ASTROSTDS_LIB_PATH`. |
| `central_diff` | `True` | Use central finite differences (`True`) or forward differences (`False`) when `method="fd"` or falling back. |
| `max_iter` | `35` | Maximum outer Gauss-Newton / Levenberg-Marquardt iterations. |
| `max_damping_retries` | `20` | Maximum damping backtracks per iteration (reuses the already-computed Jacobian). |
| `lamda` | `1e-3` | Initial trust-region / LM damping factor (`>= 0`). |
| `regularization` | `"marquardt"` | `"marquardt"` (column-scaled diagonal) or `"identity"`. |
| `rms_epsilon` | `0.002` | Early-stop threshold on the weighted dimensionless residual `sigma`. |
| `percent_chg` | `1e-5` | Relative cost change tolerance between consecutive accepted steps. |
| `dx_limit` / `coe_limit` | `False` / `True` | Step-size safeguards; `coe_limit=True` caps large relative updates without flipping negative signs. |
| `variances` | `(0.01, 0.01, 0.01, 0.001, 0.001, 0.001)` | Diagonal observation variances used for `(x, y, z, vx, vy, vz)` residual weights. |
| `allow_fd_fallback` | `True` | When `method="jax"` and the orbit lies outside `sgp4_jax`'s near-Earth domain (`period >= 225 min`, perigee `< 220 km`, `e <= 1e-4`, equatorial inclination, AFSPC mode, or nonfinite JAX derivatives), warn and fall back to central FD. Set `False` to raise `FitError` instead. |

#### Output TLE metadata

| Parameter | Default | Constraint |
| --- | --- | --- |
| `satnum` | `99999` | Integer catalog number `1..339999` (Alpha-5 encoding supported automatically above `99999`). |
| `classification` | `"U"` | Single uppercase ASCII letter. |
| `intldesg` | `"1800100"` | `0..8` printable non-whitespace ASCII characters. |
| `elnum` | `999` | Element set number `0..9999`. |
| `revnum` | `1` | Revolution number at epoch `0..99999`. |
| `ops_mode` | `"i"` | SGP4 operation mode: `"i"` (improved, WGS72 default) or `"a"` (AFSPC; JAX falls back to FD). |

---

### `tle_tailor.TleFitResult`

Every call to `fit_tle` returns an immutable-style `TleFitResult` dataclass:

| Field | Type | Meaning |
| --- | --- | --- |
| `satellite` | `EarthSatellite \| Sgp4XpSatellite` | Fitted Skyfield `EarthSatellite` (`model="sgp4"`) or `Sgp4XpSatellite` (`model="sgp4-xp"`). |
| `tle_lines` | `tuple[str, str]` | Checksummed 69-character TLE lines `(line1, line2)` produced by `sgp4.exporter.export_tle` (`sgp4`) or USSF `TleGPArrayToLines` (`sgp4-xp`). |
| `elements_coe` | `np.ndarray` | Solved `[a_km, e, i_rad, raan_rad, argp_rad, M_rad, bstar]` (`sgp4`) or `[..., bterm, agom]` (`sgp4-xp`). |
| `elements_eqn` | `np.ndarray` | Solved `[a_km, ke, he, le, pe, qe, bstar]` (`sgp4`) or `[..., bterm, agom]` (`sgp4-xp`). |
| `epoch` | `datetime` | Timezone-aware UTC epoch of the fitted TLE. |
| `iterations` | `int` | Accepted outer iterations performed. |
| `converged` | `bool` | Whether a stopping criterion was met cleanly before hitting `max_iter`. |
| `termination` | `str` | Human-readable reason the loop stopped (e.g. `"relative cost change criterion met"`, `"weighted sigma below threshold"`, `"numerical floor reached"`). |
| `method` / `effective_method` | `str` | Requested method vs. actual Jacobian backend used (`"fd"` or `"jax"`). |
| `fallback_reason` | `str | None` | Populated if `method="jax"` fell back to central FD. |
| `fixed_bstar` | `float | None` | Held `B*` value when fixed-`B*` mode was used, otherwise `None`. |
| `model` | `str` | Forward force model used: `"sgp4"` or `"sgp4-xp"`. |
| `fixed_bterm` / `fixed_agom` | `float \| None` | Held SGP4-XP `BTERM` or `AGOM` value when fixed, otherwise `None`. |
| `tle_csv` | `str \| None` | USSF Type 4 CSV elset record when `model="sgp4-xp"`, otherwise `None`. |
| `position_rms_km` / `velocity_rms_km_s` | `float` | Fit-interval RMS of the full-precision `satellite.model` (before TLE line rounding). |
| `exported_position_rms_km` / `exported_velocity_rms_km_s` | `float` | Fit-interval RMS after exporting and reparsing `tle_lines` — what your tracking partner actually gets. |
| `weighted_sigma` | `float` | Dimensionless weighted RMS diagnostic (`sqrt(sum(r^2 / var) / dof)`). |
| `sigmas`, `steps`, `dampings` | `list` | Per-iteration history of weighted sigma, accepted step vectors, and LM damping factors. |
| `covariance` / `jacobian` | `np.ndarray` | Final equinoctial parameter covariance matrix and weighted Jacobian. |
| `jacobian_evaluations` / `trial_evaluations` | `int` | Solver instrumentation counters. |

---

### `tle_tailor.warmup_jax`

```python
elapsed_s = tle_tailor.warmup_jax(cache_dir=None)
```

Imports `jax` in 64-bit mode, configures persistent disk compilation caching, and JIT-compiles the batched 64-sample Jacobian kernel against a representative dummy state. Useful at worker or notebook startup when running multiple near-Earth fits in `method="jax"` mode.

- **Persistent cache environment variables:**
  - `TLE_TAILOR_JAX_CACHE_DIR`: Override the compilation cache directory (defaults to `$XDG_CACHE_HOME/tle-tailor/jax` or `~/.cache/tle-tailor/jax`).
  - `TLE_TAILOR_JAX_CACHE=0`: Disable persistent on-disk JAX compilation caching (set to `0`, `false`, `off`, or `no`).

### `tle_tailor.FitError`

Raised (subclass of `RuntimeError`) when the initial state is degenerate/non-elliptic, `obs_stride`/`last_obs` leaves too few points, SGP4 propagation fails with a non-zero error code, or `allow_fd_fallback=False` rejects an out-of-domain orbit for JAX.

---

## Propagation API (`tle_tailor.propagation`)

All propagation primitives live under `tle_tailor.propagation` (see [Propagators & frames](propagators.md) for usage patterns and frame rules):

- `CartesianState(state, epoch, frame="TEME")` & `CartesianState.from_vectors(position, velocity, epoch, *, frame="TEME")` — validated 6-state in `km` / `km/s` at an aware UTC epoch (`"TEME"`, `"ITRS"`, `"EarthMJ2000Eq"`, or `"EarthICRF"`).
- `TLEOrbit.from_lines(line1, line2, *, epoch=None)` & `TLEOrbit(satellite, epoch=None)` — validated TLE wrapper with `.ephtype` property and `.to_cartesian()` helper (`ephtype == 0/2`).
- `Ephemeris(timestamps, states, backend, frame="TEME")` — immutable TEME sample container with `.as_fitter_inputs()` and `.to_dataframe()`.
- `get_propagator(name="gmatpy", **options)` — instantiate `"gmatpy"`, `"sgp4"`, `"sgp4-xp"`, `"gmat"` (external subprocess), or a custom backend without loading native GMAT eagerly.
- `propagate(initial, times, *, propagator="gmatpy")` — propagate `initial` at nonnegative, nondecreasing elapsed SI seconds `times` and return a validated `Ephemeris`.
- `register_propagator(name, factory, *, replace=False)` & `available_propagators()` — plug in a custom propagator implementing `.propagate(initial, times) -> Ephemeris`.
- `time_grid(epoch, times)` — validate elapsed SI seconds and compute UTC timestamps offline cleanly.
- `load_modified_itc(path, *, frame="MEME", stride=1, start=None, stop=None)` — load a Modified ITC (`MEME` / SpaceX Starlink) file directly as a TEME `Ephemeris`.
- `read_modified_itc(path, *, frame="MEME", stride=1, start=None, stop=None, include_covariance=False) -> ModifiedItcEphemeris` — load a Modified ITC file preserving immutable header `metadata`, `source_frame`, `covariance_frame`, and optional `(N, 6, 6)` symmetric `covariance`.
- `parse_modified_itc_timestamp(token)` *(under `tle_tailor.propagation.modified_itc`)* — parse `YYYYDDDHHMMSS[.fraction]` strings into aware UTC datetimes.

Backends constructed via `get_propagator(...)`:

- `GmatpyPropagator(forces=None, spacecraft=None, accuracy=1e-12, max_step_s=60.0)`
- `LocalGmatPropagator(api_path=None, python_executable=None, forces=None, spacecraft=None, accuracy=1e-12, max_step_s=60.0, integrator="RungeKutta89", timeout_s=300.0)`
- `Sgp4Propagator()`
- `Sgp4XpPropagator(lib_path=None, timeout_s=60.0)` & `Sgp4XpSatellite` *(requires external USSF `Sgp4Prop` binaries)*

---

## Space-Track helpers (`tle_tailor.spacetrack_auth`)

Requires the optional `[spacetrack]` extra:

- `prompt_spacetrack_client()` — prompts interactively for username/password in memory without touching `.env` or environment variables.
- `get_spacetrack_client(env_file=None, *, prompt=True)` — reads `SPACETRACK_USER` / `SPACETRACK_PWD` from the environment or `.env` file (`TLE_TAILOR_ENV_FILE` overrides path), prompting only if missing and `prompt=True`.
- `clear_spacetrack_session()` — clears the module's in-memory client cache.
- `SpaceTrackCredentialsError` — raised on missing, symlinked, world-readable, or empty credentials.

---

## Legacy interfaces (preserved for historical scripts)

The legacy tuple-returning modules under `tle_tailor.fitting` remain intact for existing scripts and notebooks:

- `tle_tailor.fitting.tlefit_equinoctial_eph_fd.test_tle_fit_normalized_equinoctial`
- `tle_tailor.fitting.tlefit_equinoctial_eph_jax.test_tle_fit_normalized_equinoctial`
- `tle_tailor.fitting.fixed_bstar.fit_fixed_bstar`
- `tle_tailor.fitting.tlefit_coe_fd` / `tle_tailor.fitting.tlefit_coe_jax`

For all new Python code, prefer `tle_tailor.fit_tle(...)`. For complete equation-level solver details, see the [Mathematical specification](math-spec.md).
