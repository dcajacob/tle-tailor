# Changes in 0.2.0

- Added `tle_tailor.fitting.solver` (`fit_tle`, `TleFitResult`, `create_sgp4_sat`, `FitError`, `warmup_jax`) using a column-equilibrated SVD Levenberg-Marquardt solver (`regularization="marquardt"` default with trust-region updates and `"identity"` option), lazy-loaded JAX autodiff support (`tle-tailor[jax]`) with hoisted `sgp4init`, fixed 64-sample chunk batching, persistent JAX disk compilation caching, and `warmup_jax()`, automatic finite-difference fallback on low-eccentricity, near-equatorial, deep-space (`period >= 225 min`), or low-perigee orbits (`hp < 220 km`), Jacobian reuse across damping retries, and sign-preserving step limiting.
- Fixed midnight `jdsatepoch` rollover (`23:59:59.999999 UTC`) across `solver.py`, `fixed_bstar.py`, equinoctial modules, and `tle_from_gmat.py` (the frozen legacy `common_coe_*` / `tlefit_coe_*` modules retain exact `b9c5de8` AST parity), TOML validation in `default_config.toml`, thread-safe offline frame conversion in `coord_astropy`, and `solution_residuals` plotting units in GPS/ICESat example scripts.
- Added `--fixed-bstar`, `--epoch-obs`, `--satnum`, and `--intldesg` options to `tle-tailor example` and `tle-tailor fit-ephemeris` (plus corresponding `deployment.py` / `ephemeris_to_tle.py` flags and `fit_samples` parameters).
- Widened Python support to `>=3.12,<3.15`, removed unused `pytz`, moved `jax`/`jaxlib`, `spacetrack`/`python-dotenv`, and `matplotlib` into optional extras (`jax`, `spacetrack`, `plots`, and `all`), and made top-level imports lazy so `tle-tailor` starts without heavyweight optional dependencies.
- Documented existing upstream `b9c5de8` `sgp4_jax` domain behavior (`epoch_obs`, near-Earth propagation, and SDP4 exclusion) in [validation results](validation-results.md) and [orbit fitting theory](theory.md).

# Changes in 0.1.0rc1

- Bundled gmatpy is now the installed numerical propagation backend; a manual GMAT build is unnecessary for normal use.
- `tle-tailor example` fits a deployment prediction, `fit-ephemeris` uses supplied samples directly, and `spacetrack` offers an optional in-memory sign-in and latest-TLE lookup.
- Examples are separated into `tle_tailor/examples/scripts` and `tle_tailor/examples/notebooks`. Notebook companions invoke their scripts; the old `tle_tailor.notebooks` module paths move to `tle_tailor.examples.scripts`.
- Shared scientific assets are resolved from the existing data directory instead of being copied into each example folder.
- Finite-difference and JAX fitting paths remain available. The corrected fixed-BSTAR path avoids the previous invalid-state/SVD failure; [physical errors and forecasting limits](accuracy.md) still apply.
- Space-Track credentials are not saved automatically by the new command. Existing explicitly configured noninteractive use and `tle-tailor-login` remain available.

- Release validation follows the declared notebook inventory, including the deployment companion. Public-source tests exercise caller-supplied inputs without bundling historical mission data.
- [Fitting performance](performance.md) reports JAX cold startup separately from repeated fits in one process; warmed JAX is not universally faster than finite differences.

This is a local candidate, not a newly published release. Standard CPython 3.14/Linux x86_64 is the tested target. External GMAT remains an advanced integration; historical research notebooks require their stated prerequisites.
