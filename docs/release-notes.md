# Release Notes

## 0.2.0

- **New v2 equinoctial solver (`tle_tailor.fit_tle` / `tle_tailor.fitting.solver`):**
  - Clean public Python API (`fit_tle`, `TleFitResult`, `warmup_jax`, `FitError`) with column-equilibrated SVD Levenberg-Marquardt solving (`regularization="marquardt"` default, `"identity"` optional), Jacobian reuse across trust-region damping retries, and independent post-export SGP4 metrics.
  - Lazy-loaded JAX autodiff (`tle-tailor[jax]`) with hoisted `sgp4init`, static **64-sample chunked `jax.vmap`** (eliminating shape recompilations and enabling dynamic `epoch_obs`), persistent on-disk XLA cache (`TLE_TAILOR_JAX_CACHE_DIR` / `TLE_TAILOR_JAX_CACHE=0`), and `warmup_jax()` — cutting LEO warm fits to ~15–18 ms and cached cold startup by ~3×.
  - Automatic regime guard and warning fallback to central finite differences on deep-space (`period >= 225 min`), low-perigee (`< 220 km`), near-circular (`e <= 1e-4`), equatorial, or AFSPC-mode orbits where `sgp4_jax` is not applicable.
- **CLI & deployment workflow upgrades:**
  - Added `--fixed-bstar`, `--epoch-obs`, `--satnum`, and `--intldesg` to `tle-tailor example`, `tle-tailor fit-ephemeris`, `deployment.py`, `ephemeris_to_tle.py`, and `_fitting.fit_samples`.
  - Holding `B*` fixed (`--fixed-bstar`) on short 2–4 hour pre-launch OPM arcs keeps next-day holdout drift ~12–16× smaller than free-`B*` fits.
- **Slimmer base install & lazy imports:**
  - Broadened Python support to `>=3.12,<3.15` and removed unused `pytz`.
  - Moved `jax`/`jaxlib`, `spacetrack`/`python-dotenv`, and `matplotlib` into optional extras (`jax`, `spacetrack`, `plots`, `all`) while keeping `gmatpy` included by default.
  - Made top-level and fitting imports lazy so CLI `--help` and FD workflows start in ~14 ms without loading JAX.
- **Correctness, thread-safety & security fixes:**
  - Fixed UTC midnight `jdsatepoch` integer-day rollover (`23:59:59.999999`) across `solver.py`, `fixed_bstar.py`, equinoctial fitters, and `tle_from_gmat.py`.
  - Added thread-safe offline Astropy IERS guards (`auto_download=False`), symlink/permission hardening (`O_NOFOLLOW`) in `spacetrack_auth.py`, exact Decimal MJD conversions in the local GMAT worker, and true physical km residual plots in GPS/ICESat example scripts.
- **Documentation & CI:**
  - Added measured v2 benchmarks ([Performance benchmarks](performance.md)) and v2 verification matrices ([Validation results](validation-results.md)), Material for MkDocs documentation with Python API & CLI reference pages, and CI coverage for minimal-extra installs and strict docs builds.

## 0.1.0rc1

- Bundled `gmatpy` as the default numerical propagator (eliminating manual local GMAT builds for standard workflows).
- Introduced first-use CLI commands (`tle-tailor example`, `fit-ephemeris`, `spacetrack`, `validate-roundtrip`) and interactive hidden credential prompts.
- Separated maintained workflow scripts (`tle_tailor/examples/scripts`) from lightweight notebook companions (`tle_tailor/examples/notebooks/maintained`).
- Established frozen `b9c5de8` accuracy/COE regression gates, clean external wheel verification, and explicit distribution payload auditing.
