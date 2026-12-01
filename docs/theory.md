# Theory & Solver Internals

Why can't you just plug a position and velocity vector — or classical Keplerian elements — into lines 1 and 2 of a TLE?

Because a TLE encodes **SGP4 mean elements**, which strip out short-period and long-period oscillations in a way tied specifically to SGP4's analytical Brouwer/Kozai perturbation model. Handing osculating Keplerian elements directly to SGP4 shifts phasing and energy by kilometers immediately. Instead, you sample a reference trajectory over time and solve for the SGP4 elements (including the drag term `B*`) via **nonlinear least-squares differential correction**, following David Vallado and Paul Crawford's [*SGP4 Orbit Determination* (AIAA 2008-6770)](https://celestrak.org/publications/AIAA/2008-6770/AIAA-2008-6770.pdf).

```
  Initial orbit / GPS data ──► Reference TEME samples (GMAT or receiver)
                                        │
                                        ▼
                        Iterative SGP4 Equinoctial Fit (LM + SVD)
                                        │
            ┌───────────────────────────┴───────────────────────────┐
            ▼                                                       ▼
  Finite Differences (`fd`)                             JAX Autodiff (`jax`)
  • Central/forward differences                       • Forward-mode AD on sgp4_jax
  • Zero extra dependencies                           • Hoisted sgp4init + 64-obs chunks
  • Works on every orbit regime                       • Disk cache + auto-FD fallback
```

---

## Why equinoctial elements?

Fitting in Classical Orbital Elements (`a, e, i, Ω, ω, M, B*`) runs into nasty coordinate singularities whenever eccentricity approaches zero (`ω` undefined) or inclination approaches zero (`Ω` undefined). Standard operational orbits — especially Sun-synchronous and near-circular LEO constellations — sit right next to `e ≈ 0`.

Solving in **equinoctial elements** `[a, ke, he, le, pe, qe, B*]` eliminates those singularities cleanly across circular and equatorial regimes while preserving 1-to-1 mapping back to Keplerian elements for SGP4 initialization and TLE export. (The legacy COE modules are retained strictly for proof-of-concept and regression reference.)

---

## Inside the v2 solver (`tle_tailor.fit_tle`)

1. **Initialization & midnight safety:** Evaluates an osculating equinoctial seed at the target `epoch_obs` (handling `rv2coe` circular/equatorial sentinels cleanly), splits Julian day / fraction at exact UTC midnight without 1-day rollover bugs, and optionally locks `B*` (`fixed_bstar=...`) when solving 6 elements on short arcs.
2. **Jacobian computation — FD or JAX:**
   - **`fd`:** Central (or forward) finite differences across `[a, ke, he, le, pe, qe(, bstar)]` with non-zero floor perturbations (`1e-4 km` on SMA, `1e-7` on remaining terms) so exact circular or zero-drag seeds still get clean derivatives.
   - **`jax`:** Hoists `sgp4init` outside `jax.vmap` and evaluates forward-mode `jax.jacfwd` in fixed **64-sample chunks**. That keeps XLA shapes static across arbitrary observation counts, supports arbitrary `epoch_obs`, and persists compiled kernels in `$XDG_CACHE_HOME/tle-tailor/jax` (controllable via `TLE_TAILOR_JAX_CACHE_DIR`, `TLE_TAILOR_JAX_CACHE=0`, and `tle_tailor.warmup_jax()`).
3. **Domain guard & automatic fallback:** `sgp4_jax` covers improved-mode (`"i"`) near-Earth SGP4 only (not SDP4 deep space or low-perigee air-drag branches). Before touching JAX, `fit_tle` checks `period >= 225 min`, perigee altitude `< 220 km`, `e <= 1e-4`, equatorial inclination, or `ops_mode == "a"` and warns + falls back cleanly to central FD (unless `allow_fd_fallback=False`).
4. **Column-equilibrated SVD Levenberg-Marquardt:** Weighted normal equations solve `(J^T J + λ D) Δx = J^T r` (`regularization="marquardt"` column scaling by default, `"identity"` optional) with trust-region `λ` updates that **reuse the already-computed Jacobian** across damping retries, sign-safe step limiting (`limit_dx`), and early stopping on weighted `sigma` (`rms_epsilon`), relative cost change (`percent_chg`), or numerical floor.
5. **Post-export verification:** Every fit exports 69-character TLE lines with `sgp4.exporter.export_tle`, re-parses them cleanly, and computes independent full-precision **and** post-rounding position/velocity RMS.

---

## How regression validation works

To make sure new optimizations never silently trade away accuracy, the validation suite compares every candidate solver against frozen public revision **`b9c5de8`** (verified via SHA-256 manifest in `public_baseline_sha256.json`) inside isolated subprocesses:

- **20-case authored matrix:** 5 orbit regimes (LEO, SSO, GPS/MEO, GEO, Molniya/HEO) × 2 reference generators (SGP4 round-trip and GMAT `EGM96 8×8 + Sun/Moon`) × 2 methods (FD and JAX).
- **Zero-slack acceptance:** Across **28 scalar error metrics per comparison** (560 checks total — fit and disjoint future hold-out, pre- and post-TLE export, position/velocity RMS/max plus RTN components), every candidate error must be `<=` the `b9c5de8` baseline.
- **Quick local consistency check:** Run `uv run tle-tailor validate-roundtrip` anytime to confirm end-to-end SGP4 round-trip fitting on your machine.

Full measured tables live in [Validation results](validation-results.md) and [Performance benchmarks](performance.md); exact coordinate transforms, equinoctial mappings, scaling, and Levenberg-Marquardt equations are specified in the [Mathematical specification](math-spec.md).
