# Interpreting Accuracy & Limits

After every fit, TLE Tailor prints the fit window along with the **position and velocity RMS of the exported, reparsed TLE**. Here is how to read those numbers cleanly and avoid the common traps when handing off a TLE.

## Physical RMS vs. solver sigma

- **Position & velocity RMS (m / km, m/s / km/s):** The true 3D vector distance between your input trajectory and SGP4 re-propagated from the **actual 69-character TLE text** (so TLE field rounding is already baked in). This is the number to report and inspect.
- **Weighted solver `sigma`:** A dimensionless internal least-squares cost weighted by the solver variances. Useful for watching optimization progress, **not** a physical distance error in meters or kilometers.
- **Convergence flags:** A small `sigma` or `converged=True` simply means the optimizer satisfied its relative stopping tolerance — always sanity-check the physical RMS and max error, plus `B*`, before sending a TLE to operations.

## In-sample fit vs. future hold-out

A TLE can fit a short 2–4 hour arc to ~100 meters and still diverge by kilometers a day later if the fit arc was too short to observe drag (`B*`), if your orbit is near-singular or high-altitude (GEO/HEO), or if the real spacecraft experiences perturbations outside SGP4's force model.

Whenever forecasting matters, hold back the end of your trajectory (or propagate an extra 24 hours ahead) and check residuals on **withheld samples** that the fitter never saw:

!!! example "Real-world example from the retained GPS study"
    In the project's retained long-arc GPS fixed-`B*` example (`tlefit_eqn_gps_no_bstar`), the fitted TLE achieved **~130 m position RMS** over its initial fit window, while extrapolating **~53 days** forward produced **~18.8 km RMS**. A short-interval fit error is never a guarantee of multi-week forecast accuracy.

!!! tip "Pre-launch deployment arcs"
    On 3-hour pre-launch OPMs, holding `B*` fixed at a realistic ballistic estimate (`--fixed-bstar 1e-4`) routinely cuts 24-hour hold-out drift from **~15 km down to ~1 km** by preventing short-arc gravity residuals from leaking into `B*`.

## How regression validation works

Every change to the solver is checked against public commit `b9c5de8` using identical inputs, frames, timestamps, initial conditions, and independent post-export SGP4 evaluation across a 20-case matrix (5 orbit regimes × SGP4/GMAT references × FD/JAX) plus 8 classical-element cases. Full details live in [Theory & validation method](theory.md) and [Validation results](validation-results.md).

!!! note "Bundled GMAT versions and scientific snapshots"
    Cross-version comparisons between GMAT R2020a and `gmatpy` (GMAT R2026a) showed 1.073 mm RMS (5.034 mm max) trajectory differences over four days, with at most 0.1381 mm metric shift and identical exported TLEs. Keep in mind as well that `gmatpy` ships static Earth-orientation and SPICE snapshots (see [Bundled GMAT (`gmatpy`)](gmatpy.md)), so far-future dates use extrapolated EOP data.
