# Walkthrough: Pre-Launch Deployment to TLE

Suppose your launch provider gives you a predicted separation epoch and osculating orbital elements, and you need a TLE so ground stations and tracking tools can find the satellite on its first passes. Because a TLE holds SGP4 mean elements rather than osculating elements, we propagate the initial estimate with GMAT, fit SGP4 to that trajectory, export the TLE, and verify how well it holds up on a withheld hour past the fit arc.

The [runnable driver](examples/deployment_to_tle.py) demonstrates the whole pipeline offline using an illustrative LEO orbit (for a shorter one-command run, see the [Quickstart](../QUICKSTART.md)).

## What your launch provider gave you

| Provider handoff | Where to start |
| --- | --- |
| An existing TLE | Propagate it with SGP4 as-is — don't reinterpret TLE mean elements as osculating elements. |
| Osculating Keplerian elements (or state vector) | Confirm epoch time scale, frame, units, and anomaly type, then run the workflow below. |
| A Cartesian trajectory / ephemeris | [Fit the ephemeris directly](walkthrough-gps.md) — no extra GMAT propagation needed. |

*(If you have an existing TLE and deliberately want a high-fidelity numerical comparison, `TLEOrbit.from_lines(...)` can seed `gmatpy` at an osculating SGP4 evaluation, though that is distinct from continuing SGP4.)*

---

## 1. Check the orbit & assumptions

By default, [`deployment_to_tle.py`](examples/deployment_to_tle.py) uses this LEO deployment orbit (`EarthMJ2000Eq`, UTC, **true anomaly**):

| Quantity | Default demonstration value |
| --- | --- |
| Epoch | `2024-01-01T00:00:00Z` (aware UTC) |
| Frame | `EarthMJ2000Eq` (mean equator/equinox J2000) |
| Semi-major axis | `6878.137 km` |
| Eccentricity | `0.001` |
| Inclination | `97.5°` |
| RAAN | `20.0°` |
| Argument of periapsis | `30.0°` |
| **True anomaly** | `40.0°` *(not mean anomaly)* |

```python
from tle_tailor.examples.scripts.deployment import initial_state

initial = initial_state(
    (6878.137, 0.001, 97.5, 20.0, 30.0, 40.0),
    "2024-01-01T00:00:00Z",
)
```

`initial_state` converts the Keplerian elements via `gmatpy.convert_state(..., anomaly="TA")` and validates elliptic bounds and perigee altitude. The demo driver configures GMAT with EGM96 8×8 plus Sun/Moon gravity (drag and SRP off; `accuracy=1e-12`, `max_step_s=60`) — swap in higher-degree gravity, drag, and your real spacecraft properties when preparing an operational pre-launch TLE. See [Deployment predictions](deployment.md).

---

## 2. Generate the reference & split off a hold-out

Run the walkthrough script from a checkout (after [installation](installation.md)):

```bash
uv run python docs/examples/deployment_to_tle.py --output-dir output/deployment-walkthrough
```

Choose a fresh `--output-dir` each run — the script refuses to overwrite existing files or folders. Under the hood, it propagates `0..15,600 s` in UTC/TEME using bundled `gmatpy`:

- **Fit arc (`0..12,000 s` at `120 s` spacing):** 101 samples passed to the solver.
- **Hold-out window (`12,120..15,600 s`):** Next 30 samples (~1 hour), kept completely out of the fit to measure short-term extrapolation.

You can adjust the split and solver method explicitly:

```bash
uv run python docs/examples/deployment_to_tle.py \
  --fit-seconds 12000 \
  --holdout-seconds 3600 \
  --cadence 120 \
  --method fd \
  --output-dir output/deployment-explicit
```

---

## 3. Fit, export, and evaluate after TLE rounding

Only the fit slice enters `fit_samples`:

```python
from tle_tailor.examples.scripts._fitting import fit_samples
from tle_tailor.examples.scripts.gmat_integration.gmatpy_state_to_tle import state_rms
from tle_tailor.propagation import TLEOrbit

lines = fit_samples(fit, method="fd", output=new_directory / "deployment.tle")
product = TLEOrbit.from_lines(*lines)

fit_pos_km, fit_vel_km_s = state_rms(product, fit.timestamps, fit.states)
hold_pos_km, hold_vel_km_s = state_rms(product, holdout.timestamps, holdout.states)
```

Evaluating `state_rms` on `TLEOrbit.from_lines(*lines)` ensures all **69-character TLE rounding** is included in the reported position/velocity RMS — rather than stopping at solver `sigma`.

!!! tip "Use `--fixed-bstar` when extrapolating real pre-launch arcs to 24+ hours"
    This 1-hour holdout check matches the same numerical model over ~3.3 hours. If you adapt this pattern to real pre-launch OPM/CAPS states with drag turned on and want tight pass predictions 12–24 hours later, pass `fixed_bstar=1e-4` to `tle_tailor.fit_tle` (or `--fixed-bstar 1e-4` on `tle-tailor example`) so free `B*` doesn't overfit short-arc residuals.

### Measured example run

A check with finite differences and `gmatpy 0.2.1` produced these **exported and reparsed** TLE errors:

| Interval | Samples | Position RMS (m) | Velocity RMS (m/s) |
| --- | ---: | ---: | ---: |
| Fit (`0–12,000 s`) | 101 | 152.598 | 0.138868 |
| Withheld holdout (`12,120–15,600 s`) | 30 | 185.249 | 0.190240 |

## Files written to `--output-dir`

| File | Contents |
| --- | --- |
| `reference_teme.feather` | Full TEME reference trajectory (fit + holdout) |
| `deployment.tle` | Fitted two-line TLE |
| `metrics.json` | Inputs, model settings, sample counts, exported fit/holdout RMS, versions, and driver hash |

Replace placeholder `99999` / `1800100` identifiers before distributing to tracking partners, and refit once measured post-separation telemetry arrives. See [Accuracy & limits](accuracy.md) and [Theory](theory.md).
