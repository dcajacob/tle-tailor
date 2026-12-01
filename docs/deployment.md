# Deployment Predictions to TLE

When a launch provider sends you a predicted separation state or osculating Keplerian elements ahead of launch, you cannot turn those numbers directly into a TLE — TLEs store **SGP4 mean elements**, not osculating elements.

`tle-tailor example` (or `tle_tailor.fit_tle` in Python) bridges that gap: it propagates your osculating initial state forward with bundled **`gmatpy`** to create a numerical reference trajectory, then fits an SGP4 TLE to those samples.

=== "CLI"

    ```bash
    # Run the built-in synthetic deployment demo
    uv run tle-tailor example --output deployment.tle

    # Substitute your launch provider's epoch and osculating EarthMJ2000Eq elements
    uv run tle-tailor example \
      --epoch 2024-01-01T00:00:00Z \
      --elements 6878.137 0.001 97.5 20 30 40 \
      --duration 12000 \
      --cadence 120 \
      --fixed-bstar 1e-4 \
      --satnum 99999 \
      --intldesg 24001A \
      --output my-deployment.tle
    ```

=== "Python"

    ```python
    import numpy as np
    import tle_tailor
    from tle_tailor.propagation import CartesianState, propagate

    initial = CartesianState(
        [6878.137, 0.0, 0.0, 0.0, -0.99, 7.55],
        "2024-01-01T00:00:00Z",
        frame="EarthMJ2000Eq",
    )
    samples = propagate(initial, np.arange(0.0, 12001.0, 120.0))
    result = tle_tailor.fit_tle(samples, fixed_bstar=1e-4, satnum=99999, intldesg="24001A")
    print("\n".join(result.tle_lines))
    ```

The editable CLI defaults also live in [`deployment.py`](../tle_tailor/examples/scripts/deployment.py); run `uv run tle-tailor example --help` or read the [CLI reference](cli.md) for every flag.

## Checking conventions with your launch provider

Before plugging numbers in, double-check the launch provider's spec against what the CLI expects:

| Input | Required convention |
| --- | --- |
| Epoch | Timezone-aware ISO 8601 UTC (e.g. `2024-01-01T00:00:00Z`). Convert TAI, TT, or GPS time explicitly first. |
| Origin / frame | Earth-centered `EarthMJ2000Eq` (mean equator and equinox of J2000). Verify what a generic "ECI" label actually means. |
| Semi-major axis | **km**, measured from Earth's center (not altitude above Earth's radius). |
| Eccentricity | Dimensionless, elliptic (`0 <= e < 1`). |
| Inclination | **Degrees**, `0..180`. |
| RAAN, AOP, True Anomaly | **Degrees**, `0 <= angle < 360`. Notice the sixth element is **true anomaly**, not mean anomaly. |
| Element type | **Osculating** Keplerian elements at the deployment epoch, not SGP4 mean elements. |

!!! tip "Fixing `B*` on short pre-launch arcs (2–4 hours)"
    Launch-provider pre-launch OPMs or CAPS separation estimates are commonly fitted over just a couple of orbits (12,000 s / ~3.3 hours). Over that brief span, atmospheric drag has almost no measurable effect — so if you leave `B*` free to float, the solver will often stuff higher-order geopotential or third-body differences into an unphysical `B*` (`1e-3` to `1e-2`), causing **10–15 km of along-track drift over the next 24 hours**.

    Passing `--fixed-bstar 1e-4` (or a value matched to your spacecraft's ballistic coefficient) keeps next-day pass predictions dramatically tighter (often under ~1 km) while costing only ~5–15 m on the 3-hour fit RMS.

## Force model defaults vs. custom spacecraft models

On the CLI, `tle-tailor example` converts your Keplerian elements with `gmatpy.convert_state(..., anomaly="TA")` and propagates using the adapter's default model:

- **Gravity & third bodies:** EGM96 8×8, Sun, Moon
- **Drag & SRP:** Spherical SRP on, atmospheric drag **off**, 1,000 kg / 1 m² spacecraft

That keeps the CLI fast and simple for generic checks, but if your LEO CubeSat sits low enough that drag and higher-degree gravity matter over a longer arc, use [`get_propagator`](propagators.md) in Python (see the [Python API guide](api.md)) so you can plug in your actual mass, drag area, `Cd`, and a 70×70 gravity field.

## Choosing options & tracking IDs

- **`--method fd` / `--method jax`**: Finite differences work out of the box for every orbit; `--method jax` uses forward-mode autodiff (`tle-tailor[jax]`) and falls back automatically to central FD when an orbit sits outside `sgp4_jax`'s near-Earth bounds (`period >= 225 min`, low perigee, circular, or equatorial).
- **`--epoch-obs INDEX`**: Picks which sample sets the output TLE epoch (`0` = separation epoch by default).
- **`--satnum` / `--intldesg`**: Override placeholder IDs (`99999` / `1800100`) once you coordinate a tracking ID with your mission partners.

Once generated, check the exported TLE's fit RMS (measured after 69-character TLE text rounding) — and remember that a pre-launch TLE can only reflect the predicted state vector and assumed forces. Plan to update it as soon as GPS telemetry or tracking observations arrive after separation.

For a complete worked example including a separate hold-out interval check, walk through [Pre-launch deployment to TLE](walkthrough-deployment.md).
