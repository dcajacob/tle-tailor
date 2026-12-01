# Quickstart

Go from an unpacked checkout to a fitted SGP4 TLE in under five minutes.

## 1. Run the built-in deployment example

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed:

```bash
uv run tle-tailor example --output deployment.tle
```

`uv` resolves Python 3.14 and installs TLE Tailor along with `gmatpy` automatically on the first run; after that, the command runs completely offline. It takes a synthetic LEO deployment orbit, propagates a 12,000-second reference trajectory with GMAT, fits an SGP4 TLE over 101 samples, prints the position/velocity RMS of the **exported** TLE, and writes two standard 69-character TLE lines to `deployment.tle` (refusing to overwrite if the file already exists).

## 2. Plug in your launch provider's orbit

Once you confirm your provider is giving you **osculating Keplerian elements in `EarthMJ2000Eq` at a UTC epoch**, pass them straight on the CLI:

```bash
uv run tle-tailor example \
  --epoch 2024-01-01T00:00:00Z \
  --elements 6878.137 0.001 97.5 20 30 40 \
  --duration 12000 \
  --cadence 120 \
  --fixed-bstar 1e-4 \
  --satnum 99999 \
  --intldesg 24001A \
  --output mission-prelaunch.tle
```

The six `--elements` arguments are:

1. Semi-major axis (**km**, not altitude above Earth)
2. Eccentricity (`0 <= e < 1`)
3. Inclination (**deg**)
4. Right ascension of ascending node, RAAN (**deg**)
5. Argument of periapsis (**deg**)
6. **True anomaly** (**deg** — convert mean anomaly first if your provider sent mean anomaly)

**Tip for short pre-launch arcs:** Over a short 2–4 hour deployment window, atmospheric drag barely bends the orbit, so letting the solver vary `B*` freely often absorbs numerical gravity differences into a huge artificial `B*` that drifts by 10+ km over the next day. Passing `--fixed-bstar 1e-4` (or an estimate matching your spacecraft ballistic coefficient) keeps next-day propagation much tighter while adding only a few meters to the fit-window RMS.

You can also inspect or edit the defaults directly in [deployment.py](tle_tailor/examples/scripts/deployment.py). See [Deployment predictions](docs/deployment.md) for all conventions and force-model options.

## 3. Fit an existing ephemeris directly

If you already have time-series Cartesian positions and velocities from onboard GPS or another propagator, skip GMAT propagation and fit the trajectory file directly:

```bash
uv run tle-tailor fit-ephemeris my-orbit.fth --frame ITRS --output fitted.tle
```

Your Feather table (`.fth` or `.feather`) just needs timezone-aware UTC `timestamp` (or `time`) plus `x`, `y`, `z` (`km`) and `xdot`, `ydot`, `zdot` (`km/s`) in either `TEME` or `ITRS`. See [Supplied ephemerides](docs/ephemerides.md) and the [GPS ephemeris walkthrough](docs/walkthrough-gps.md).

## 4. Call the Python solver directly

When you want custom force settings (like turning drag on in GMAT with your actual satellite mass and area), drive `propagate()` and `tle_tailor.fit_tle()` in Python:

```python
import numpy as np
import tle_tailor
from tle_tailor.propagation import CartesianState, get_propagator, propagate

initial = CartesianState(
    [-3173.9143, -6203.9472, 802.1401, -0.99114, 1.42337, 7.44539],
    "2021-03-05T13:12:29.258Z",
    frame="ITRS",
)

propagator = get_propagator(
    "gmatpy",
    forces={"degree": 70, "order": 70, "sun": True, "moon": True, "drag": True, "srp": False},
    spacecraft={"mass_kg": 15.0, "drag_area_m2": 0.087},
)

samples = propagate(initial, np.arange(0.0, 12001.0, 120.0), propagator=propagator)
result = tle_tailor.fit_tle(samples, method="fd", fixed_bstar=1e-4)

print(f"Exported TLE RMS: {result.exported_position_rms_km * 1000:.1f} m")
print("\n".join(result.tle_lines))
```

## Where to go next

- **Want end-to-end examples with held-out validation checks?** Follow the [deployment prediction walkthrough](docs/walkthrough-deployment.md), [GPS ephemeris walkthrough](docs/walkthrough-gps.md), or [NovAtel EDIE log walkthrough](docs/walkthrough-edie.md).
- **Need full parameter details?** Check the [Python API](docs/api.md) and [CLI reference](docs/cli.md).
- **Prefer interactive notebooks or installing extras?** See [Scripts & notebooks](docs/workflows.md) and [Installation](docs/installation.md).
- **Checking catalog TLEs?** Try [Space-Track lookups](docs/spacetrack.md).
