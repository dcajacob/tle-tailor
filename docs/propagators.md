# Propagators, Frames & Sampling

In TLE Tailor, **trajectory generation** and **TLE fitting** are cleanly separated:

1. A propagator generates (or loads) reference TEME Cartesian samples `(t, r, v)`.
2. The fitter adjusts an **SGP4** model until SGP4 matches those TEME states as closely as possible.

That means **the fitted forward model is always SGP4**, even when the reference trajectory came from high-fidelity numerical integration in GMAT or onboard GPS fixes.

| Source | Typical use | Initial input |
| --- | --- | --- |
| **`gmatpy` (default)** | Pre-launch & deployment predictions | `CartesianState` (osculating) or `TLEOrbit` |
| **Supplied ephemeris** | Fitting GPS telemetry, Modified ITC (`MEME`), or external ephemerides | `Ephemeris` / Feather / Modified ITC (`TEME`, `ITRS`, `MEME`, `EarthICRF`) |
| **`sgp4`** | Round-trip validation (`validate-roundtrip`) | Existing `TLEOrbit` mean elements |
| **`sgp4-xp`** | Optional Type 4 SGP4-XP propagation/round-trip (BYOB USSF binaries) | Type 4 `TLEOrbit` or `Sgp4XpSatellite` |
| **`gmat` (external local API)** | Custom external GMAT plugins, propagators, or Jupiter gravity | `CartesianState` or `TLEOrbit` |
| **Custom propagator** | Plug in Orekit, Poliastro, or your own force model | Implements `propagate(initial, times) -> Ephemeris` |

---

## Generating a numerical reference in Python

```python
import numpy as np
import tle_tailor
from tle_tailor.propagation import CartesianState, get_propagator

initial = CartesianState(
    [7000.0, 0.0, 0.0, 0.0, 5.3, 5.3],
    "2024-01-01T00:00:00Z",
    frame="EarthMJ2000Eq",
)

backend = get_propagator(
    "gmatpy",
    forces={"degree": 8, "order": 8, "sun": True, "moon": True, "srp": False, "drag": True,
            "f107": 150, "f107a": 150, "kp": 3},
    spacecraft={"mass_kg": 15.0, "drag_area_m2": 0.087},
    accuracy=1e-12,
    max_step_s=60.0,
)

samples = backend.propagate(initial, np.arange(0.0, 12001.0, 120.0))
result = tle_tailor.fit_tle(samples, method="fd", fixed_bstar=1e-4)
print("\n".join(result.tle_lines))
```

Notice `get_propagator(...)` accepts plain Python dicts for `forces` and `spacecraft` so you don't have to import native GMAT classes ahead of time — invalid fields raise an explicit error before integration. Need `as_fitter_inputs()` for legacy fitters or `to_dataframe()` to export a Feather file? Both live directly on [`Ephemeris`](api.md#propagation-api-tle_tailorpropagation).

---

## Frames, time & sampling rules

- **Supported `CartesianState` frames:** `"EarthMJ2000Eq"`, `"EarthICRF"`, `"TEME"`, or `"ITRS"`. Generic labels like `"ECI"` or `"ECEF"` are rejected because ambiguity in frame realization or rotating-frame velocity ruins a fit.
- **Time scale & precision:** Epochs must be timezone-aware UTC (ISO 8601 strings with `Z`/offset or aware `datetime` / `pd.Timestamp`). Elapsed `times` must be finite, nonnegative, nondecreasing SI seconds from `initial.epoch`.
- **Leap-second boundaries:** Because SGP4's Python `jday_datetime` bridge uses Gregorian datetimes, trajectories crossing a UTC leap second are rejected explicitly rather than silently misaligning by 1 second (~7.5 km in LEO).
- **`TLEOrbit.from_lines(l1, l2, epoch=...)`:** Preserves the original TLE mean elements, optionally re-anchoring `t = 0` at a new `epoch`. When handed to `gmatpy` or `gmat`, SGP4 evaluates the osculating TEME state at `epoch` and numerically integrates from there.
- **Immutable TEME output:** Every `Ephemeris` holds read-only `(N, 2, 3)` TEME arrays (`km` and `km/s`) and UTC timestamps, making it safe to slice or inspect without mutating upstream samples.

---

## Choosing or registering another backend

- **SGP4 self-check:** `get_propagator("sgp4")` samples a `TLEOrbit` directly with SGP4 (`CartesianState` is rejected since you can't sample an arbitrary state directly with mean-element SGP4). Or run `uv run tle-tailor validate-roundtrip` on the CLI.
- **SGP4-XP (optional Type 4 binaries):** `get_propagator("sgp4-xp", lib_path=...)` propagates Type 4 TLEs via user-supplied USSF `Sgp4Prop` binaries, and `tle_tailor.fit_tle(..., model="sgp4-xp")` fits 8-parameter Type 4 TLEs (`BTERM` + `AGOM`). See [SGP4-XP (Type 4)](sgp4-xp.md).
- **External GMAT worker:** `get_propagator("gmat", api_path=..., python_executable=...)` isolates a local GMAT C++ Python binding in a fresh subprocess. See [External local GMAT](local_gmat.md).
- **Custom backend:** Implement `propagate(initial, times) -> Ephemeris` returning the exact requested timestamp grid and either pass the instance to `propagate(..., propagator=my_backend)` or register it once via `register_propagator("my_name", my_factory)`.
