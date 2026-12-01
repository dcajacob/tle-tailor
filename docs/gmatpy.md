# Bundled Numerical Propagation (`gmatpy`)

**`gmatpy 0.2.1`** ships directly with TLE Tailor as a normal dependency, bringing NASA's headless **GMAT R2026a** propagator and its scientific data files cleanly inside Python — no manual GMAT installation, CMake build, or `load_gmat.py` setup needed.

```python
import numpy as np
import tle_tailor
from tle_tailor.propagation import CartesianState, get_propagator

initial = CartesianState(
    [7000.0, 0.0, 0.0, 0.0, 5.3, 5.3],
    "2024-01-01T00:00:00Z",
    frame="EarthMJ2000Eq",
)
samples = get_propagator("gmatpy").propagate(initial, [0, 120, 240])
```

*(Three samples are enough to inspect the bridge; pass at least 8 samples spanning a couple of hours before calling `tle_tailor.fit_tle(samples)`.)*

## Default physics & force settings

Unless you pass custom `forces` or `spacecraft` dicts to `get_propagator("gmatpy", ...)`:

- **Gravity:** EGM96 8×8
- **Third bodies:** Sun and Moon point-mass perturbations *(Jupiter isn't exposed in standalone `gmatpy` 0.2.1; use the [external `gmat` backend](local_gmat.md) if you need Jupiter)*
- **Non-conservative forces:** Spherical SRP enabled (`cr=1.8`), atmospheric drag **off** (`f107=150`, `f107a=150`, `kp=3.0` when enabled)
- **Spacecraft defaults:** `mass_kg=1000.0`, `drag_area_m2=1.0`, `srp_area_m2=1.0`, `cd=2.2`, `cr=1.8`
- **Integrator:** `accuracy=1e-12`, `max_step_s=60.0`

When fitting a small spacecraft or CubeSat in low Earth orbit over more than a couple of orbits, override `forces` (e.g., `degree=70, order=70, drag=True`) and `spacecraft` with your vehicle's actual mass and area — see the [Python API example](api.md#quick-example-deployment-state-to-tle-with-hold-out-check).

## Frames & scientific data caveats

- **Frame conversions:** Inputs in `EarthMJ2000Eq` and `EarthICRF` stay inside GMAT's native frames before conversion to TEME via Astropy's velocity-aware `GCRS → TEME` pipeline. Inputs in `ITRS` use Astropy's velocity-aware `ITRS → TEME` transform rather than GMAT `EarthFixed`.
- **Static scientific data snapshots:** `gmatpy 0.2.1` ships static Earth-orientation (EOP ending 2026-09-14), DE405 ephemeris (~1941–2201), and SPICE PCK snapshots (see [gmatpy docs](https://gmatpy.readthedocs.io/en/latest/)). Dates beyond the snapshot range extrapolate EOP, and drag uses constant `F10.7`/`Kp` unless you drive dynamic space-weather tables yourself.
- **Process thread-safety & multiprocessing:** GMAT's underlying native engine maintains process-global state, so calls inside one process are serialized under an internal lock. For parallel propagation across multiple workers, use multiprocessing with `spawn` — and never mix a separate local GMAT C++ binding in the same interpreter process as `gmatpy`.
