# SGP4-XP (`ephemeris_type=4`) Bring-Your-Own-Binaries Support

TLE Tailor optionally supports propagating and fitting **SGP4-XP (`ephemeris_type=4`)** TLEs via a bring-your-own-binaries (BYOB) adapter backed by the USSF Astrodynamics Standards `Sgp4Prop` shared libraries.

Unlike standard SGP4 (`ephemeris_type=0`), SGP4-XP adds an EGM96 higher-order gravity field, atmospheric drag parameterized by ballistic coefficient **`BTERM`** ($\mathrm{m^2/kg}$), and solar radiation pressure parameterized by area-to-mass ratio **`AGOM`** ($\mathrm{m^2/kg}$), while continuing to output Cartesian states in **TEME of Date**.

!!! note "External binaries required — never bundled"
    `tle-tailor` does **not** bundle or redistribute USSF Astrodynamics Standards binaries. Obtain your platform's `Sgp4Prop` archive directly from Space-Track.org (under Software / Astrodynamics Standards) and point `SGP4_XP_LIB_PATH`, `ASTROSTDS_LIB_PATH`, or `lib_path` / `sgp4_xp_lib_path` to it.

---

## Configure the `Sgp4Prop` shared library path

```bash
export SGP4_XP_LIB_PATH=/path/to/Sgp4Prop_v9.10
# Or point directly to the compiler subdirectory:
export SGP4_XP_LIB_PATH=/path/to/Sgp4Prop_v9.10/Sgp4Prop/Lib/Linux/x86/IFORT
```

TLE Tailor searches `lib_path` (when passed), `SGP4_XP_LIB_PATH`, and `ASTROSTDS_LIB_PATH`, descending automatically into standard extracted `Sgp4Prop/Lib/...` layouts.

- **Subprocess isolation:** SGP4-XP calls run inside an isolated worker subprocess ([`_sgp4_xp_worker.py`](api.md#propagation-api-tle_tailorpropagation)) with `LD_LIBRARY_PATH` (Linux), `DYLD_LIBRARY_PATH` (macOS), or `PATH` (Windows) configured automatically. You do **not** need to export `LD_LIBRARY_PATH` in your shell, and Intel OpenMP (`libiomp5`) remains isolated from NumPy/JAX in the parent process.
- **Linux compiler preference (`IFORT` over `GFORTRAN`):** Auto-discovery on Linux x86_64 prefers `IFORT` over `GFORTRAN` because USSF's bundled `GFORTRAN` `libpthread.so.0` fails against modern `glibc` (`GLIBC_PRIVATE`). If you explicitly point to `GFORTRAN` on a newer Linux distribution, the client detects this and raises actionable guidance to switch to `IFORT`.

---

## Propagating and fitting Type 4 TLEs in Python

```python
import tle_tailor
from tle_tailor.propagation import TLEOrbit, get_propagator, propagate

# 1. Propagate a Type 4 (SGP4-XP) TLE with external USSF binaries
l1 = "1 90029U RELEAS14 00 51.38558242  .00000961      0 0  44365-3 4 5319 "
l2 = "2 90029  98.7064 100.2836 0014146 119.4841 240.7749 14.21936187 1011 "
orbit = TLEOrbit.from_lines(l1, l2)
eph = propagate(orbit, [0.0, 3600.0, 7200.0], propagator=get_propagator("sgp4-xp"))

# 2. Fit a Type 4 TLE to any TEME Ephemeris (8 equinoctial + BTERM + AGOM parameters)
result = tle_tailor.fit_tle(
    eph,
    model="sgp4-xp",
    satnum=90029,
    intldesg="RELEAS14",
    # Optional: fix drag or SRP on short arcs or high-altitude orbits:
    # fixed_bterm=0.0,
    # fixed_agom=0.035,
)

print(result.tle_lines[0])
print(result.tle_lines[1])
print(result.tle_csv)
print(f"Exported RMS: {result.exported_position_rms_km * 1000:.2f} m")
```

### Important behavior & catalog notes

- **FD-only Jacobians:** Because USSF `Sgp4Prop` is a closed compiled binary library, `model="sgp4-xp"` evaluates batched central finite differences inside the worker subprocess. Passing `method="jax"` warns and falls back to central FD (or raises `ValueError` if `allow_fd_fallback=False`).
- **Auto-seeded `BTERM` at high altitude:** When `initial_bterm=None` (default), `fit_tle(..., model="sgp4-xp")` seeds `BTERM = 0.0` for perigee altitude $\ge 2000\ \mathrm{km}$ (where atmospheric drag has zero leverage at GEO/MEO) and `0.02` below $2000\ \mathrm{km}$.
- **Public Space-Track GP feed:** As of current public Space-Track catalog releases, public `gp` queries return Type `0` (SGP4/SDP4) elements rather than Type `4` TLEs. Type `4` reference elsets (`XP_*.els` / `rel14_type4.inp`) are included in USSF's `Sgp4Prop` verification package, and `fit_tle(..., model="sgp4-xp")` lets you fit your own Type `4` elsets directly from high-precision ephemerides.
