# GPS & Supplied Ephemerides

If you already have a spacecraft trajectory — from an onboard GPS receiver, flight dynamics orbit determination, or another propagator — fit it directly with `tle-tailor fit-ephemeris` or `tle_tailor.fit_tle`. There is no reason to re-propagate an orbit you already measured.

=== "CLI"

    ```bash
    uv run tle-tailor fit-ephemeris my-orbit.fth --frame ITRS --output fitted.tle
    ```

=== "Python"

    ```python
    import tle_tailor
    from tle_tailor.examples.scripts.ephemeris_to_tle import load_samples

    samples = load_samples("my-orbit.fth", frame="ITRS")
    result = tle_tailor.fit_tle(samples, method="fd")
    print("\n".join(result.tle_lines))
    ```

## Expected Feather schema

The CLI reads an Apache Feather file (`.fth` or `.feather`) containing full 6-state Cartesian vectors and UTC timestamps:

| Column | Required format & units |
| --- | --- |
| `timestamp` *(or legacy `time`)* | Timezone-aware **UTC** datetimes, strictly increasing and unique (at least 8 samples) |
| `x`, `y`, `z` | Cartesian position in **km** |
| `xdot`, `ydot`, `zdot` | Cartesian velocity in **km/s** |

If you build trajectories with [`Ephemeris.to_dataframe()`](propagators.md#frames-time-sampling-rules), `df.to_feather("my-orbit.fth")` already writes this exact layout.

!!! warning "Watch out for common GPS data traps"
    - **GPS time is not UTC:** Convert GPS week + seconds-of-week to true UTC explicitly before tagging timestamps as UTC.
    - **Rotating-frame velocity (`ITRS` / ECEF):** Pass `--frame ITRS` (or `TEME`) matching **both** position and velocity. TLE Tailor uses Astropy's velocity-aware `ITRS → TEME` transform so Earth rotation rate is properly handled. Do not feed generic "ECI/ECEF" files without checking the frame definition, and never rotate position without adjusting velocity.
    - **Outlier & status filtering:** Bad GPS fixes can pull a least-squares fit wildly off course. Filter on your receiver's solution flags first, and consider keeping the tail end of the arc as a hold-out check (see the [GPS walkthrough](walkthrough-gps.md)).

## Fitting options

Both CLI and Python let you tune how the fit runs:

- `--method jax`: Uses analytical autodiff derivatives (`tle-tailor[jax]`), automatically falling back to central FD if the orbit is deep-space (`period >= 225 min`), very low perigee (`< 220 km`), nearly circular (`e <= 1e-4`), or equatorial.
- `--fixed-bstar VALUE`: Holds `B*` constant during the solve instead of fitting drag. Useful on short arcs (< 12 h) where drag isn't observable.
- `--epoch-obs INDEX`: Chooses which sample's timestamp sets the TLE epoch (`0` = start of file; pass `-1` in Python `fit_tle` for end of arc).
- `--satnum` / `--intldesg`: Assigns the output TLE's NORAD catalog number and international designator.
- `--output PATH`: Writes the two 69-character lines cleanly to a new file (never overwrites existing files).

## Modified ITC (`MEME` / SpaceX Starlink) ephemerides

Public Starlink operational ephemerides (via SpaceX or Space-Track) use the Modified ITC text format: a key-value header (`created`, `ephemeris_start`, `ephemeris_stop`, `step_size`, `ephemeris_source`, covariance frame such as `UVW`) followed by `YYYYDDDHHMMSS.SSS x y z vx vy vz` states and optional 21 lower-triangular covariance entries per epoch.

```python
import tle_tailor
from tle_tailor.propagation import load_modified_itc, read_modified_itc

# Load states directly as a TEME Ephemeris (frame="MEME" bridges EarthMJ2000Eq -> EarthICRF -> GCRS -> TEME)
samples = load_modified_itc("MEME_46059_STARLINK-1570.txt", frame="MEME", stride=5)
result = tle_tailor.fit_tle(samples, method="fd", satnum=46059)

# Or inspect header metadata and unpacked (N, 6, 6) covariance alongside the Ephemeris
full = read_modified_itc("MEME_46059_STARLINK-1570.txt", frame="MEME", stride=15, include_covariance=True)
print(full.metadata["ephemeris_source"], full.covariance_frame, full.covariance.shape)
```

- Supported input frames: `"MEME"` (default, canonicalized to `"EarthMJ2000Eq"`), `"EarthMJ2000Eq"`, `"EarthICRF"`, `"TEME"`, and `"ITRS"`.
- Filter before coordinate conversion with `start`, `stop` (aware UTC timestamps or ISO strings), and `stride` (`int >= 1`).
- **Actively thrusting satellites:** On passive-decay arcs, SGP4 / [SGP4-XP](sgp4-xp.md) can fit multi-hour Starlink ephemerides accurately. On actively station-keeping satellites executing periodic Hall-thruster orbit raises, any zero-thrust GP/SGP4 model hits an irreducible thrust floor across maneuver intervals.

## Next steps

- Follow the [GPS ephemeris walkthrough](walkthrough-gps.md) for quality filtering and a hold-out accuracy check.
- Working with NovAtel OEM `BESTXYZ` logs? See the optional [NovAtel EDIE receiver walkthrough](walkthrough-edie.md).
- Want to see the retained GPS and ICESat notebook studies? Browse [Scripts & notebooks](workflows.md).
