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

## Next steps

- Follow the [GPS ephemeris walkthrough](walkthrough-gps.md) for quality filtering and a hold-out accuracy check.
- Working with NovAtel OEM `BESTXYZ` logs? See the optional [NovAtel EDIE receiver walkthrough](walkthrough-edie.md).
- Want to see the retained GPS and ICESat notebook studies? Browse [Scripts & notebooks](workflows.md).
