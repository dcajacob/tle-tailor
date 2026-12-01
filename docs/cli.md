# CLI Reference

Installing TLE Tailor registers two console entrypoints: `tle-tailor` (fitting, demos, and lookups) and `tle-tailor-login` (optional Space-Track `.env` helper).

Use `uv run tle-tailor ...` from a project checkout, or call `tle-tailor ...` directly inside an activated environment.

---

## `tle-tailor example`

Propagate osculating Keplerian elements in `EarthMJ2000Eq` with bundled `gmatpy` and fit an SGP4 TLE. Without arguments, runs the built-in synthetic LEO deployment demo offline.

```bash
uv run tle-tailor example --output deployment.tle
```

| Flag | Default | Description |
| --- | --- | --- |
| `--epoch` | `2024-01-01T00:00:00Z` | Timezone-aware UTC ISO 8601 deployment epoch. |
| `--elements SMA_KM E I_DEG RAAN_DEG AOP_DEG TA_DEG` | `6878.137 0.001 97.5 20 30 40` | Six osculating Keplerian elements in `EarthMJ2000Eq` (sixth value is **true anomaly**, not mean anomaly). |
| `--duration` | `12000` | Reference propagation span in seconds. |
| `--cadence` | `120` | Sampling interval in seconds. |
| `--method` | `fd` | Jacobian method: `fd` (finite differences) or `jax` (`tle-tailor[jax]`, with automatic FD fallback outside near-Earth bounds). |
| `--fixed-bstar` | unset (free) | Hold `B*` constant in `[-1, 1]` instead of solving for drag. Helpful on short 2–4 h launch arcs. |
| `--epoch-obs` | `0` | Sample index setting the fitted TLE epoch (`0` = first sample). |
| `--satnum` | `99999` | NORAD catalog number (`1..339999`). |
| `--intldesg` | `1800100` | International designator (`1..8` printable ASCII characters, no whitespace). |
| `--output` | stdout only | Write the two TLE lines to a new file. Refuses to overwrite existing files or follow symlinks. |

---

## `tle-tailor fit-ephemeris`

Fit a supplied Apache Feather ephemeris directly, without GMAT propagation.

```bash
uv run tle-tailor fit-ephemeris my-orbit.fth --frame ITRS --fixed-bstar 1e-4 --output fitted.tle
```

| Argument / Flag | Default | Description |
| --- | --- | --- |
| `FILE` | required | Path to a Feather file (`.fth` or `.feather`) with `timestamp` (or `time`), `x`, `y`, `z` (`km`), and `xdot`, `ydot`, `zdot` (`km/s`). Requires at least 8 samples and strictly increasing unique UTC timestamps. |
| `--frame` | required | Coordinate frame of **both** position and velocity: `TEME` or `ITRS`. (`ITRS` is converted to `TEME` via Astropy with Earth rotation rate included.) |
| `--method` | `fd` | `fd` or `jax`. |
| `--fixed-bstar` | unset | Hold `B*` constant during the fit (`[-1, 1]`). |
| `--epoch-obs` | `0` | Sample index defining the output TLE epoch. |
| `--satnum` | `99999` | NORAD catalog number (`1..339999`). |
| `--intldesg` | `1800100` | International designator (`1..8` characters). |
| `--output` | stdout only | Save the two TLE lines to a new file without overwriting. |

---

## `tle-tailor validate-roundtrip`

Run a quick SGP4 self-consistency check (samples a reference TLE with SGP4 and fits it back with SGP4).

```bash
uv run tle-tailor validate-roundtrip --method fd
```

| Flag | Default | Description |
| --- | --- | --- |
| `--method` | `fd` | `fd` or `jax`. |

---

## `tle-tailor spacetrack`

Fetch and checksum-validate the latest TLE for a catalog object from Space-Track (requires `tle-tailor[spacetrack]`).

```bash
uv run tle-tailor spacetrack --norad-id 25544
```

| Flag | Default | Description |
| --- | --- | --- |
| `--norad-id NUMBER` | required | Positive NORAD catalog ID. |
| `--non-interactive` | `false` | Read `SPACETRACK_USER` / `SPACETRACK_PWD` from environment variables or a configured private `.env` file instead of prompting interactively in memory. |

---

## `tle-tailor-login`

Save Space-Track credentials interactively into a private `0600` `.env` file (or check whether local credentials are already configured).

```bash
uv run tle-tailor-login
uv run tle-tailor-login --check
```

| Flag | Default | Description |
| --- | --- | --- |
| `--env-file` | `.env` (or `$TLE_TAILOR_ENV_FILE`) | Custom path for the private `.env` file. |
| `--check` | `false` | Verify local credentials are present without contacting Space-Track. |
