# Walkthrough: GPS Ephemeris to TLE

When your spacecraft already downlinks onboard GPS positions and velocities (or you have a post-processed orbit ephemeris), you don't want to propagate a numerical model over top of them — you want to fit SGP4 straight to the observations.

The [GPS driver](examples/gps_to_tle.py) walks through that workflow end to end with two modes:

- **`--input FILE`:** Read your prepared Feather ephemeris (no propagation step), filter bad fixes, convert `ITRS → TEME`, fit a TLE on the leading window, and score extrapolation on withheld tail samples.
- **`--simulate`:** Generate an offline synthetic noisy-ITRS dataset with a few flagged bad fixes so you can test the whole pipeline without flight data.

*(For a quick one-liner without holdout splitting, see [`tle-tailor fit-ephemeris`](ephemerides.md).)*

---

## 1. Input table contract

Prepare an Apache Feather table (`.fth` or `.feather`) with full 6-state vectors:

| Column | Required meaning |
| --- | --- |
| `timestamp` *(or `time`)* | Timezone-aware **UTC** datetime per row, strictly increasing and unique |
| `x`, `y`, `z` | Earth-centered Cartesian position in **km** |
| `xdot`, `ydot`, `zdot` | Matching Cartesian velocity in **km/s** |
| *(optional)* status column | Receiver solution quality flag for pre-fit filtering |

!!! warning "Time scale & rotating-frame checklist"
    - **Convert GPS time to UTC first:** Don't slap a `UTC` timezone label onto raw GPS week/tow timestamps without applying the GPS–UTC leap-second offset.
    - **Convert velocity with rotation rate:** Declare `--frame ITRS` (or `TEME`) for both position and velocity. Never transform ECEF positions with a rotation matrix alone and forget the $\boldsymbol{\omega} \times \mathbf{r}$ velocity term.
    - **Units:** Convert receiver meters and meters/sec cleanly to **km** and **km/s**.
    - **Leap seconds:** TLE Tailor uses Python `datetime` subtraction internally and rejects intervals spanning a UTC leap second; split those at the boundary.

---

## 2. Filter bad fixes before fitting

A handful of unlocked or diverged GPS solutions can pull an unweighted least-squares fit wildly off course. Filter on your receiver's documented fix-status flag first:

```bash
uv run python docs/examples/gps_to_tle.py \
  --input my-gps-utc.fth \
  --frame ITRS \
  --status-column status \
  --accepted-status valid \
  --fit-seconds 7200 \
  --output-dir output/gps-fit
```

`gps_to_tle.py` keeps only rows matching `--accepted-status`, saves them to `selected_input.feather`, validates timestamps/units with [`load_samples`](ephemerides.md), and refuses to touch your original input file or overwrite an existing `--output-dir`.

---

## 3. Convert frames, fit, and evaluate hold-out

```python
from tle_tailor.examples.scripts.ephemeris_to_tle import load_samples
from tle_tailor.examples.scripts._fitting import fit_samples
from tle_tailor.examples.scripts.gmat_integration.gmatpy_state_to_tle import state_rms
from tle_tailor.propagation import TLEOrbit

samples = load_samples(selected_input, frame="ITRS")  # uses offline Astropy ITRS -> TEME
# Split samples at --fit-seconds (e.g. first 2 h fit, remainder held out)
lines = fit_samples(fit, method="fd", output=new_directory / "fitted.tle")
product = TLEOrbit.from_lines(*lines)
```

Notice two things the driver does automatically:

1. For `--frame ITRS`, Astropy attaches a `CartesianDifferential` at each epoch so rotating-frame velocity transforms accurately into TEME (offline IERS mode — no network download needed).
2. Everything strictly after `--fit-seconds` stays completely outside the fit, giving you an honest hold-out position and velocity RMS of the **exported and reparsed TLE**. Pass `--method jax` to switch from FD to JAX autodiff.

---

## 4. Try the offline simulation mode

Don't have flight telemetry handy? Generate and fit a seeded noisy-ITRS fixture locally:

```bash
uv run python docs/examples/gps_to_tle.py --simulate --output-dir output/gps-simulated
```

Behind the scenes, `--simulate` propagates the synthetic LEO orbit from [Deployment predictions](deployment.md) for 3 hours at 120-second cadence (91 points), converts it to ITRS, injects Gaussian noise (`10 m` position / `0.1 m/s` velocity, seed `20261026`), corrupts 3 rows as `invalid`, filters `status == valid` (leaving 59 fit observations over `0–7,200 s` and 29 holdout observations over `7,320–10,800 s`), and prints both observation errors and errors vs. the noiseless truth reference.

A check run of that seeded simulation with FD produced these **exported TLE** errors against the retained noisy observations:

| Evaluation interval | Samples | Position RMS (m) | Velocity RMS (m/s) |
| --- | ---: | ---: | ---: |
| Fit (`0–7,200 s`) | 59 | 70.842 | 0.207323 |
| Withheld observations (`7,320–10,800 s`) | 29 | 353.095 | 0.349482 |

## Products written to `--output-dir`

| File | Description |
| --- | --- |
| `selected_input.feather` | Status-filtered rows in their input frame |
| `fit_teme.feather`, `holdout_teme.feather` | TEME fit and withheld splits |
| `fitted.tle` | Two exported TLE lines (update `satnum`/`intldesg` before operational use) |
| `metrics.json` | Counts, hashes, intervals, package versions, and exported fit/holdout RMS |
| `simulated_gps_itrs.feather`, `simulated_reference_teme.feather` | Written in `--simulate` mode for inspecting synthetic inputs and truth |

Working directly from raw NovAtel OEM receiver logs? Continue to the [NovAtel EDIE walkthrough](walkthrough-edie.md).
