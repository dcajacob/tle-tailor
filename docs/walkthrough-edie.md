# Walkthrough: Decoding NovAtel Receiver Logs (EDIE)

If your spacecraft uses a NovAtel OEM receiver, this optional workflow puts a decoder directly in front of the [GPS ephemeris pipeline](walkthrough-gps.md):

**`BESTXYZ` OEM log → `novatel-edie` decode → quality/time checks → UTC/ITRS ephemeris → SGP4 TLE fit**

It relies on the released [`novatel-edie==2.10.11`](https://pypi.org/project/novatel-edie/2.10.11/) package via [`docs/examples/requirements-edie.txt`](examples/requirements-edie.txt), keeping EDIE out of TLE Tailor's core dependencies.

---

## 1. Run the synthetic round-trip demo

From a repo checkout with `uv` installed:

```bash
uv run --with-requirements docs/examples/requirements-edie.txt \
  python docs/examples/novatel_edie_to_tle.py --simulate --output-dir output/edie-demo
```

In `--simulate` mode, the [driver script](examples/novatel_edie_to_tle.py) propagates a synthetic 3-hour LEO trajectory (`91` samples at `120 s` cadence), converts full TEME states to ITRS, encodes valid NovAtel ASCII `BESTXYZ` frames with EDIE, decodes them right back out through EDIE, converts GPS time → UTC, runs the fit, and checks a withheld 1-hour hold-out.

*(Note: `--simulate` exercises EDIE's framing/CRC and decoder against synthetic orbit states — it does not simulate GNSS RF tracking.)*

---

## 2. How the decoder works safely

```python
import novatel_edie as ne
import novatel_edie.oem as oem
from novatel_edie.oem.messages import BESTXYZ_44CF

parser = oem.FileParser("recording.ascii")
parser.return_unknown_bytes = True
while True:
    try:
        message = parser.read()
    except ne.StreamEmptyException:
        break
    # Verify decoded message type is BESTXYZ_44CF (no silent drops)
```

Notice the strict decoding checks built into [`novatel_edie_to_tle.py`](examples/novatel_edie_to_tle.py):

- **No silent CRC drops:** `return_unknown_bytes = True` ensures damaged bytes, unknown messages, or mismatches against `--expected-messages` fail loudly instead of silently thinning your log.
- **Exact message schema:** Targets **`BESTXYZ_44CF`** (message ID 241 in `novatel-edie==2.10.11`). Older `BDE7` variants with `velocity_status`/`velocity_type` are explicitly rejected rather than guessed.

| Field | `BESTXYZ_44CF` attribute | Units / meaning |
| --- | --- | --- |
| ECEF position | `x`, `y`, `z` | meters |
| ECEF velocity | `x_1`, `y_1`, `z_1` | meters / second |
| Position status / type | `solution_status`, `position_type` | EDIE enums |
| Velocity status / type | `status`, `type` | EDIE enums |
| GPS time | `header.week`, `header.milliseconds` | Full GPS week + ms-of-week |
| Velocity latency | `latency` | seconds (`0.0` required) |

---

## 3. Time, datum, latency & quality filters

Before converting states into a Feather ephemeris (`timestamp`, `x/y/z` in km, `xdot/ydot/zdot` in km/s) and converting `ITRS → TEME`:

- **GPS week/ms → UTC:** Uses Astropy's leap-second-aware conversion (`Time(week * 604800.0, milliseconds / 1000.0, format="gps").utc`), cross-checked against `--utc-start` / `--utc-end` in real-input mode to catch week rollover errors immediately.
- **Datum assertion (`--datum ITRS`):** Verify your receiver's `OUTPUTDATUM` / `BESTDATUMINFO` configuration before labeling logs `ITRS`.
- **Zero velocity latency (`latency == 0`):** If your receiver outputs delayed velocity (`latency != 0`), interpolate/time-align velocity to the position header epoch before fitting; the example rejects nonzero latency rather than misaligning position and velocity.
- **Quality gates:** Retains `FINESTEERING`, `SOL_COMPUTED` position & velocity, `SINGLE` position type, and `DOPPLER_VELOCITY` velocity type (plus optional `--max-position-std-m` / `--max-velocity-std-m-s` cuts; adjust explicitly for RTK/PPP).

---

## 4. Fit, hold-out, and running on a real recording

The first `7,200 s` (`61` records) fit the TLE and the trailing hour (`30` records) stays withheld for hold-out scoring. Outputs (`decoded-itrs.fth`, `fitted.tle`, `report.json`, and `SIMULATED-bestxyz.ascii` when simulated) are written to `--output-dir` without overwriting existing files.

A local check (`2026-10-26`, CPython 3.14.4, `novatel-edie 2.10.11`, `gmatpy 0.2.1`) decoded **91/91** simulated records and measured **71.3866 m** fit / **347.7696 m** holdout position RMS (**0.115510 m/s** and **0.296960 m/s** velocity RMS).

To run the same pipeline on your own `BESTXYZ_44CF` ASCII recording:

```bash
uv run --with-requirements docs/examples/requirements-edie.txt \
  python docs/examples/novatel_edie_to_tle.py \
  --input recording.ascii \
  --datum ITRS \
  --expected-messages 91 \
  --utc-start 2024-01-01T00:00:00Z \
  --utc-end 2024-01-01T03:00:00Z \
  --fit-seconds 7200 \
  --output-dir output/decoded-recording
```

*(Verified with the published `novatel-edie==2.10.11` Linux x86_64 `abi3` wheel for CPython 3.12+; see [Installation](installation.md) for platform constraints.)*
