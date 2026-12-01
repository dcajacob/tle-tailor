# Support & Platform Matrix

TLE Tailor targets **standard CPython 3.12–3.14** and is tested and qualified primarily on **Linux x86_64** with `gmatpy==0.2.1`. Optional features (`[jax]`, `[spacetrack]`, `[plots]`, `[all]`) require installing their corresponding extra — see [Installation](installation.md).

*(While `gmatpy` also publishes binary wheels on PyPI for Linux ARM64 and macOS 11+, full TLE Tailor test runs and accuracy gates are currently executed on Linux x86_64. Windows, PyPy, free-threaded Python, and Python versions outside 3.12–3.14 are not supported.)*

## What each workflow needs

| Workflow | Reference source | Extra dependencies / setup |
| --- | --- | --- |
| Deployment prediction (`tle-tailor example`) | Bundled `gmatpy` | None beyond base install |
| Supplied ephemeris (`tle-tailor fit-ephemeris`) | Your Feather table (`TEME` / `ITRS`, `km` & `km/s`) | None beyond base install (`[jax]` optional) |
| Maintained notebooks | Same maintained scripts under `tle_tailor/examples/` | `--group notebooks` (+ extras if used) |
| Space-Track lookup (`tle-tailor spacetrack`) | Space-Track.org | `[spacetrack]` extra + your Space-Track account |
| SGP4 round-trip check (`validate-roundtrip`) | Inline SGP4 TLE | None beyond base install |
| External GMAT (`--propagator gmat`) | Local GMAT C++ Python API | Compatible external GMAT + `GMAT_API_PATH` / `GMAT_PYTHON` |

## Practical guidance

- **Choosing between FD and JAX:** Start with `method="fd"` for single fits or deep-space/circular orbits — it takes ~10–35 ms once imported and works everywhere. Use `method="jax"` (after `[jax]`) when running many near-Earth fits in one process or warming up a disk cache via `tle_tailor.warmup_jax()`.
- **Evaluating products:** Always look at physical position/velocity RMS over your target window — and hold back a future interval if you care about multi-hour or multi-day extrapolation (see [Interpreting accuracy & limits](accuracy.md)).
- **Research & historical notebooks:** Only the 14 maintained workflow companions (and `deployment.ipynb`) are part of the automated release gate. Older exploratory notebooks remain preserved in the repository for reference and may expect extra local data or external GMAT installations.
