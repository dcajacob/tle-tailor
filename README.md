# TLE Tailor

**Fit SGP4 Two-Line Element sets (TLEs) to launch-provider predictions, numerical trajectories, and onboard GPS ephemerides in Python.**

Generating a TLE turns out to be trickier than it first looks. TLEs do not store Keplerian or osculating orbital elements — they store **SGP4 mean elements** tuned to SGP4's analytical perturbation theory. Because there is no closed-form conversion from a Cartesian state vector or osculating element set to a TLE, you sample a reference trajectory over time and solve for the SGP4 elements (including drag `B*`) via nonlinear least squares, a process known as differential correction.

TLE Tailor handles that pipeline end to end so spacecraft teams can generate initial tracking TLEs before launch, refine them once GPS telemetry comes down, and hand tracking partners products that match what SGP4 will actually propagate.

## What you can do with it

- **Pre-launch & deployment predictions → TLE:** Take osculating Keplerian elements or a Cartesian deployment state, propagate a high-fidelity numerical reference trajectory with the bundled **`gmatpy`** backend (no separate GMAT install needed), and fit a TLE to it.
- **Onboard GPS / supplied ephemerides → TLE:** Fit a TLE directly to time-series TEME, ITRS, or Modified ITC (`MEME` / Starlink) position/velocity observations without re-propagating.
- **Optional SGP4-XP (`ephemeris_type=4`) support:** Bring your own USSF Astrodynamics Standards `Sgp4Prop` shared libraries (`SGP4_XP_LIB_PATH`) to propagate Type 4 TLEs or fit 8-parameter EGM96 + `BTERM` drag + `AGOM` SRP TLEs with `fit_tle(..., model="sgp4-xp")`.
- **Fast derivatives — FD or JAX autodiff:** Solve with central finite differences out of the box, or install `tle-tailor[jax]` for analytical forward-mode Jacobians via JAX (`sgp4_jax`) with persistent disk compilation caching and automatic finite-difference fallback on deep-space, low-perigee, or near-singular orbits.
- **Tackle short launch arcs cleanly:** Hold `B*` fixed (`--fixed-bstar` / `fixed_bstar=...`) on short 2–4 hour pre-launch arcs so unmodeled gravity/drag residuals don't inflate `B*` and ruin next-day pass predictions.
- **Look up catalog TLEs:** Fetch current TLEs from Space-Track with optional interactive or environment credentials (`tle-tailor[spacetrack]`).

## Try it in 30 seconds

With [uv](https://docs.astral.sh/uv/getting-started/installation/) installed, run the built-in deployment demo from the repo root (or follow the [5-minute Quickstart](QUICKSTART.md)):

```bash
# Propagate a synthetic deployment orbit with bundled gmatpy and fit an SGP4 TLE
uv run tle-tailor example --output deployment.tle

# Fit an existing Cartesian Feather ephemeris directly (TEME or ITRS, km and km/s)
uv run tle-tailor fit-ephemeris my-orbit.fth --frame ITRS --fixed-bstar 1e-4 --output fitted.tle
```

Or drive the solver straight from Python:

```python
import numpy as np
import tle_tailor
from tle_tailor.propagation import CartesianState, propagate

# 1. Start from an osculating ECI state (e.g. a deployment estimate)
initial = CartesianState(
    [6878.137, 0.0, 0.0, 0.0, -0.99, 7.55],
    "2024-01-01T00:00:00Z",
    frame="EarthMJ2000Eq",
)

# 2. Sample a reference trajectory with bundled gmatpy (EGM96 + Sun/Moon/SRP by default)
samples = propagate(initial, np.arange(0.0, 12001.0, 120.0))

# 3. Fit an SGP4 TLE in equinoctial elements (hold B* fixed on short launch arcs)
result = tle_tailor.fit_tle(samples, method="fd", fixed_bstar=1e-4, satnum=99999)

print(f"Converged={result.converged} in {result.iterations} iters "
      f"(exported RMS = {result.exported_position_rms_km * 1000:.1f} m)")
print("\n".join(result.tle_lines))
```

## Installation

TLE Tailor supports **CPython 3.12–3.14** and bundles `gmatpy` (GMAT R2026a headless core) as a regular dependency. Currently tested and qualified on **Linux x86_64** (with published `gmatpy` wheels also available for Linux ARM64 and macOS).

```bash
# Using uv in a checkout
uv sync

# Using pip from source or a built wheel
pip install --only-binary=gmatpy .

# Optional extras: jax (autodiff), spacetrack (catalog lookup), plots (matplotlib), all
pip install --only-binary=gmatpy '.[all]'
```

See [Installation & platform support](docs/installation.md) for details, optional extras, and Jupyter notebook setup.

## Why both Finite Differences and JAX?

Differential correction usually computes the Jacobian by perturbing each element slightly and re-running SGP4 (finite differences). That already works well and converges in tens of milliseconds on a single orbit. We also ship a JAX implementation of near-Earth SGP4 (`sgp4_jax`) that computes analytical Jacobians with forward-mode automatic differentiation (`jax.jacfwd`).

Because JAX compiles XLA kernels on first use, a fresh process pays an upfront compile cost unless you reuse a persistent disk cache (`tle_tailor.warmup_jax()` drops cold startup by ~3× and excels in batch jobs fitting many arcs in one worker). Meanwhile, for orbits outside `sgp4_jax`'s near-Earth domain — deep-space (`period >= 225 min`), low perigee (`< 220 km`), circular (`e <= 1e-4`), or equatorial — `fit_tle(..., method="jax")` automatically warns and falls back to central finite differences so deep-space or GPS/MEO targets never diverge silently. See [Performance benchmarks](docs/performance.md) for measured cold and warm numbers.

## Documentation

Full documentation lives at **[tle-tailor.readthedocs.io](https://tle-tailor.readthedocs.io/)** and locally under `docs/`:

- **Get started:** [Quickstart](QUICKSTART.md) · [Installation](docs/installation.md)
- **User guides:** [Deployment predictions](docs/deployment.md) · [Supplied ephemerides](docs/ephemerides.md) · [Accuracy & limitations](docs/accuracy.md) · [Space-Track](docs/spacetrack.md) · [Scripts & notebooks](docs/workflows.md)
- **Walkthroughs:** [Deployment prediction](docs/walkthrough-deployment.md) · [GPS ephemeris](docs/walkthrough-gps.md) · [NovAtel EDIE logs](docs/walkthrough-edie.md)
- **Reference:** [Python API](docs/api.md) · [CLI reference](docs/cli.md) · [Propagators & frames](docs/propagators.md) · [Bundled GMAT (`gmatpy`)](docs/gmatpy.md) · [External GMAT](docs/local_gmat.md) · [SGP4-XP (Type 4)](docs/sgp4-xp.md) · [Theory & internals](docs/theory.md) · [Mathematical specification](docs/math-spec.md)
- **Validation & project:** [Validation results](docs/validation-results.md) · [Performance benchmarks](docs/performance.md) · [Release notes](docs/release-notes.md)

## Attribution & License

TLE Tailor builds directly on David Vallado and Paul Crawford's [SGP4 Orbit Determination (AIAA 2008-6770)](https://celestrak.org/publications/AIAA/2008-6770/AIAA-2008-6770.pdf) and Brandon Rhodes's `python-sgp4` library. Licensed under the MIT License; see [LICENSE](LICENSE), [NOTICE](NOTICE), and [Licensing & notices](docs/redistribution.md).
