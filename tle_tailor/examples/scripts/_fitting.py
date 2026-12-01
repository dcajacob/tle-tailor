"""Shared reporting/export for examples; delegates fitting to the v2 equinoctial solver."""

from pathlib import Path

from .gmat_integration.gmatpy_state_to_tle import state_rms


def fit_samples(
    samples,
    *,
    method="fd",
    output=None,
    fixed_bstar=None,
    epoch_obs=0,
    satnum=99999,
    intldesg="1800100",
):
    """Fit TEME samples with the v2 solver, report reparsed-TLE residuals, and return its lines."""
    from tle_tailor.fitting import solver
    from tle_tailor.propagation import TLEOrbit

    if method not in ("fd", "jax"):
        raise ValueError("method must be fd or jax")
    times, states = samples.as_fitter_inputs()
    if len(times) < 8:
        raise ValueError("at least 8 samples are required")

    result = solver.fit_tle(
        samples,
        method=method,
        fixed_bstar=fixed_bstar,
        epoch_obs=epoch_obs,
        max_iter=35,
        rms_epsilon=0.002,
        satnum=satnum,
        intldesg=intldesg,
    )
    lines = list(result.tle_lines)
    # Report what a tracking partner actually receives, including TLE rounding.
    exported = TLEOrbit.from_lines(*lines)
    position_rms, velocity_rms = state_rms(exported, samples.timestamps, states)

    print(f"Reference trajectory: {samples.backend}; {len(times)} TEME samples (km, km/s)")
    print(f"Fit interval (UTC): {times[0].isoformat()} to {times[-1].isoformat()}")
    details = []
    if result.fallback_reason:
        details.append(f"fallback from {result.method}: {result.fallback_reason}")
    if result.fixed_bstar is not None:
        details.append(f"fixed B*={result.fixed_bstar:g}")
    suffix = f" ({'; '.join(details)})" if details else ""
    print(
        f"SGP4 fit: {result.effective_method}{suffix}; iterations: {result.iterations}/35; "
        f"weighted sigma: {result.weighted_sigma:.6g}"
    )
    if not result.converged:
        print(
            f"Solver did not meet stopping criteria ({result.termination}): "
            "inspect the residuals before using this TLE."
        )
    print(f"Exported TLE fit position RMS: {position_rms * 1000:.6g} m")
    print(f"Exported TLE fit velocity RMS: {velocity_rms * 1000:.6g} m/s")
    print("Fit errors cover this interval only; no future-orbit accuracy is implied.")
    if satnum == 99999 or intldesg == "1800100":
        print("Catalog number and designator are placeholders; coordinate them with your tracking partner.")
    print(lines[0])
    print(lines[1])
    if output is not None:
        # Never overwrite an operator's existing product accidentally.
        destination = Path(output)
        with destination.open("x", encoding="ascii") as stream:
            try:
                stream.write("\n".join(lines) + "\n")
            except BaseException:
                destination.unlink(missing_ok=True)
                raise
        print(f"TLE saved to {output}")
    return lines
