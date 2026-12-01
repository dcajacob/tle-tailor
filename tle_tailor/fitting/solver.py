"""Clean, self-contained equinoctial SGP4 TLE solver (v2).

Improvements over the frozen legacy fitters:
- Lazy batched JAX Jacobian with dynamic epoch and consistent Earth-radius column-0 scaling
- Automatic domain guard and fallback to central finite differences for deep-space / low-perigee / tiny-eccentricity orbits when using JAX
- Non-zero floor perturbations for zero-element finite differences (e = 0, i = 0, B* = 0)
- Jacobian and normal-equation reuse across bounded Levenberg-Marquardt damping retries
- Exact midnight jdsatepoch/jdsatepochF handling and sign-safe step limiting
- Structured TleFitResult dataclass with independent full-precision and reparsed-TLE metrics
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import importlib
import os
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from sgp4.api import SGP4_ERRORS, Satrec, WGS72
from sgp4.conveniences import jday_datetime
from sgp4.exporter import export_tle
from sgp4.ext import rv2coe
from sgp4.model import wgs72
from skyfield.api import EarthSatellite, load


class FitError(RuntimeError):
    """The observations or trial orbit cannot support the SGP4 fit."""


def propagated_state(model, offset):
    error, position, velocity = model.sgp4_tsince(float(offset))
    state = np.asarray((position, velocity), dtype=float)
    if error or not np.isfinite(state).all():
        raise FitError(
            f"SGP4 cannot propagate this orbit at {offset:.3f} min "
            f"(error {error}: {SGP4_ERRORS.get(error, 'nonfinite state')})"
        )
    return state


_TIMESCALE = None
_JAX_BATCH_JACOBIAN = None
_JAX_CHUNK_SIZE = 64
_JAX_CACHE_CONFIGURED = False
_LIMIT_FLOOR = np.array([1e-3, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6], dtype=float)
_MIN_FD_DELTA = np.array([1e-4, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7], dtype=float)
_LIMIT_FLOOR_XP = np.array([1e-3, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-4, 1e-4], dtype=float)
_MIN_FD_DELTA_XP = np.array([1e-4, 1e-7, 1e-7, 1e-7, 1e-7, 1e-7, 1e-5, 1e-5], dtype=float)


def _timescale():
    global _TIMESCALE
    if _TIMESCALE is None:
        _TIMESCALE = load.timescale(builtin=True)
    return _TIMESCALE


def coe2eqn(a, e, i, raan, argp, mean_anomaly):
    """Convert classical orbital elements (km, rad) to equinoctial elements."""
    ke = e * np.cos(raan + argp)
    he = e * np.sin(raan + argp)
    le = (mean_anomaly + argp + raan) % (2.0 * np.pi)
    pe = np.tan(i / 2.0) * np.sin(raan)
    qe = np.tan(i / 2.0) * np.cos(raan)
    return (float(a), float(ke), float(he), float(le), float(pe), float(qe))


def _osculating_eqn_from_state(r, v, *, mu=wgs72.mu):
    """Convert an osculating TEME state to equinoctial elements, handling rv2coe undefined sentinels."""
    p, a, ecc, incl, omega, argp, _nu, mean_anomaly, arglat, truelon, lonper = rv2coe(
        r, v, mu
    )
    if p >= 999999.0 or a >= 999999.0 or ecc >= 999999.0 or incl >= 999999.0:
        raise FitError("the initial osculating orbit is degenerate or non-elliptic")
    if not np.isfinite((a, ecc, incl, mean_anomaly)).all() or a <= 0.0 or not (0.0 <= ecc < 1.0):
        raise FitError("the initial osculating orbit is not a finite elliptic orbit")
    if truelon < 999999.0:
        omega, argp, mean_anomaly = 0.0, 0.0, truelon
    elif arglat < 999999.0:
        argp, mean_anomaly = 0.0, arglat
    elif lonper < 999999.0:
        omega, argp = 0.0, lonper
    if (
        not np.isfinite((omega, argp, mean_anomaly)).all()
        or max(abs(omega), abs(argp), abs(mean_anomaly)) >= 999999.0
    ):
        raise FitError("the initial osculating angles are undefined")
    return coe2eqn(a, ecc, incl, omega, argp, mean_anomaly), float(a)


def eqn2coe(a, ke, he, le, pe, qe):
    """Convert equinoctial elements to classical orbital elements (km, rad)."""
    e = np.sqrt(he**2 + ke**2)
    i = (2.0 * np.arctan2(np.sqrt(pe**2 + qe**2), 1.0)) % (2.0 * np.pi)
    raan = np.arctan2(pe, qe) % (2.0 * np.pi)
    argp = (np.arctan2(he, ke) - np.arctan2(pe, qe)) % (2.0 * np.pi)
    mean_anomaly = (le - np.arctan2(he, ke)) % (2.0 * np.pi)
    return (float(a), float(e), float(i), float(raan), float(argp), float(mean_anomaly))


def _validate_tle_metadata(satnum, classification, intldesg, elnum, revnum, ops_mode):
    if isinstance(satnum, bool) or not isinstance(satnum, int) or not (1 <= satnum <= 339999):
        raise ValueError("satnum must be an integer between 1 and 339999")
    if (
        not isinstance(classification, str)
        or len(classification) != 1
        or not classification.isascii()
        or not classification.isupper()
    ):
        raise ValueError("classification must be a single uppercase ASCII letter")
    if (
        not isinstance(intldesg, str)
        or len(intldesg) > 8
        or not intldesg.isascii()
        or any(ch.isspace() or ord(ch) < 33 or ord(ch) > 126 for ch in intldesg)
    ):
        raise ValueError("intldesg must be 0 to 8 printable non-whitespace ASCII characters")
    if isinstance(elnum, bool) or not isinstance(elnum, int) or not (0 <= elnum <= 9999):
        raise ValueError("elnum must be an integer between 0 and 9999")
    if isinstance(revnum, bool) or not isinstance(revnum, int) or not (0 <= revnum <= 99999):
        raise ValueError("revnum must be an integer between 0 and 99999")
    if ops_mode not in ("i", "a"):
        raise ValueError("ops_mode must be 'i' or 'a'")


def create_sgp4_sat(
    elements_coe,
    jd,
    jdf,
    *,
    ops_mode="i",
    satnum=99999,
    classification="U",
    intldesg="1800100",
    elnum=999,
    revnum=1,
):
    """Build a Skyfield EarthSatellite from classical WGS72 mean elements and exact split JD."""
    _validate_tle_metadata(satnum, classification, intldesg, elnum, revnum, ops_mode)
    values = np.asarray(elements_coe, dtype=float)
    if values.shape != (7,) or not np.isfinite(values).all():
        raise FitError("trial orbital elements must contain seven finite values")
    a, ecc, incl, omega, argp, mean_anomaly, bstar = values
    if a <= 0.0 or not (0.0 <= ecc < 1.0):
        raise FitError("trial orbit must have positive semi-major axis and 0 <= e < 1")
    mean_motion = np.sqrt(wgs72.mu / a**3)
    satrec = Satrec()
    satrec.sgp4init(
        WGS72,
        ops_mode,
        satnum,
        round((float(jd) - 2433281.5) + float(jdf), 8),
        float(bstar),
        0.0,
        0.0,
        float(ecc),
        float(argp),
        float(incl),
        float(mean_anomaly),
        float(mean_motion * 60.0),
        float(omega),
    )
    satrec.classification = classification
    satrec.intldesg = intldesg
    satrec.ephtype = 0
    satrec.elnum = elnum
    satrec.revnum = revnum
    # Restore both whole and fractional JD together to prevent +1-day midnight rollover.
    satrec.jdsatepoch = float(jd)
    satrec.jdsatepochF = float(jdf)
    return EarthSatellite.from_satrec(satrec, _timescale())


def limit_dx(elements, dx, iteration, *, floor=None):
    """Limit relative parameter updates without reversing sign on negative elements."""
    elems = np.asarray(elements, dtype=float)
    limited = np.array(dx, dtype=float, copy=True)
    floor_arr = _LIMIT_FLOOR if floor is None else np.asarray(floor, dtype=float)
    denom = np.maximum(np.abs(elems), floor_arr)
    ratios = np.abs(limited) / denom
    for idx, ratio in enumerate(ratios):
        if ratio > 10.0:
            capped = denom[idx] * np.sign(limited[idx])
            if ratio > 1000.0:
                limited[idx] = 0.1 * capped
            elif iteration > 0 and ratio > 200.0:
                limited[idx] = 0.3 * capped
            elif iteration > 0 and ratio > 100.0:
                limited[idx] = 0.7 * capped
            elif iteration > 0:
                limited[idx] = 0.9 * capped
    return limited


def _configure_jax_cache(jax, *, cache_dir=None):
    global _JAX_CACHE_CONFIGURED
    if cache_dir is not None:
        target = Path(cache_dir).expanduser()
    else:
        if _JAX_CACHE_CONFIGURED:
            return
        disabled = ("0", "false", "off", "no")
        if (
            os.environ.get("TLE_TAILOR_JAX_CACHE", "").strip().lower() in disabled
            or os.environ.get("JAX_ENABLE_COMPILATION_CACHE", "").strip().lower() in disabled
            or getattr(jax.config, "jax_enable_compilation_cache", True) is False
        ):
            _JAX_CACHE_CONFIGURED = True
            return
        if os.environ.get("JAX_COMPILATION_CACHE_DIR") or getattr(
            jax.config, "jax_compilation_cache_dir", None
        ):
            _JAX_CACHE_CONFIGURED = True
            return
        env_dir = os.environ.get("TLE_TAILOR_JAX_CACHE_DIR")
        target = (
            Path(env_dir).expanduser()
            if env_dir
            else Path(os.environ.get("XDG_CACHE_HOME") or (Path.home() / ".cache")) / "tle-tailor" / "jax"
        )
    try:
        target.mkdir(parents=True, exist_ok=True)
    except OSError:
        _JAX_CACHE_CONFIGURED = True
        return
    try:
        jax.config.update("jax_compilation_cache_dir", str(target))
        jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
        jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    except Exception:
        pass
    _JAX_CACHE_CONFIGURED = True


def _require_jax(*, cache_dir=None):
    try:
        jax = importlib.import_module("jax")
        jax.config.update("jax_enable_x64", True)
        _configure_jax_cache(jax, cache_dir=cache_dir)
        jnp = importlib.import_module("jax.numpy")
    except ImportError as exc:
        raise ImportError(
            "JAX fitting requires the optional 'jax' extra. "
            "Install with: pip install 'tle-tailor[jax]' or uv sync --extra jax"
        ) from exc
    return jax, jnp


def _get_jax_jacobian(*, cache_dir=None):
    global _JAX_BATCH_JACOBIAN
    jax, jnp = _require_jax(cache_dir=cache_dir)
    if _JAX_BATCH_JACOBIAN is not None:
        return _JAX_BATCH_JACOBIAN, jnp

    from sgp4.earth_gravity import wgs72 as py_wgs72
    from tle_tailor.propagation.sgp4_jax.model import Satrec as PySatrec
    from tle_tailor.propagation.sgp4_jax.propagation import sgp4 as jax_sgp4
    from tle_tailor.propagation.sgp4_jax.propagation import sgp4init as jax_sgp4init

    def eqn2coe_jax(a, ke, he, le, pe, qe):
        ecc = jnp.sqrt(he**2 + ke**2)
        incl = (2.0 * jnp.arctan2(jnp.sqrt(pe**2 + qe**2), 1.0)) % (2.0 * jnp.pi)
        raan = jnp.arctan2(pe, qe) % (2.0 * jnp.pi)
        argp = (jnp.arctan2(he, ke) - jnp.arctan2(pe, qe)) % (2.0 * jnp.pi)
        mean_anomaly = (le - jnp.arctan2(he, ke)) % (2.0 * jnp.pi)
        return a, ecc, incl, raan, argp, mean_anomaly

    def chunk_state_fn(params_er, epoch_days_1950, offsets_chunk):
        ae_er, ke, he, le, pe, qe, bstar = params_er
        a = ae_er * wgs72.radiusearthkm
        a, ecc, incl, omega, argp, mean_anomaly = eqn2coe_jax(a, ke, he, le, pe, qe)
        satrec = PySatrec()
        jax_sgp4init(
            py_wgs72,
            "i",
            99999,
            epoch_days_1950,
            bstar,
            0.0,
            0.0,
            ecc,
            argp,
            incl,
            mean_anomaly,
            jnp.sqrt(wgs72.mu / a**3) * 60.0,
            omega,
            satrec,
        )

        def one_offset(offset_min):
            position, velocity = jax_sgp4(satrec, offset_min)
            return jnp.array([position[0], position[1], position[2], velocity[0], velocity[1], velocity[2]])

        return jax.vmap(one_offset)(offsets_chunk)

    _JAX_BATCH_JACOBIAN = jax.jit(jax.jacfwd(chunk_state_fn, argnums=0))
    return _JAX_BATCH_JACOBIAN, jnp


def _jax_domain_issue(elements_coe, ops_mode="i"):
    if ops_mode != "i":
        return "sgp4_jax supports improved ('i') ops_mode only; falling back for AFSPC ('a') mode"
    a, ecc, incl = float(elements_coe[0]), float(elements_coe[1]), float(elements_coe[2])
    period_min = 2.0 * np.pi * np.sqrt(a**3 / wgs72.mu) / 60.0
    perigee_alt_km = a * (1.0 - ecc) - wgs72.radiusearthkm
    if period_min >= 225.0:
        return (
            f"sgp4_jax omits deep-space (SDP4) perturbations for period {period_min:.1f} min >= 225 min"
        )
    if perigee_alt_km < 220.0:
        return (
            f"sgp4_jax omits low-perigee drag branches for perigee altitude {perigee_alt_km:.1f} km < 220 km"
        )
    if ecc <= 1e-4:
        return f"sgp4_jax omits the low-eccentricity guard for eccentricity {ecc:.3e} <= 1e-4"
    if incl <= 1e-4 or incl >= np.pi - 1e-4:
        return (
            f"sgp4_jax equinoctial derivatives are singular near equatorial inclination "
            f"({np.degrees(incl):.4f} deg)"
        )
    return None


@dataclass
class TleFitResult:
    """Structured output from the v2 equinoctial TLE solver."""

    satellite: object
    tle_lines: tuple[str, str]
    elements_coe: np.ndarray
    elements_eqn: np.ndarray
    epoch: datetime
    iterations: int
    converged: bool
    termination: str
    method: str
    effective_method: str
    fallback_reason: str | None
    fixed_bstar: float | None
    position_rms_km: float
    velocity_rms_km_s: float
    exported_position_rms_km: float
    exported_velocity_rms_km_s: float
    weighted_sigma: float
    sigmas: list[float]
    steps: list[np.ndarray]
    dampings: list[float]
    covariance: np.ndarray
    jacobian: np.ndarray
    jacobian_evaluations: int
    trial_evaluations: int
    model: str = "sgp4"
    fixed_bterm: float | None = None
    fixed_agom: float | None = None
    tle_csv: str | None = None


def _propagate_offsets(model, offsets):
    return np.asarray([propagated_state(model, offset) for offset in offsets], dtype=float)


def _model_rms(model, times, truth_states):
    predicted = []
    for timestamp in times:
        jd, frac = jday_datetime(timestamp)
        error, position, velocity = model.sgp4(jd, frac)
        if error:
            raise FitError(
                f"SGP4 failed at {timestamp.isoformat()} (error {error}: {SGP4_ERRORS.get(error, error)})"
            )
        predicted.append((position, velocity))
    diff = np.asarray(truth_states, dtype=float) - np.asarray(predicted, dtype=float)
    rms = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=0))
    if not np.all(np.isfinite(rms)):
        raise FitError("SGP4 RMS evaluation returned nonfinite values")
    return float(rms[0]), float(rms[1])


def _compute_fd_jacobian(
    elements,
    nominal_selected,
    selected_offsets,
    model_for,
    scale,
    percent_chg,
    central_diff,
    n_params,
):
    jacobian = np.empty((len(selected_offsets), 6, n_params), dtype=float)
    for col in range(n_params):
        delta = max(abs(float(elements[col])) * percent_chg, float(_MIN_FD_DELTA[col]))
        pert = np.zeros(7, dtype=float)
        pert[col] = 0.5 * delta if central_diff else delta
        try:
            plus = _propagate_offsets(model_for(elements + pert), selected_offsets).reshape(-1, 6)
        except FitError:
            plus = None
        if central_diff:
            try:
                minus = _propagate_offsets(model_for(elements - pert), selected_offsets).reshape(-1, 6)
            except FitError:
                minus = None
        else:
            minus = nominal_selected
        if plus is not None and minus is not None:
            diff = plus - minus
            denom_step = delta
        elif plus is not None:
            diff = plus - nominal_selected
            denom_step = 0.5 * delta if central_diff else delta
        elif minus is not None and central_diff:
            diff = nominal_selected - minus
            denom_step = 0.5 * delta
        else:
            raise FitError(f"Finite difference perturbation failed for parameter column {col}")
        norm_delta = denom_step / wgs72.radiusearthkm if col == 0 else denom_step
        jacobian[:, :, col] = (diff * scale) / norm_delta
    return jacobian


def _compute_jax_jacobian(elements, epoch_days_1950, selected_offsets, scale, n_params):
    jax_fn, jnp = _get_jax_jacobian()
    params_er = np.array(elements, dtype=float, copy=True)
    params_er[0] /= wgs72.radiusearthkm
    offsets_arr = np.asarray(selected_offsets, dtype=np.float64)
    n_obs = len(offsets_arr)
    n_chunks = (n_obs + _JAX_CHUNK_SIZE - 1) // _JAX_CHUNK_SIZE
    padded = np.zeros(n_chunks * _JAX_CHUNK_SIZE, dtype=np.float64)
    padded[:n_obs] = offsets_arr
    params_jnp = jnp.asarray(params_er, dtype=jnp.float64)
    epoch_jnp = jnp.float64(epoch_days_1950)
    parts = []
    for chunk_idx in range(n_chunks):
        start = chunk_idx * _JAX_CHUNK_SIZE
        chunk = jnp.asarray(padded[start : start + _JAX_CHUNK_SIZE], dtype=jnp.float64)
        parts.append(np.asarray(jax_fn(params_jnp, epoch_jnp, chunk), dtype=float))
    raw = np.concatenate(parts, axis=0)[:n_obs]
    return raw[:, :, :n_params] * scale[None, :, None]


def warmup_jax(*, cache_dir=None) -> float:
    """Import JAX, configure optional persistent caching, and pre-compile the Jacobian kernel."""
    t0 = time.perf_counter()
    _, jnp = _require_jax(cache_dir=cache_dir)
    jax_fn, _ = _get_jax_jacobian(cache_dir=cache_dir)
    dummy_params = jnp.asarray(
        [7000.0 / wgs72.radiusearthkm, 1e-3, 1e-3, 0.5, 0.2, 0.3, 1e-4], dtype=jnp.float64
    )
    jax_fn(
        dummy_params,
        jnp.float64(27000.0),
        jnp.zeros(_JAX_CHUNK_SIZE, dtype=jnp.float64),
    ).block_until_ready()
    return float(time.perf_counter() - t0)


def _state_rms(predicted, truth_states):
    diff = np.asarray(truth_states, dtype=float) - np.asarray(predicted, dtype=float)
    rms = np.sqrt(np.mean(np.sum(diff**2, axis=2), axis=0))
    if not np.all(np.isfinite(rms)):
        raise FitError("RMS evaluation returned nonfinite values")
    return float(rms[0]), float(rms[1])


def _fit_tle_sgp4_xp(
    *,
    times,
    obs_states,
    epoch_obs,
    epoch_dt,
    offsets,
    selected,
    selected_offsets,
    variances_arr,
    method,
    central_diff,
    max_iter,
    max_damping_retries,
    lamda,
    regularization,
    rms_epsilon,
    percent_chg,
    dx_limit,
    coe_limit,
    satnum,
    classification,
    intldesg,
    elnum,
    revnum,
    allow_fd_fallback,
    fixed_bterm,
    bterm_val,
    fixed_agom,
    agom_val,
    sgp4_xp_lib_path,
) -> TleFitResult:
    from tle_tailor.propagation.sgp4_xp import (
        MU_EGM96,
        RADIUS_EARTH_EGM96_KM,
        Sgp4XpSatellite,
        build_xp_tle_array,
        datetime_to_ds50_utc,
        get_sgp4_xp_client,
        resolve_sgp4_xp_lib_path,
        tle_checksum,
    )

    lib_dir = resolve_sgp4_xp_lib_path(sgp4_xp_lib_path)
    client = get_sgp4_xp_client(lib_dir)

    epoch_ds50 = datetime_to_ds50_utc(epoch_dt)
    initial_eqn, init_a = _osculating_eqn_from_state(*obs_states[epoch_obs], mu=MU_EGM96)
    if bterm_val is None:
        init_ecc = float(np.hypot(initial_eqn[1], initial_eqn[2]))
        perigee_alt_km = init_a * (1.0 - init_ecc) - RADIUS_EARTH_EGM96_KM
        bterm_val = 0.0 if perigee_alt_km >= 2000.0 else 0.02
    elements = np.asarray((*initial_eqn, float(bterm_val), float(agom_val)), dtype=float)
    free_indices = [0, 1, 2, 3, 4, 5]
    if fixed_bterm is None:
        free_indices.append(6)
    if fixed_agom is None:
        free_indices.append(7)
    free_idx = np.asarray(free_indices, dtype=int)
    n_params = len(free_idx)

    scale = np.repeat([1.0 / RADIUS_EARTH_EGM96_KM, 1.0 / np.sqrt(MU_EGM96 / init_a)], 3)
    inv_std = 1.0 / variances_arr
    weight = inv_std**2
    sqrt_sw = inv_std / scale

    def xa_for(values):
        vals = np.asarray(values, dtype=float)
        if vals.shape != (8,) or not np.isfinite(vals).all() or vals[0] <= 0.0:
            raise FitError("trial semi-major axis must be finite and positive")
        coe = eqn2coe(*vals[:6])
        if not (0.0 <= coe[1] < 1.0):
            raise FitError("trial eccentricity must lie in [0, 1)")
        return build_xp_tle_array(
            (*coe, vals[6], vals[7]),
            epoch_ds50,
            satnum=satnum,
            classification=classification,
            intldesg=intldesg,
            elnum=elnum,
            revnum=revnum,
        )

    def evaluate(values):
        xa_tle, xs_tle = xa_for(values)
        try:
            predicted = client.propagate_batch([(xa_tle, xs_tle)], offsets)[0]
        except RuntimeError as exc:
            raise FitError(str(exc)) from exc
        if predicted is None:
            raise FitError("SGP4-XP cannot propagate trial orbital elements")
        residuals = (obs_states - predicted).reshape(-1, 6)
        cost = float(np.sum((residuals[selected] ** 2) * weight))
        if not np.isfinite(cost):
            raise FitError("trial residuals are nonfinite")
        return predicted, residuals, cost

    predicted, residuals, cost = evaluate(elements)
    effective_method = "fd"
    fallback_reason = None
    if method == "jax":
        issue = "SGP4-XP is a binary propagator and does not support JAX automatic differentiation"
        if not allow_fd_fallback:
            raise ValueError(issue)
        fallback_reason = issue
        warnings.warn(
            f"Falling back to central finite differences: {issue}",
            UserWarning,
            stacklevel=3,
        )

    sigmas = []
    steps = []
    dampings = []
    converged = False
    termination = "iteration limit"
    jacobian_evaluations = 0
    trial_evaluations = 1
    last_jacobian = np.full((6, n_params), np.nan, dtype=float)
    last_A_eq = last_col_scale = last_active = None
    lamda_floor = 1e-12 if regularization == "marquardt" else 1e-3
    current_lamda = float(lamda)
    nu = 2.0

    for iteration in range(max_iter):
        nominal_selected = predicted[selected].reshape(-1, 6)
        batch_trials = []
        meta = []
        deltas = []
        for col, p_idx in enumerate(free_idx):
            delta = max(abs(float(elements[p_idx])) * percent_chg, float(_MIN_FD_DELTA_XP[p_idx]))
            step = 0.5 * delta if central_diff else delta
            deltas.append((delta, step))
            pert = np.zeros(8, dtype=float)
            pert[p_idx] = step
            try:
                batch_trials.append(xa_for(elements + pert))
                meta.append((col, 0))
            except FitError:
                pass
            if central_diff:
                try:
                    batch_trials.append(xa_for(elements - pert))
                    meta.append((col, 1))
                except FitError:
                    pass

        batch_out = (
            client.propagate_batch(batch_trials, selected_offsets) if batch_trials else []
        )
        endpoints: dict[tuple[int, int], np.ndarray] = {}
        for (col, side), res_arr in zip(meta, batch_out):
            if res_arr is not None:
                endpoints[(col, side)] = res_arr.reshape(-1, 6)

        jacobian = np.empty((len(selected_offsets), 6, n_params), dtype=float)
        for col, p_idx in enumerate(free_idx):
            delta, step = deltas[col]
            plus = endpoints.get((col, 0))
            minus = endpoints.get((col, 1)) if central_diff else nominal_selected
            if plus is not None and minus is not None:
                diff = plus - minus
                denom_step = delta
            elif plus is not None:
                diff = plus - nominal_selected
                denom_step = step
            elif minus is not None and central_diff:
                diff = nominal_selected - minus
                denom_step = step
            else:
                raise FitError(f"Finite difference perturbation failed for parameter column {col}")
            norm_delta = denom_step / RADIUS_EARTH_EGM96_KM if p_idx == 0 else denom_step
            jacobian[:, :, col] = (diff * scale) / norm_delta
        jacobian_evaluations += 1

        last_jacobian = jacobian[-1].copy()
        A = (jacobian * sqrt_sw[None, :, None]).reshape(-1, n_params)
        b = (residuals[selected] * inv_std[None, :]).reshape(-1)
        if not np.isfinite(A).all() or not np.isfinite(b).all():
            raise FitError("weighted Jacobian or residuals became nonfinite")
        col_norms = np.linalg.norm(A, axis=0)
        max_norm = max(float(np.max(col_norms)), 1.0)
        active = col_norms > 1e-10 * max_norm
        if regularization == "marquardt":
            col_scale = np.maximum(col_norms, 1e-10 * max_norm)
        else:
            col_scale = np.ones(n_params, dtype=float)
        A_eq = np.zeros_like(A)
        A_eq[:, active] = A[:, active] / col_scale[None, active]
        last_A_eq, last_col_scale, last_active = A_eq, col_scale, active
        sigma_now = float(np.sqrt(cost / (6.0 * len(selected))))

        accepted = None
        for _retry in range(max_damping_retries):
            if current_lamda > 0.0:
                aug_A = np.vstack([A_eq, np.sqrt(current_lamda) * np.eye(n_params, dtype=float)])
                aug_b = np.concatenate([b, np.zeros(n_params, dtype=float)])
            else:
                aug_A, aug_b = A_eq, b
            try:
                step_eq, *_ = np.linalg.lstsq(aug_A, aug_b, rcond=None)
            except np.linalg.LinAlgError:
                trial_cost = np.inf
            else:
                step_eq[~active] = 0.0
                step_reduced = step_eq / col_scale
                step_reduced[~active] = 0.0
                step_reduced[0] *= RADIUS_EARTH_EGM96_KM
                dx = np.zeros(8, dtype=float)
                dx[free_idx] = step_reduced
                if dx_limit:
                    dx = limit_dx(elements, dx, iteration, floor=_LIMIT_FLOOR_XP)
                    if fixed_bterm is not None:
                        dx[6] = 0.0
                    if fixed_agom is not None:
                        dx[7] = 0.0
                trial = elements + dx
                if coe_limit:
                    trial_coe = list(eqn2coe(*trial[:6]))
                    trial_coe[1] = float(np.clip(trial_coe[1], 0.0, 1.0 - 1e-7))
                    trial_bterm = (
                        bterm_val if fixed_bterm is not None else float(np.clip(trial[6], -100.0, 100.0))
                    )
                    trial_agom = (
                        agom_val if fixed_agom is not None else float(np.clip(trial[7], -100.0, 100.0))
                    )
                    trial = np.asarray((*coe2eqn(*trial_coe), trial_bterm, trial_agom), dtype=float)
                actual_dx = trial - elements
                actual_dx[3] = (actual_dx[3] + np.pi) % (2.0 * np.pi) - np.pi
                if fixed_bterm is not None:
                    actual_dx[6] = 0.0
                if fixed_agom is not None:
                    actual_dx[7] = 0.0
                trial_evaluations += 1
                try:
                    trial_pred, trial_res, trial_cost = evaluate(trial)
                except FitError:
                    trial_cost = np.inf
            if np.isfinite(trial_cost) and trial_cost <= cost:
                actual_step_eq = np.zeros(n_params, dtype=float)
                if np.any(active):
                    scaled_dx = actual_dx[free_idx].copy()
                    scaled_dx[0] /= RADIUS_EARTH_EGM96_KM
                    actual_step_eq[active] = scaled_dx[active] * col_scale[active]
                pred_res = b - A_eq @ actual_step_eq
                pred_red = max(cost - float(np.dot(pred_res, pred_res)), 1e-30)
                rho = (cost - trial_cost) / pred_red
                accepted = (trial, trial_pred, trial_res, trial_cost, actual_dx, rho, current_lamda)
                break
            if current_lamda == 0.0:
                break
            current_lamda = max(current_lamda * nu, lamda_floor)
            nu = min(nu * 2.0, 16.0)

        if accepted is None:
            if sigma_now < min(rms_epsilon, 1e-6):
                converged = True
                termination = "numerical floor reached"
            elif current_lamda == 0.0:
                termination = "undamped step did not improve cost"
            else:
                termination = f"no improving trial after {max_damping_retries} damping attempts"
            break

        prev_cost = cost
        elements, predicted, residuals, cost, dx, rho, used_lamda = accepted
        sigma = float(np.sqrt(cost / (6.0 * len(selected))))
        sigmas.append(sigma)
        steps.append(dx.copy())
        dampings.append(float(used_lamda))
        if current_lamda > 0.0:
            if rho >= 0.75:
                current_lamda = max(lamda_floor, current_lamda / 10.0)
            elif rho >= 0.25:
                current_lamda = max(lamda_floor, current_lamda / 3.0)
            else:
                current_lamda = min(current_lamda * 2.0, 1e12)
            nu = 2.0

        rel_cost = max(prev_cost - cost, 0.0) / max(prev_cost, 1e-30)
        rel_step = float(
            np.max(np.abs(dx[free_idx]) / np.maximum(np.abs(elements[free_idx]), _LIMIT_FLOOR_XP[free_idx]))
        )
        step_converged = rel_step < rms_epsilon and sigma < rms_epsilon
        cost_converged = rel_cost < rms_epsilon and (used_lamda <= 1e-2 or rel_step < rms_epsilon)
        if step_converged or cost_converged:
            converged = True
            termination = (
                "weighted RMS and relative step criteria met"
                if step_converged
                else "relative cost change criterion met"
            )
            break

    if not sigmas:
        sigmas.append(float(np.sqrt(cost / (6.0 * len(selected)))))

    covariance = np.zeros((n_params, n_params), dtype=float)
    if last_A_eq is not None and np.any(last_active):
        try:
            _, svals, vt = np.linalg.svd(last_A_eq[:, last_active], full_matrices=False)
            if svals.size > 0 and svals[0] > 0.0:
                keep = svals > 1e-12 * svals[0]
                inv_s2 = np.where(keep, 1.0 / np.where(keep, svals**2, 1.0), 0.0)
                sub = (vt.T * inv_s2) @ vt
                inv_d = 1.0 / last_col_scale[last_active]
                sub = (inv_d[:, None] * sub) * inv_d[None, :]
                idx = np.flatnonzero(last_active)
                covariance[np.ix_(idx, idx)] = sub
        except np.linalg.LinAlgError:
            covariance = np.full((n_params, n_params), np.nan, dtype=float)
    if np.isfinite(covariance).all():
        covariance[0, :] *= RADIUS_EARTH_EGM96_KM
        covariance[:, 0] *= RADIUS_EARTH_EGM96_KM

    final_xa, final_xs = xa_for(elements)
    export_vals = np.array(elements, dtype=float, copy=True)
    if abs(float(export_vals[6])) < 1e-10:
        export_vals[6] = 0.0
    if abs(float(export_vals[7])) < 1e-10:
        export_vals[7] = 0.0
    export_xa, export_xs = xa_for(export_vals)
    tle_lines, tle_csv = client.export_tle(export_xa, export_xs)
    if len(tle_lines) != 2 or any(len(line) != 69 for line in tle_lines) or tle_lines[0][62] != "4":
        raise FitError("exported Type 4 TLE lines did not match standard 69-character format")
    for line in tle_lines:
        if not line[-1].isdigit() or line[-1] != tle_checksum(line[:68]):
            raise FitError("exported Type 4 TLE failed checksum verification")

    py_times = times.to_pydatetime()
    full_pred = client.propagate_array_ds50(final_xa, final_xs, py_times)
    exp_pred = client.propagate_lines(tle_lines[0], tle_lines[1], py_times)
    position_rms_km, velocity_rms_km_s = _state_rms(full_pred, obs_states)
    exported_position_rms_km, exported_velocity_rms_km_s = _state_rms(exp_pred, obs_states)

    elements_coe = np.asarray((*eqn2coe(*elements[:6]), elements[6], elements[7]), dtype=float)
    satellite = Sgp4XpSatellite(
        tle_lines=tle_lines,
        csv_line=tle_csv,
        xa_tle=tuple(float(v) for v in final_xa),
        xs_tle=final_xs,
        epoch=epoch_dt,
        lib_path=lib_dir,
    )

    return TleFitResult(
        satellite=satellite,
        tle_lines=tle_lines,
        elements_coe=elements_coe,
        elements_eqn=elements.copy(),
        epoch=epoch_dt,
        iterations=len(steps),
        converged=converged,
        termination=termination,
        method=method,
        effective_method=effective_method,
        fallback_reason=fallback_reason,
        fixed_bstar=None,
        position_rms_km=position_rms_km,
        velocity_rms_km_s=velocity_rms_km_s,
        exported_position_rms_km=exported_position_rms_km,
        exported_velocity_rms_km_s=exported_velocity_rms_km_s,
        weighted_sigma=float(sigmas[-1]),
        sigmas=sigmas,
        steps=steps,
        dampings=dampings,
        covariance=covariance,
        jacobian=last_jacobian,
        jacobian_evaluations=jacobian_evaluations,
        trial_evaluations=trial_evaluations,
        model="sgp4-xp",
        fixed_bterm=float(fixed_bterm) if fixed_bterm is not None else None,
        fixed_agom=float(fixed_agom) if fixed_agom is not None else None,
        tle_csv=tle_csv,
    )


def fit_tle(
    observations,
    states=None,
    *,
    method="fd",
    model="sgp4",
    fixed_bstar=None,
    initial_bstar=1e-6,
    fixed_bterm=None,
    initial_bterm=None,
    fixed_agom=None,
    initial_agom=0.01,
    sgp4_xp_lib_path=None,
    epoch_obs=0,
    central_diff=True,
    max_iter=35,
    max_damping_retries=20,
    lamda=1e-3,
    regularization="marquardt",
    rms_epsilon=0.002,
    percent_chg=1e-5,
    dx_limit=False,
    coe_limit=True,
    variances=(0.01, 0.01, 0.01, 0.001, 0.001, 0.001),
    satnum=99999,
    classification="U",
    intldesg="1800100",
    elnum=999,
    revnum=1,
    ops_mode="i",
    allow_fd_fallback=True,
    last_obs=None,
    obs_stride=1,
) -> TleFitResult:
    """Fit an SGP4 or SGP4-XP TLE to TEME (km, km/s) observations using equinoctial elements."""
    if method not in ("fd", "jax"):
        raise ValueError("method must be 'fd' or 'jax'")
    if model not in ("sgp4", "sgp4-xp"):
        raise ValueError("model must be 'sgp4' or 'sgp4-xp'")
    if regularization not in ("identity", "marquardt"):
        raise ValueError("regularization must be 'identity' or 'marquardt'")
    if model == "sgp4" and (fixed_bterm is not None or fixed_agom is not None):
        raise ValueError("fixed_bterm and fixed_agom are only supported with model='sgp4-xp'")
    if model == "sgp4-xp" and fixed_bstar is not None:
        raise ValueError("fixed_bstar is not supported with model='sgp4-xp'; use fixed_bterm and fixed_agom")
    if sgp4_xp_lib_path is not None and not isinstance(sgp4_xp_lib_path, (str, os.PathLike)):
        raise TypeError("sgp4_xp_lib_path must be a path or None")
    _validate_tle_metadata(satnum, classification, intldesg, elnum, revnum, ops_mode)

    if states is None:
        if not hasattr(observations, "timestamps") or not hasattr(observations, "states"):
            raise TypeError("observations must be an Ephemeris or (timestamps, states) pair")
        if getattr(observations, "frame", "TEME") != "TEME":
            raise ValueError("Ephemeris observations must be in the TEME frame")
        raw_times = observations.timestamps
        raw_states = observations.states
    else:
        raw_times = observations
        raw_states = states

    if isinstance(obs_stride, bool) or not isinstance(obs_stride, int) or obs_stride < 1:
        raise ValueError("obs_stride must be a positive integer")
    if last_obs is not None and (isinstance(last_obs, bool) or not isinstance(last_obs, int) or last_obs < 1):
        raise ValueError("last_obs must be a positive integer when provided")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if (
        isinstance(max_damping_retries, bool)
        or not isinstance(max_damping_retries, int)
        or max_damping_retries < 1
    ):
        raise ValueError("max_damping_retries must be a positive integer")
    if isinstance(lamda, bool) or not np.isfinite(lamda) or lamda < 0.0:
        raise ValueError("lamda must be finite and nonnegative")
    if isinstance(rms_epsilon, bool) or not np.isfinite(rms_epsilon) or rms_epsilon <= 0.0:
        raise ValueError("rms_epsilon must be finite and positive")
    if isinstance(percent_chg, bool) or not np.isfinite(percent_chg) or percent_chg <= 0.0:
        raise ValueError("percent_chg must be finite and positive")

    times = pd.DatetimeIndex(raw_times)
    if times.tz is None or times.hasnans:
        raise ValueError("observation timestamps must be finite timezone-aware UTC")
    times = times.tz_convert("UTC")[::obs_stride]
    obs_states = np.asarray(raw_states, dtype=float)[::obs_stride]
    if last_obs is not None:
        times = times[:last_obs]
        obs_states = obs_states[:last_obs]

    if (
        len(times) < 8
        or obs_states.shape != (len(times), 2, 3)
        or not np.isfinite(obs_states).all()
        or np.any(np.linalg.norm(obs_states[:, 0], axis=1) == 0.0)
    ):
        raise ValueError("fitting requires at least eight finite TEME six-states with nonzero positions")
    if not times.is_monotonic_increasing:
        raise ValueError("observation timestamps must be finite and nondecreasing")

    if isinstance(epoch_obs, bool) or not isinstance(epoch_obs, int) or not (-len(times) <= epoch_obs < len(times)):
        raise ValueError("epoch_obs must index an available observation")
    epoch_obs %= len(times)

    variances_arr = np.asarray(variances, dtype=float)
    if variances_arr.shape != (6,) or not np.isfinite(variances_arr).all() or np.any(variances_arr <= 0.0):
        raise ValueError("six positive observation standard deviations are required")

    epoch_dt = times[epoch_obs].to_pydatetime()
    if not (1957 <= epoch_dt.year <= 2056):
        raise ValueError("TLE epoch year must be between 1957 and 2056")
    offsets = np.asarray((times - times[epoch_obs]).total_seconds(), dtype=float) / 60.0
    selected = np.arange(len(times))
    selected_offsets = offsets[selected]

    if model == "sgp4-xp":
        bterm_seed = fixed_bterm if fixed_bterm is not None else initial_bterm
        if bterm_seed is not None and (
            isinstance(bterm_seed, bool)
            or not np.isfinite(bterm_seed)
            or not (-100.0 <= float(bterm_seed) <= 100.0)
        ):
            raise ValueError("BTerm seed/fixed value must be finite and in [-100, 100]")
        agom_val = fixed_agom if fixed_agom is not None else initial_agom
        if isinstance(agom_val, bool) or not np.isfinite(agom_val) or not (-100.0 <= float(agom_val) <= 100.0):
            raise ValueError("AGOM seed/fixed value must be finite and in [-100, 100]")
        return _fit_tle_sgp4_xp(
            times=times,
            obs_states=obs_states,
            epoch_obs=epoch_obs,
            epoch_dt=epoch_dt,
            offsets=offsets,
            selected=selected,
            selected_offsets=selected_offsets,
            variances_arr=variances_arr,
            method=method,
            central_diff=central_diff,
            max_iter=max_iter,
            max_damping_retries=max_damping_retries,
            lamda=lamda,
            regularization=regularization,
            rms_epsilon=rms_epsilon,
            percent_chg=percent_chg,
            dx_limit=dx_limit,
            coe_limit=coe_limit,
            satnum=satnum,
            classification=classification,
            intldesg=intldesg,
            elnum=elnum,
            revnum=revnum,
            allow_fd_fallback=allow_fd_fallback,
            fixed_bterm=fixed_bterm,
            bterm_val=float(bterm_seed) if bterm_seed is not None else None,
            fixed_agom=fixed_agom,
            agom_val=float(agom_val),
            sgp4_xp_lib_path=sgp4_xp_lib_path,
        )

    bstar_val = fixed_bstar if fixed_bstar is not None else initial_bstar
    if isinstance(bstar_val, bool) or not np.isfinite(bstar_val) or not (-1.0 <= float(bstar_val) <= 1.0):
        raise ValueError("B* seed/fixed value must be finite and in [-1, 1]")
    bstar_val = float(bstar_val)

    if method == "jax":
        _require_jax()

    initial_eqn, init_a = _osculating_eqn_from_state(*obs_states[epoch_obs])
    elements = np.asarray((*initial_eqn, bstar_val), dtype=float)
    n_params = 6 if fixed_bstar is not None else 7
    scale = np.repeat([1.0 / wgs72.radiusearthkm, 1.0 / np.sqrt(wgs72.mu / init_a)], 3)
    inv_std = 1.0 / variances_arr
    weight = inv_std**2
    sqrt_sw = inv_std / scale
    jd, jdf = jday_datetime(epoch_dt)
    epoch_days_1950 = round((float(jd) - 2433281.5) + float(jdf), 8)

    def model_for(values):
        vals = np.asarray(values, dtype=float)
        if vals.shape != (7,) or not np.isfinite(vals).all() or vals[0] <= 0.0:
            raise FitError("trial semi-major axis must be finite and positive")
        coe = (*eqn2coe(*vals[:6]), vals[6])
        return create_sgp4_sat(
            coe,
            jd,
            jdf,
            ops_mode=ops_mode,
            satnum=satnum,
            classification=classification,
            intldesg=intldesg,
            elnum=elnum,
            revnum=revnum,
        ).model

    def evaluate(values):
        model = model_for(values)
        predicted = _propagate_offsets(model, offsets)
        residuals = (obs_states - predicted).reshape(-1, 6)
        cost = float(np.sum((residuals[selected] ** 2) * weight))
        if not np.isfinite(cost):
            raise FitError("trial residuals are nonfinite")
        return model, predicted, residuals, cost

    model, predicted, residuals, cost = evaluate(elements)
    effective_method = method
    fallback_reason = None

    def check_jax_domain(current_coe):
        nonlocal effective_method, fallback_reason
        if effective_method != "jax":
            return
        issue = _jax_domain_issue(current_coe, ops_mode=ops_mode)
        if issue is not None:
            if not allow_fd_fallback:
                raise ValueError(issue)
            fallback_reason = issue
            effective_method = "fd"
            warnings.warn(
                f"Falling back to central finite differences: {issue}",
                UserWarning,
                stacklevel=3,
            )

    current_coe = np.asarray((*eqn2coe(*elements[:6]), elements[6]), dtype=float)
    check_jax_domain(current_coe)

    sigmas = []
    steps = []
    dampings = []
    converged = False
    termination = "iteration limit"
    jacobian_evaluations = 0
    trial_evaluations = 1
    last_jacobian = np.full((6, n_params), np.nan, dtype=float)
    last_A_eq = last_col_scale = last_active = None
    lamda_floor = 1e-12 if regularization == "marquardt" else 1e-3
    current_lamda = float(lamda)
    nu = 2.0

    for iteration in range(max_iter):
        current_coe = np.asarray((*eqn2coe(*elements[:6]), elements[6]), dtype=float)
        check_jax_domain(current_coe)

        if effective_method == "jax":
            jacobian = _compute_jax_jacobian(
                elements, epoch_days_1950, selected_offsets, scale, n_params
            )
            jacobian_evaluations += 1
            if not np.isfinite(jacobian).all():
                issue = "JAX Jacobian produced nonfinite derivatives"
                if not allow_fd_fallback:
                    raise FitError(issue)
                fallback_reason = issue
                effective_method = "fd"
                warnings.warn(
                    f"Falling back to central finite differences: {issue}",
                    UserWarning,
                    stacklevel=2,
                )
                nominal_selected = predicted[selected].reshape(-1, 6)
                jacobian = _compute_fd_jacobian(
                    elements, nominal_selected, selected_offsets, model_for,
                    scale, percent_chg, central_diff, n_params,
                )
                jacobian_evaluations += 1
        else:
            nominal_selected = predicted[selected].reshape(-1, 6)
            jacobian = _compute_fd_jacobian(
                elements, nominal_selected, selected_offsets, model_for,
                scale, percent_chg, central_diff, n_params,
            )
            jacobian_evaluations += 1

        last_jacobian = jacobian[-1].copy()
        A = (jacobian * sqrt_sw[None, :, None]).reshape(-1, n_params)
        b = (residuals[selected] * inv_std[None, :]).reshape(-1)
        if not np.isfinite(A).all() or not np.isfinite(b).all():
            raise FitError("weighted Jacobian or residuals became nonfinite")
        col_norms = np.linalg.norm(A, axis=0)
        max_norm = max(float(np.max(col_norms)), 1.0)
        active = col_norms > 1e-6 * max_norm
        if regularization == "marquardt":
            col_scale = np.maximum(col_norms, 1e-3 * max_norm)
        else:
            col_scale = np.ones(n_params, dtype=float)
        A_eq = np.zeros_like(A)
        A_eq[:, active] = A[:, active] / col_scale[None, active]
        last_A_eq, last_col_scale, last_active = A_eq, col_scale, active
        sigma_now = float(np.sqrt(cost / (6.0 * len(selected))))

        accepted = None
        for _retry in range(max_damping_retries):
            if current_lamda > 0.0:
                aug_A = np.vstack([A_eq, np.sqrt(current_lamda) * np.eye(n_params, dtype=float)])
                aug_b = np.concatenate([b, np.zeros(n_params, dtype=float)])
            else:
                aug_A, aug_b = A_eq, b
            try:
                step_eq, *_ = np.linalg.lstsq(aug_A, aug_b, rcond=None)
            except np.linalg.LinAlgError:
                step_eq = None
                trial_cost = np.inf
            else:
                step_eq[~active] = 0.0
                step_reduced = step_eq / col_scale
                step_reduced[~active] = 0.0
                step_reduced[0] *= wgs72.radiusearthkm
                dx = np.zeros(7, dtype=float)
                dx[:n_params] = step_reduced
                if dx_limit:
                    dx = limit_dx(elements, dx, iteration)
                    if fixed_bstar is not None:
                        dx[6] = 0.0
                trial = elements + dx
                if coe_limit:
                    trial_coe = list(eqn2coe(*trial[:6]))
                    trial_coe[1] = float(np.clip(trial_coe[1], 0.0, 1.0 - 1e-7))
                    trial_bstar = bstar_val if fixed_bstar is not None else float(np.clip(trial[6], -1.0, 1.0))
                    trial = np.asarray((*coe2eqn(*trial_coe), trial_bstar), dtype=float)
                actual_dx = trial - elements
                actual_dx[3] = (actual_dx[3] + np.pi) % (2.0 * np.pi) - np.pi
                if fixed_bstar is not None:
                    actual_dx[6] = 0.0
                trial_evaluations += 1
                try:
                    trial_model, trial_pred, trial_res, trial_cost = evaluate(trial)
                except FitError:
                    trial_cost = np.inf
            if np.isfinite(trial_cost) and trial_cost <= cost:
                actual_step_eq = np.zeros(n_params, dtype=float)
                if np.any(active):
                    scaled_dx = actual_dx[:n_params].copy()
                    scaled_dx[0] /= wgs72.radiusearthkm
                    actual_step_eq[active] = scaled_dx[active] * col_scale[active]
                pred_res = b - A_eq @ actual_step_eq
                pred_red = max(cost - float(np.dot(pred_res, pred_res)), 1e-30)
                rho = (cost - trial_cost) / pred_red
                accepted = (trial, trial_model, trial_pred, trial_res, trial_cost, actual_dx, rho, current_lamda)
                break
            if current_lamda == 0.0:
                break
            current_lamda = max(current_lamda * nu, lamda_floor)
            nu = min(nu * 2.0, 16.0)

        if accepted is None:
            if sigma_now < min(rms_epsilon, 1e-6):
                converged = True
                termination = "numerical floor reached"
            elif current_lamda == 0.0:
                termination = "undamped step did not improve cost"
            else:
                termination = f"no improving trial after {max_damping_retries} damping attempts"
            break

        prev_cost = cost
        elements, model, predicted, residuals, cost, dx, rho, used_lamda = accepted
        sigma = float(np.sqrt(cost / (6.0 * len(selected))))
        sigmas.append(sigma)
        steps.append(dx.copy())
        dampings.append(float(used_lamda))
        if current_lamda > 0.0:
            if rho >= 0.75:
                current_lamda = max(lamda_floor, current_lamda / 10.0)
            elif rho >= 0.25:
                current_lamda = max(lamda_floor, current_lamda / 3.0)
            else:
                current_lamda = min(current_lamda * 2.0, 1e12)
            nu = 2.0

        rel_cost = max(prev_cost - cost, 0.0) / max(prev_cost, 1e-30)
        rel_step = float(
            np.max(np.abs(dx[:n_params]) / np.maximum(np.abs(elements[:n_params]), _LIMIT_FLOOR[:n_params]))
        )
        step_converged = rel_step < rms_epsilon and sigma < rms_epsilon
        cost_converged = rel_cost < rms_epsilon and (used_lamda <= 1e-2 or rel_step < rms_epsilon)
        if step_converged or cost_converged:
            converged = True
            termination = (
                "weighted RMS and relative step criteria met"
                if step_converged
                else "relative cost change criterion met"
            )
            break

    if not sigmas:
        sigmas.append(float(np.sqrt(cost / (6.0 * len(selected)))))

    covariance = np.zeros((n_params, n_params), dtype=float)
    if last_A_eq is not None and np.any(last_active):
        try:
            _, svals, vt = np.linalg.svd(last_A_eq[:, last_active], full_matrices=False)
            if svals.size > 0 and svals[0] > 0.0:
                keep = svals > 1e-12 * svals[0]
                inv_s2 = np.where(keep, 1.0 / np.where(keep, svals**2, 1.0), 0.0)
                sub = (vt.T * inv_s2) @ vt
                inv_d = 1.0 / last_col_scale[last_active]
                sub = (inv_d[:, None] * sub) * inv_d[None, :]
                idx = np.flatnonzero(last_active)
                covariance[np.ix_(idx, idx)] = sub
        except np.linalg.LinAlgError:
            covariance = np.full((n_params, n_params), np.nan, dtype=float)
    if np.isfinite(covariance).all():
        covariance[0, :] *= wgs72.radiusearthkm
        covariance[:, 0] *= wgs72.radiusearthkm

    elements_coe = np.asarray((*eqn2coe(*elements[:6]), elements[6]), dtype=float)
    satellite = EarthSatellite.from_satrec(model, _timescale())
    export_model = (
        model_for(np.asarray((*elements[:6], 0.0), dtype=float))
        if abs(float(elements[6])) < 1e-10
        else satellite.model
    )
    tle_lines = tuple(export_tle(export_model))
    if len(tle_lines) != 2 or any(len(line) != 69 for line in tle_lines):
        raise FitError("exported TLE lines did not match standard 69-character format")
    for line in tle_lines:
        checksum = sum(int(ch) if ch.isdigit() else int(ch == "-") for ch in line[:-1]) % 10
        if checksum != int(line[-1]):
            raise FitError("exported TLE failed checksum verification")
    reparsed = Satrec.twoline2rv(*tle_lines)

    py_times = times.to_pydatetime()
    position_rms_km, velocity_rms_km_s = _model_rms(satellite.model, py_times, obs_states)
    exported_position_rms_km, exported_velocity_rms_km_s = _model_rms(reparsed, py_times, obs_states)

    return TleFitResult(
        satellite=satellite,
        tle_lines=tle_lines,
        elements_coe=elements_coe,
        elements_eqn=elements.copy(),
        epoch=epoch_dt,
        iterations=len(steps),
        converged=converged,
        termination=termination,
        method=method,
        effective_method=effective_method,
        fallback_reason=fallback_reason,
        fixed_bstar=float(fixed_bstar) if fixed_bstar is not None else None,
        position_rms_km=position_rms_km,
        velocity_rms_km_s=velocity_rms_km_s,
        exported_position_rms_km=exported_position_rms_km,
        exported_velocity_rms_km_s=exported_velocity_rms_km_s,
        weighted_sigma=float(sigmas[-1]),
        sigmas=sigmas,
        steps=steps,
        dampings=dampings,
        covariance=covariance,
        jacobian=last_jacobian,
        jacobian_evaluations=jacobian_evaluations,
        trial_evaluations=trial_evaluations,
    )


__all__ = [
    "FitError",
    "TleFitResult",
    "coe2eqn",
    "create_sgp4_sat",
    "eqn2coe",
    "fit_tle",
    "limit_dx",
    "warmup_jax",
]
