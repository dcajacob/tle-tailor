"""Focused unit and regression tests for v2 solver improvements and bug fixes."""
from __future__ import annotations

import importlib
import subprocess
import sys
import tomllib
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.utils import iers
from sgp4.conveniences import jday_datetime, sat_epoch_datetime

from tle_tailor import config, spacetrack_auth
from tle_tailor.core import common, coord_astropy
from tle_tailor.fitting import fixed_bstar, solver, tlefit_equinoctial_eph_fd
from tle_tailor.gmat import tle_from_gmat
from tle_tailor.propagation import Ephemeris

ROOT = Path(__file__).resolve().parents[2]


def _make_sgp4_ephemeris(
    elements_coe,
    *,
    epoch=datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc),
    periods=30,
    step_seconds=120,
):
    jd, jdf = jday_datetime(epoch)
    truth_sat = solver.create_sgp4_sat(elements_coe, jd, jdf)
    times = pd.DatetimeIndex(
        [epoch + timedelta(seconds=step_seconds * k) for k in range(periods)]
    )
    states = []
    for ts in times:
        ts_jd, ts_jdf = jday_datetime(ts.to_pydatetime())
        err, pos, vel = truth_sat.model.sgp4(ts_jd, ts_jdf)
        assert err == 0
        states.append((pos, vel))
    return Ephemeris(times, np.asarray(states, dtype=float), backend="synthetic-sgp4", frame="TEME")


def _assert_epoch_close(sat, expected_dt, jd, jdf):
    assert abs((sat.model.jdsatepoch + sat.model.jdsatepochF) - (jd + jdf)) < 1e-12
    assert abs((sat_epoch_datetime(sat.model) - expected_dt).total_seconds()) < 1e-3


def test_midnight_jdsatepoch_rollover_fixed_across_all_constructors():
    coe = (7000.0, 0.001, 1.7, 0.5, 0.2, 0.3, 1e-4)
    for iso in ("2024-01-01T23:59:59.999999+00:00", "2024-12-31T23:59:59.999999+00:00"):
        dt = datetime.fromisoformat(iso)
        jd, jdf = jday_datetime(dt)
        sat_v2 = solver.create_sgp4_sat(coe, jd, jdf)
        sat_eph_fd = tlefit_equinoctial_eph_fd.create_sgp4_sat(coe, jd, jdf)
        sat_common = common.create_sgp4_sat(coe, sat_v2)
        sat_named = tle_from_gmat.name_sat(sat_v2)
        for sat in (sat_v2, sat_eph_fd, sat_common, sat_named):
            _assert_epoch_close(sat, dt, jd, jdf)

        if importlib.util.find_spec("jax") is not None:
            from tle_tailor.core import common_jax
            from tle_tailor.fitting import tlefit_equinoctial_eph_jax

            _assert_epoch_close(tlefit_equinoctial_eph_jax.create_sgp4_sat(coe, jd, jdf), dt, jd, jdf)
            _assert_epoch_close(common_jax.create_sgp4_sat(coe, sat_v2), dt, jd, jdf)

    dt_year_end = datetime(2024, 12, 31, 23, 59, 59, 999999, tzinfo=timezone.utc)
    samples = _make_sgp4_ephemeris(coe, epoch=dt_year_end, periods=20, step_seconds=120)
    res_v2 = solver.fit_tle(samples, method="fd")
    res_fixed = fixed_bstar.fit_fixed_bstar(
        samples.timestamps, samples.states, bstar=1e-4, epoch_obs=0
    )
    assert res_v2.converged
    assert abs((sat_epoch_datetime(res_v2.satellite.model) - dt_year_end).total_seconds()) < 1e-3
    assert res_fixed.converged
    assert abs((sat_epoch_datetime(res_fixed.satellite.model) - dt_year_end).total_seconds()) < 1e-3


def test_singular_zero_element_orbits_and_zero_floor_fd():
    ce_samples = _make_sgp4_ephemeris((7000.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0), periods=20)
    res_ce = solver.fit_tle(ce_samples, method="fd", initial_bstar=0.0)
    assert res_ce.converged
    assert res_ce.position_rms_km < 1e-3
    assert all(len(line) == 69 for line in res_ce.tle_lines)

    ci_samples = _make_sgp4_ephemeris(
        (7000.0, 0.0, np.radians(51.6), np.radians(30.0), 0.0, 0.5, 0.0), periods=20
    )
    ee_samples = _make_sgp4_ephemeris(
        (7000.0, 0.05, 0.0, 0.0, np.radians(45.0), 0.7, 0.0), periods=20
    )
    assert solver.fit_tle(ci_samples, method="fd", initial_bstar=0.0).converged
    assert solver.fit_tle(ee_samples, method="fd", initial_bstar=0.0).converged

    pytest.importorskip("jax")
    with pytest.warns(UserWarning):
        ci_jax = solver.fit_tle(ci_samples, method="jax", initial_bstar=0.0)
    assert ci_jax.effective_method == "fd"
    assert ci_jax.fallback_reason is not None
    assert ci_jax.converged

    with pytest.warns(UserWarning):
        ee_jax = solver.fit_tle(ee_samples, method="jax", initial_bstar=0.0)
    assert ee_jax.effective_method == "fd"
    assert ee_jax.fallback_reason is not None
    assert ee_jax.converged


def test_fixed_vs_free_bstar():
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), 0.2, 2e-4),
        periods=24,
    )
    fixed = solver.fit_tle(samples, method="fd", fixed_bstar=0.0)
    free = solver.fit_tle(samples, method="fd", initial_bstar=1e-6)
    assert fixed.converged
    assert fixed.fixed_bstar == 0.0
    assert fixed.elements_coe[6] == 0.0
    assert fixed.covariance.shape == (6, 6)
    assert free.converged
    assert free.fixed_bstar is None
    assert free.covariance.shape == (7, 7)


def test_lazy_imports_do_not_load_jax_or_matplotlib():
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, tle_tailor; from tle_tailor.fitting import solver; "
            "assert 'jax' not in sys.modules and 'matplotlib' not in sys.modules",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


@pytest.mark.parametrize("epoch_obs", [0, 10, -1])
def test_near_earth_fd_jax_parity_covariance_and_dynamic_epoch(epoch_obs):
    pytest.importorskip("jax")
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), np.radians(15.0), 1.5e-4),
        periods=30,
    )
    res_fd = solver.fit_tle(samples, method="fd", epoch_obs=epoch_obs)
    res_jax = solver.fit_tle(samples, method="jax", epoch_obs=epoch_obs)
    assert res_fd.converged and res_jax.converged
    assert res_jax.effective_method == "jax"
    assert res_jax.fallback_reason is None
    assert res_fd.position_rms_km < 1e-3
    assert res_jax.position_rms_km < 1e-3
    assert res_jax.epoch == samples.timestamps[epoch_obs % len(samples.timestamps)].to_pydatetime()
    assert np.allclose(res_fd.elements_coe[:6], res_jax.elements_coe[:6], rtol=1e-4, atol=1e-4)
    assert np.isclose(res_fd.covariance[0, 0], res_jax.covariance[0, 0], rtol=1e-2)


def test_jax_domain_guards_for_molniya_and_low_perigee():
    pytest.importorskip("jax")
    molniya = _make_sgp4_ephemeris(
        (26560.0, 0.72, np.radians(63.4), np.radians(40.0), np.radians(270.0), 0.4, 0.0),
        periods=20,
        step_seconds=300,
    )
    low_perigee = _make_sgp4_ephemeris(
        (6570.0, 0.002, np.radians(51.6), np.radians(20.0), np.radians(10.0), 0.3, 0.0),
        periods=20,
        step_seconds=60,
    )
    for label_samples in (molniya, low_perigee):
        with pytest.warns(UserWarning):
            res = solver.fit_tle(label_samples, method="jax", initial_bstar=0.0)
        assert res.effective_method == "fd"
        assert res.fallback_reason
        assert res.converged
        with pytest.raises(ValueError):
            solver.fit_tle(label_samples, method="jax", initial_bstar=0.0, allow_fd_fallback=False)


def test_jacobian_reuse_across_damping_retries_and_marquardt(monkeypatch):
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), 0.2, 1e-4),
        periods=24,
    )
    real_propagate = solver._propagate_offsets
    full_arc_calls = 0

    def fail_first_trial(model, offsets):
        nonlocal full_arc_calls
        if sys._getframe(1).f_code.co_name == "evaluate":
            full_arc_calls += 1
            if full_arc_calls == 2:
                raise solver.FitError("injected trial step failure")
        return real_propagate(model, offsets)

    monkeypatch.setattr(solver, "_propagate_offsets", fail_first_trial)
    res_reuse = solver.fit_tle(samples, method="fd")
    assert res_reuse.converged
    assert res_reuse.jacobian_evaluations == res_reuse.iterations
    assert res_reuse.trial_evaluations > res_reuse.jacobian_evaluations + 1

    monkeypatch.setattr(solver, "_propagate_offsets", real_propagate)
    res_ident = solver.fit_tle(samples, method="fd", regularization="identity")
    assert res_ident.converged
    assert res_ident.position_rms_km < 1e-3

    res_marq = solver.fit_tle(samples, method="fd", regularization="marquardt")
    assert res_marq.converged
    assert res_marq.position_rms_km < 1e-3


def test_limit_dx_preserves_sign_and_caps_steps():
    elements = np.array([7000.0, -1e-4, 0.0, 1.0, -2e-3, 1e-3, -5e-4])
    dx = np.array([100.0, 1.0, -1.0, 50.0, -50.0, 200.0, 0.5])
    limited = solver.limit_dx(elements, dx, iteration=1)
    for orig, upd in zip(dx, limited):
        if orig != 0.0:
            assert np.sign(upd) == np.sign(orig)
    assert np.all(np.abs(limited[1:]) < np.abs(dx[1:]))


def test_custom_tle_metadata_and_validation():
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), 0.2, 1e-4),
        periods=20,
    )
    res = solver.fit_tle(samples, method="fd", satnum=12345, intldesg="24001A")
    assert res.tle_lines[0].startswith("1 12345U 24001A  ")
    assert res.tle_lines[1].startswith("2 12345 ")
    with pytest.raises(ValueError):
        solver.fit_tle(samples, satnum=0)
    with pytest.raises(ValueError):
        solver.fit_tle(samples, satnum=340000)
    with pytest.raises(ValueError):
        solver.fit_tle(samples, intldesg="BAD SPACE")


def test_default_config_toml_and_coord_astropy_offline():
    parsed = tomllib.loads((ROOT / "tle_tailor/data/default_config.toml").read_text(encoding="utf-8"))
    assert parsed["gmat"]["api_path"] == ""
    assert config.gmat_api_path == ""

    prior_auto_download = iers.conf.auto_download
    converted = coord_astropy.ITRF2TEME(
        [datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)],
        np.array([[[7000.0, 0.0, 0.0], [0.0, 7.5, 0.0]]]),
    )
    assert iers.conf.auto_download == prior_auto_download
    pos, vel = converted[0]
    assert np.all(np.isfinite(pos)) and np.all(np.isfinite(vel))
    assert np.linalg.norm(pos) > 6500.0
    assert np.linalg.norm(vel) > 6.0


def test_missing_optional_extras_messages(monkeypatch):
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), 0.2, 1e-4),
        periods=12,
    )
    real_import = solver.importlib.import_module

    def no_jax(name, *args, **kwargs):
        if name == "jax" or name.startswith("jax."):
            raise ImportError("No module named 'jax'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(solver, "_JAX_BATCH_JACOBIAN", None)
    monkeypatch.setattr(solver.importlib, "import_module", no_jax)
    with pytest.raises(ImportError, match=r"tle-tailor\[jax\]"):
        solver.fit_tle(samples, method="jax")

    monkeypatch.setattr(spacetrack_auth, "SpaceTrackClient", None)
    with pytest.raises(ImportError, match=r"tle-tailor\[spacetrack\]"):
        spacetrack_auth._require_spacetrack()

    monkeypatch.setattr(spacetrack_auth, "dotenv_values", None)
    with pytest.raises(spacetrack_auth.SpaceTrackCredentialsError, match=r"tle-tailor\[spacetrack\]"):
        spacetrack_auth._require_dotenv()


def test_near_circular_equatorial_geo_converges_cleanly():
    from sgp4.model import wgs72

    coe = (42165.5, 2e-4, np.radians(0.06), np.radians(50.0), np.radians(30.0), np.radians(15.0), 0.0)
    period_s = 2.0 * np.pi * np.sqrt(coe[0] ** 3 / wgs72.mu)
    samples = _make_sgp4_ephemeris(coe, periods=61, step_seconds=period_s / 60.0)
    res_fd = solver.fit_tle(samples, method="fd")
    assert res_fd.converged
    assert res_fd.exported_position_rms_km * 1000.0 < 10.0
    assert abs(float(res_fd.elements_coe[6])) < 1e-3

    pytest.importorskip("jax")
    with pytest.warns(UserWarning):
        res_jax = solver.fit_tle(samples, method="jax")
    assert res_jax.effective_method == "fd"
    assert res_jax.converged
    assert res_jax.exported_position_rms_km * 1000.0 < 10.0
    assert abs(float(res_jax.elements_coe[6])) < 1e-3


def test_high_drag_molniya_converges_cleanly():
    from sgp4.model import wgs72

    coe = (24340.0, 0.73, np.radians(46.8), np.radians(120.0), np.radians(270.0), 0.4, 0.014)
    period_s = 2.0 * np.pi * np.sqrt(coe[0] ** 3 / wgs72.mu)
    samples = _make_sgp4_ephemeris(coe, periods=61, step_seconds=period_s / 60.0)
    res = solver.fit_tle(samples, method="fd")
    assert res.converged
    assert res.exported_position_rms_km * 1000.0 < 10.0


@pytest.mark.parametrize("n_samples", [20, 65, 140])
def test_jax_chunked_jacobian_handles_arbitrary_sample_counts(n_samples):
    pytest.importorskip("jax")
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), np.radians(120.0), np.radians(40.0), 0.2, 1.5e-4),
        periods=n_samples,
        step_seconds=60,
    )
    res_fd = solver.fit_tle(samples, method="fd")
    res_jax = solver.fit_tle(samples, method="jax")
    assert res_fd.converged and res_jax.converged
    assert res_jax.effective_method == "jax"
    assert np.allclose(res_fd.elements_coe[:6], res_jax.elements_coe[:6], rtol=1e-4, atol=1e-4)
    assert np.isclose(res_fd.covariance[0, 0], res_jax.covariance[0, 0], rtol=1e-2)


def test_warmup_jax_and_persistent_disk_cache(tmp_path):
    import os

    pytest.importorskip("jax")
    cache_dir = tmp_path / "jax_cache"
    custom_cache = tmp_path / "custom_cache"
    custom_xdg = tmp_path / "custom_xdg"
    disabled_xdg = tmp_path / "disabled_xdg"
    jax_disabled_xdg = tmp_path / "jax_disabled_xdg"

    base_env = {
        k: v
        for k, v in os.environ.items()
        if k
        not in (
            "JAX_COMPILATION_CACHE_DIR",
            "JAX_ENABLE_COMPILATION_CACHE",
            "TLE_TAILOR_JAX_CACHE",
            "TLE_TAILOR_JAX_CACHE_DIR",
        )
    }
    warm_env = {**base_env, "TLE_TAILOR_JAX_CACHE_DIR": str(cache_dir)}

    subprocess.run(
        [sys.executable, "-c", "import tle_tailor; elapsed = tle_tailor.warmup_jax(); assert elapsed > 0.0"],
        env=warm_env,
        check=True,
    )
    assert any(cache_dir.rglob("*cache*"))

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "from datetime import datetime, timedelta, timezone\n"
            "import numpy as np, pandas as pd, tle_tailor\n"
            "from sgp4.conveniences import jday_datetime\n"
            "from tle_tailor.fitting import solver\n"
            "from tle_tailor.propagation import Ephemeris\n"
            "epoch = datetime(2024, 6, 1, 12, 0, 0, tzinfo=timezone.utc)\n"
            "sat = solver.create_sgp4_sat((7000.0, 0.008, np.radians(97.7), 1.0, 0.5, 0.2, 1.5e-4), *jday_datetime(epoch))\n"
            "for n in (20, 100):\n"
            "    ts = pd.DatetimeIndex([epoch + timedelta(seconds=60*k) for k in range(n)])\n"
            "    st = np.asarray([sat.model.sgp4(*jday_datetime(t.to_pydatetime()))[1:] for t in ts], float)\n"
            "    r = tle_tailor.fit_tle(Ephemeris(ts, st, backend='syn', frame='TEME'), method='jax')\n"
            "    assert r.converged and r.effective_method == 'jax'\n",
        ],
        env={**warm_env, "JAX_LOG_COMPILES": "1", "JAX_EXPLAIN_CACHE_MISSES": "true"},
        check=True,
        capture_output=True,
        text=True,
    )
    assert "Persistent compilation cache hit for 'jit_chunk_state_fn'" in proc.stderr
    assert proc.stderr.count("Compiling jit(chunk_state_fn)") == 1

    subprocess.run(
        [sys.executable, "-c", f"import tle_tailor; tle_tailor.warmup_jax(cache_dir={str(custom_cache)!r})"],
        env={**base_env, "XDG_CACHE_HOME": str(custom_xdg)},
        check=True,
    )
    assert any(custom_cache.rglob("*cache*"))
    assert not (custom_xdg / "tle-tailor").exists()

    for env_key in ("TLE_TAILOR_JAX_CACHE", "JAX_ENABLE_COMPILATION_CACHE"):
        target_xdg = disabled_xdg if env_key == "TLE_TAILOR_JAX_CACHE" else jax_disabled_xdg
        disabled_env = {**base_env, env_key: "0", "XDG_CACHE_HOME": str(target_xdg)}
        subprocess.run(
            [sys.executable, "-c", "import tle_tailor; tle_tailor.warmup_jax()"],
            env=disabled_env,
            check=True,
        )
        assert not target_xdg.exists()


def test_solver_rejects_out_of_range_tle_epoch_year():
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), 1.0, 0.5, 0.2, 1e-4),
        epoch=datetime(2057, 1, 1, tzinfo=timezone.utc),
        periods=12,
    )
    with pytest.raises(ValueError, match="1957 and 2056"):
        solver.fit_tle(samples, method="fd")


def test_solver_includes_epoch_obs_in_weighted_sigma():
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), 1.0, 0.5, 0.2, 1e-4),
        periods=12,
    )
    states = samples.states.copy()
    states[0, 0, 0] += 10.0  # 10 km error on epoch_obs=0
    perturbed = Ephemeris(samples.timestamps, states, backend="syn", frame="TEME")
    res = solver.fit_tle(perturbed, method="fd", epoch_obs=0)
    assert res.weighted_sigma > 1.0


def test_solver_undamped_lamda_zero_never_accepts_uphill_or_falsely_converges():
    samples = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), 1.0, 0.5, 0.2, 1e-4),
        periods=12,
    )
    rng = np.random.default_rng(42)
    noisy_states = samples.states.copy()
    noisy_states[:, 0] += rng.normal(0.0, 25.0, noisy_states[:, 0].shape)
    noisy = Ephemeris(samples.timestamps, noisy_states, backend="syn", frame="TEME")
    res = solver.fit_tle(noisy, method="fd", lamda=0.0, rms_epsilon=1e-6)
    assert np.all(np.diff(res.sigmas) <= 0.0)
    if res.termination == "undamped step did not improve cost":
        assert not res.converged


def test_jax_falls_back_on_afspc_ops_mode_and_equatorial_inclination():
    pytest.importorskip("jax")
    near_eq = _make_sgp4_ephemeris(
        (7000.0, 0.01, np.radians(0.001), 0.2, 0.3, 0.4, 1e-4),
        periods=12,
    )
    with pytest.warns(UserWarning, match="equatorial inclination"):
        res_eq = solver.fit_tle(near_eq, method="jax")
    assert res_eq.effective_method == "fd"

    normal = _make_sgp4_ephemeris(
        (7000.0, 0.008, np.radians(97.7), 1.0, 0.5, 0.2, 1e-4),
        periods=12,
    )
    with pytest.warns(UserWarning, match="ops_mode"):
        res_a = solver.fit_tle(normal, method="jax", ops_mode="a")
    assert res_a.effective_method == "fd"
    assert res_a.converged


def test_offline_iers_works_past_predictive_age_limit():
    from tle_tailor.examples.scripts import deployment
    from tle_tailor.propagation import CartesianState, get_propagator, propagate

    with iers.conf.set_temp("auto_download", False):
        converted = coord_astropy.ITRF2TEME(
            [datetime(2028, 6, 1, tzinfo=timezone.utc)],
            np.array([[[7000.0, 0.0, 0.0], [0.0, 7.5, 0.0]]]),
        )
        assert np.all(np.isfinite(converted[0]))
        initial = CartesianState([7000.0, 0.0, 0.0, 0.0, 5.3, 5.3], "2028-06-01T00:00:00Z", frame="EarthMJ2000Eq")
        eph = propagate(initial, [0.0, 60.0], propagator=get_propagator("gmatpy"))
        assert eph.states.shape == (2, 2, 3)

    assert deployment.main(["--epoch", "2026-11-30T00:00:00Z", "--duration", "960", "--cadence", "120"]) == 0


def test_fixed_bstar_circular_equatorial_and_naive_timestamps():
    # Circular-equatorial previously crashed with LinAlgError from 0/0 NaN perturbations.
    ce_samples = _make_sgp4_ephemeris((7000.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0), periods=20)
    res_ce = fixed_bstar.fit_fixed_bstar(ce_samples.timestamps, ce_samples.states, bstar=0.0, epoch_obs=0)
    assert np.all(np.isfinite(res_ce.elements))
    assert np.all(np.isfinite(res_ce.covariance))
    assert np.all(np.isfinite(res_ce.sigmas))
    assert abs(res_ce.elements[0] - 7000.0) < 0.05

    # Circular-inclined recovers cleanly with finite covariance.
    ci_samples = _make_sgp4_ephemeris(
        (7000.0, 0.0, np.radians(51.6), 0.5, 0.0, 0.3, 0.0), periods=20
    )
    res_ci = fixed_bstar.fit_fixed_bstar(ci_samples.timestamps, ci_samples.states, bstar=0.0, epoch_obs=0)
    assert res_ci.converged
    assert np.all(np.isfinite(res_ci.covariance))

    naive_times = pd.date_range("2024-06-01", periods=20, freq="120s")
    with pytest.raises(ValueError, match="timezone-aware"):
        fixed_bstar.fit_fixed_bstar(naive_times, ce_samples.states, bstar=0.0)


def test_local_gmat_hardening_empty_path_symlink_venv_and_leap_day(tmp_path, monkeypatch):
    from tle_tailor.propagation import CartesianState, get_propagator, propagate
    from tle_tailor.propagation.local_gmat import _gmat_utc_mjd

    # Exact 86,400 s/day UTCModJulian on leap-second day 2016-12-31.
    assert _gmat_utc_mjd(datetime(2016, 12, 31, 12, 0, 0, tzinfo=timezone.utc)) == "27754"

    # Empty GMAT_API_PATH must never load ./load_gmat.py from CWD.
    (tmp_path / "load_gmat.py").write_text("raise AssertionError('must not execute CWD loader')\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GMAT_API_PATH", raising=False)
    monkeypatch.setattr(config, "gmat_api_path", "")
    backend = get_propagator("gmat")
    with pytest.raises(ImportError, match="No local GMAT API path"):
        propagate(CartesianState([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], "2024-01-01T00:00:00Z"), [0.0], propagator=backend)

    # Virtualenv Python symlinks must not be dereferenced via .resolve().
    venv_bin = tmp_path / "venv" / "bin"
    venv_bin.mkdir(parents=True)
    symlink_python = venv_bin / "python"
    symlink_python.symlink_to(sys.executable)
    api_dir = tmp_path / "api"
    api_dir.mkdir()
    (api_dir / "load_gmat.py").write_text("# loader\n")
    seen_commands = []

    def capture_run(cmd, **kwargs):
        seen_commands.append(cmd)
        raise OSError("stop before execution")

    monkeypatch.setattr(subprocess, "run", capture_run)
    rel_backend = get_propagator("gmat", api_path=api_dir, python_executable="venv/bin/python")
    with pytest.raises(RuntimeError, match="Cannot start local GMAT Python"):
        propagate(CartesianState([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], "2024-01-01T00:00:00Z"), [0.0], propagator=rel_backend)
    assert seen_commands and seen_commands[0][0] == str(symlink_python)


def test_spacetrack_cli_propagation_api_and_cli_forwarding(tmp_path, monkeypatch):
    from tle_tailor import cli
    from tle_tailor.propagation import CartesianState, TLEOrbit

    # Missing [spacetrack] fails before reading/prompting.
    monkeypatch.setattr(spacetrack_auth, "SpaceTrackClient", None)
    monkeypatch.setattr(spacetrack_auth, "_read_credentials", lambda *a, **k: pytest.fail("read before require"))
    with pytest.raises(ImportError, match=r"tle-tailor\[spacetrack\]"):
        spacetrack_auth.get_spacetrack_client(prompt=False)
    with pytest.raises(ImportError, match=r"tle-tailor\[spacetrack\]"):
        spacetrack_auth.prompt_spacetrack_client()

    # Restore reader for direct _read_credentials checks.
    monkeypatch.undo()
    monkeypatch.setenv("SPACETRACK_USER", "   ")
    monkeypatch.setenv("SPACETRACK_PWD", "test-secret")
    env_target = tmp_path / "target.env"
    env_target.write_text("SPACETRACK_USER='file-user'\n")
    env_target.chmod(0o600)
    symlink_env = tmp_path / "symlink.env"
    symlink_env.symlink_to(env_target)
    with pytest.raises(spacetrack_auth.SpaceTrackCredentialsError, match="symbolic link"):
        spacetrack_auth._read_credentials(symlink_env)
    if spacetrack_auth.dotenv_values is not None:
        creds = spacetrack_auth._read_credentials(env_target)
        assert creds.username == "file-user"

    # TLEOrbit.from_lines rejects bad checksums and embedded newlines.
    line1 = "1 25544U 98067A   14020.93268519  .00009878  00000-0  18200-3 0  5082"
    line2 = "2 25544  51.6498 109.4756 0003572  55.9686 274.8005 15.49815350868473"
    with pytest.raises(ValueError, match="checksum"):
        TLEOrbit.from_lines(line1[:-1] + "9", line2)
    with pytest.raises(ValueError, match="newline"):
        TLEOrbit.from_lines(line1 + "\nextra", line2)

    # CartesianState.from_vectors requires 3+3 components.
    with pytest.raises(ValueError, match="three"):
        CartesianState.from_vectors([7000.0, 0.0], [0.0, 0.0, 7.5, 0.0], "2024-01-01T00:00:00Z")

    # CLI leading-dash forwarding preserves '--' and 'option=value' across delegation.
    calls = []
    monkeypatch.setattr(
        cli.importlib,
        "import_module",
        lambda name: type("M", (), {"main": staticmethod(lambda argv: calls.append((name, argv)) or 0)})(),
    )
    assert cli.main([
        "fit-ephemeris", "--frame", "TEME", "--fixed-bstar", "-1e-4",
        "--epoch-obs", "-1", "--output=-out.tle", "--", "-obs.fth",
    ]) == 0
    assert cli.main(["example", "--fixed-bstar", "-1e-4", "--epoch-obs", "-1", "--output=-ex.tle"]) == 0
    assert calls == [
        (
            "tle_tailor.examples.scripts.ephemeris_to_tle",
            ["--frame", "TEME", "--method", "fd", "--fixed-bstar", "-0.0001", "--epoch-obs", "-1", "--output=-out.tle", "--", "-obs.fth"],
        ),
        (
            "tle_tailor.examples.scripts.deployment",
            ["--method", "fd", "--fixed-bstar", "-0.0001", "--epoch-obs", "-1", "--output=-ex.tle"],
        ),
    ]
