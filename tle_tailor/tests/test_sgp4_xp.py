"""Offline contract tests and native USSF SGP4-XP (Type 4 TLE) fitting tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
import platform

import numpy as np
import pandas as pd
import pytest
from sgp4.api import Satrec

from tle_tailor.fitting import solver
from tle_tailor.propagation import (
    CartesianState,
    Ephemeris,
    Sgp4XpPropagator,
    Sgp4XpSatellite,
    TLEOrbit,
    available_propagators,
    get_propagator,
    propagate,
)
from tle_tailor.propagation import sgp4_xp


TYPE4_90029_L1 = "1 90029U RELEAS14 00 51.38558242  .00000961      0 0  44365-3 4 5319 "
TYPE4_90029_L2 = "2 90029  98.7064 100.2836 0014146 119.4841 240.7749 14.21936187 1011 "

TYPE4_90021_L1 = "1 90021U RELEAS14 00 51.47568104  .00000184      0 0  00000-4 4 814  "
TYPE4_90021_L2 = "2 90021   0.0222 182.4923 0000720  45.6036 131.8822  1.00271328 1199 "

TYPE4_90034_L1 = "1 90034U RELEAS14 00 51.38558242  .00711372  97635-5  13083-2 4 0021 "
TYPE4_90034_L2 = "2 90034  62.8218  97.3466 0233042 119.4400 242.9881 17.67099725 1011 "


@pytest.fixture
def native_xp_lib(monkeypatch):
    """Locate user-configured or local Sgp4Prop_v9.10 IFORT libraries, else skip."""
    default_local = Path(__file__).resolve().parents[2] / ".local" / "astrostds" / "Sgp4Prop_v9.10"
    try:
        resolved = sgp4_xp.resolve_sgp4_xp_lib_path()
        return resolved
    except ImportError:
        if default_local.exists():
            resolved = sgp4_xp.resolve_sgp4_xp_lib_path(default_local)
            monkeypatch.setenv("SGP4_XP_LIB_PATH", str(resolved))
            return resolved
    pytest.skip("SGP4-XP native binaries not configured (set SGP4_XP_LIB_PATH)")


def test_sgp4_xp_propagator_is_lazy_and_rejects_invalid_inputs(monkeypatch):
    for key in ("SGP4_XP_LIB_PATH", "ASTROSTDS_LIB_PATH"):
        monkeypatch.delenv(key, raising=False)
    assert "sgp4-xp" in available_propagators()
    backend = get_propagator("sgp4-xp")
    assert isinstance(backend, Sgp4XpPropagator)

    with pytest.raises(TypeError):
        Sgp4XpPropagator(lib_path=123)
    with pytest.raises(ValueError):
        Sgp4XpPropagator(timeout_s=0.0)

    n1, n2 = sgp4_xp.normalize_tle_lines(TYPE4_90029_L1, TYPE4_90029_L2)
    orbit = TLEOrbit.from_lines(n1, n2)
    assert orbit.ephtype == 4
    empty = propagate(orbit, [], propagator=backend)
    assert empty.backend == "sgp4-xp"
    assert empty.states.shape == (0, 2, 3)

    with pytest.raises(TypeError, match="TLEOrbit"):
        propagate(CartesianState([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0], "2024-01-01T00:00:00Z"), [0.0], propagator=backend)

    with pytest.raises(ValueError, match="ephemeris type 4"):
        propagate(orbit, [0.0], propagator="sgp4")
    with pytest.raises(ValueError, match="ephemeris type 4"):
        orbit.to_cartesian()


def test_resolve_sgp4_xp_lib_path_errors_and_discovery(tmp_path, monkeypatch):
    for key in ("SGP4_XP_LIB_PATH", "ASTROSTDS_LIB_PATH"):
        monkeypatch.delenv(key, raising=False)

    with pytest.raises(ImportError, match="SGP4_XP_LIB_PATH"):
        sgp4_xp.resolve_sgp4_xp_lib_path()

    primary_name = sgp4_xp._PRIMARY_LIB[platform.system()]
    sub = sgp4_xp._candidate_lib_subdirs()[0]
    target_dir = tmp_path / sub
    target_dir.mkdir(parents=True)
    (target_dir / primary_name).write_bytes(b"placeholder")

    if platform.system() == "Linux":
        gfortran_dir = tmp_path / "Sgp4Prop/Lib/Linux/x86/GFORTRAN"
        gfortran_dir.mkdir(parents=True, exist_ok=True)
        (gfortran_dir / primary_name).write_bytes(b"placeholder")

    assert sgp4_xp.resolve_sgp4_xp_lib_path(tmp_path) == target_dir.resolve()
    monkeypatch.setenv("SGP4_XP_LIB_PATH", str(tmp_path))
    assert sgp4_xp.resolve_sgp4_xp_lib_path() == target_dir.resolve()


def test_gfortran_glibc_error_gives_ifort_guidance(tmp_path, monkeypatch):
    gfortran_dir = tmp_path / "Sgp4Prop/Lib/Linux/x86/GFORTRAN"
    gfortran_dir.mkdir(parents=True)

    class FakeProc:
        def __init__(self):
            self.stdin = None
            self.stdout = None
            self.stderr = None

        def poll(self):
            return 1

        def kill(self):
            pass

        def wait(self, timeout=None):
            return 1

    monkeypatch.setattr(sgp4_xp.subprocess, "Popen", lambda *a, **k: FakeProc())
    client = sgp4_xp.Sgp4XpClient(gfortran_dir)
    monkeypatch.setattr(
        client,
        "_read_line_with_timeout",
        lambda proc: (_ for _ in ()).throw(
            RuntimeError("libpthread.so.0: undefined symbol: __libc_siglongjmp, version GLIBC_PRIVATE")
        ),
    )
    with pytest.raises(RuntimeError, match="IFORT"):
        client.info()


def test_normalize_tle_lines_ds50_and_array_helpers():
    assert sgp4_xp.datetime_to_ds50_utc(datetime(1950, 1, 1, 0, 0, 0, tzinfo=timezone.utc)) == 1.0
    assert sgp4_xp.datetime_to_ds50_utc(datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)) == 27029.0
    assert sgp4_xp.datetime_to_ds50_utc(datetime(2016, 12, 31, 12, 0, 0, tzinfo=timezone.utc)) == 24472.5

    dt = datetime(2024, 6, 15, 6, 30, 0, tzinfo=timezone.utc)
    rt = sgp4_xp.ds50_utc_to_datetime(sgp4_xp.datetime_to_ds50_utc(dt))
    assert abs((rt - dt).total_seconds()) < 1e-6

    n1, n2 = sgp4_xp.normalize_tle_lines(TYPE4_90029_L1, TYPE4_90029_L2)
    assert len(n1) == 69 and len(n2) == 69
    assert n1[62] == "4"
    assert sgp4_xp.normalize_tle_lines(n1, n2) == (n1, n2)

    n34_1, n34_2 = sgp4_xp.normalize_tle_lines(TYPE4_90034_L1, TYPE4_90034_L2)
    assert TLEOrbit.from_lines(n34_1, n34_2).ephtype == 4

    with pytest.raises(ValueError, match="checksum"):
        sgp4_xp.normalize_tle_lines(n1[:-1] + str((int(n1[-1]) + 1) % 10), n2)
    with pytest.raises(ValueError, match="newline"):
        sgp4_xp.normalize_tle_lines(n1 + "\n", n2)

    xa, xs = sgp4_xp.build_xp_tle_array(
        (7000.0, 0.001, np.radians(97.5), 0.3, 0.5, 0.7, 0.05, 0.02),
        27029.0,
        satnum=12345,
        intldesg="24001A",
    )
    assert xa[sgp4_xp.XA_TLE_EPHTYPE] == 4.0
    assert xa[sgp4_xp.XA_TLE_BTERM] == 0.05
    assert xa[sgp4_xp.XA_TLE_AGOMGP] == 0.02
    expected_n = np.sqrt(sgp4_xp.MU_EGM96 / (7000.0**3)) * 86400.0 / (2.0 * np.pi)
    assert np.isclose(xa[sgp4_xp.XA_TLE_MNMOTN], expected_n, rtol=1e-14)
    assert xs.startswith("U24001A")


def test_fit_tle_sgp4_xp_validation_and_fake_fit_contract(tmp_path, monkeypatch):
    epoch = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    times = pd.date_range(epoch, periods=10, freq="120s")
    r0 = np.array([7000.0, 0.0, 0.0])
    v_circ = np.sqrt(sgp4_xp.MU_EGM96 / 7000.0)
    states = np.zeros((10, 2, 3), dtype=float)
    for k in range(10):
        ang = k * 120.0 * v_circ / 7000.0
        states[k, 0] = [7000.0 * np.cos(ang), 7000.0 * np.sin(ang), 0.0]
        states[k, 1] = [-v_circ * np.sin(ang), v_circ * np.cos(ang), 0.0]
    eph = Ephemeris(times, states, backend="synthetic", frame="TEME")

    with pytest.raises(ValueError, match="model"):
        solver.fit_tle(eph, model="invalid")
    with pytest.raises(ValueError, match="fixed_bterm"):
        solver.fit_tle(eph, model="sgp4", fixed_bterm=0.02)
    with pytest.raises(ValueError, match="fixed_bstar"):
        solver.fit_tle(eph, model="sgp4-xp", fixed_bstar=1e-4)
    with pytest.raises(ValueError, match="BTerm"):
        solver.fit_tle(eph, model="sgp4-xp", fixed_bterm=150.0)
    with pytest.raises(ValueError, match="AGOM"):
        solver.fit_tle(eph, model="sgp4-xp", initial_agom=-150.0)

    # Point at a valid dummy lib directory so solver reaches JAX fallback checks offline.
    primary_name = sgp4_xp._PRIMARY_LIB[platform.system()]
    lib_dir = tmp_path / "ifort"
    lib_dir.mkdir()
    (lib_dir / primary_name).write_bytes(b"placeholder")

    def fake_two_body_eval(xa_tle):
        a_km = (sgp4_xp.MU_EGM96 / ((xa_tle[sgp4_xp.XA_TLE_MNMOTN] * 2.0 * np.pi / 86400.0) ** 2)) ** (1.0 / 3.0)
        v_km_s = np.sqrt(sgp4_xp.MU_EGM96 / a_km)
        out = np.zeros((10, 2, 3), dtype=float)
        for k in range(10):
            ang = k * 120.0 * v_km_s / a_km
            out[k, 0] = [a_km * np.cos(ang), a_km * np.sin(ang), 0.0]
            out[k, 1] = [-v_km_s * np.sin(ang), v_km_s * np.cos(ang), 0.0]
        return out

    fake_l1 = "1 99999U 1800100  24001.00000000 +.00000000  10000-1  20000-1 4 0999"
    fake_l2 = "2 99999   0.0000   0.0000 0000000   0.0000   0.0000 14.86342100    1"
    fake_norm = sgp4_xp.normalize_tle_lines(fake_l1, fake_l2)

    class FakeClient:
        def propagate_batch(self, trials, offsets_min):
            return [fake_two_body_eval(xa) for xa, _xs in trials]

        def propagate_array_ds50(self, xa_tle, xs_tle, py_times):
            return fake_two_body_eval(xa_tle)

        def propagate_lines(self, l1, l2, py_times):
            return states.copy()

        def export_tle(self, xa_tle, xs_tle):
            return fake_norm, "U,99999,1800100,2024,1,,,,4,999"

    monkeypatch.setattr(sgp4_xp, "get_sgp4_xp_client", lambda *a, **k: FakeClient())
    with pytest.raises(ValueError, match="binary propagator"):
        solver.fit_tle(eph, model="sgp4-xp", method="jax", allow_fd_fallback=False, sgp4_xp_lib_path=lib_dir)

    with pytest.warns(UserWarning, match="central finite differences"):
        res = solver.fit_tle(
            eph,
            model="sgp4-xp",
            method="jax",
            fixed_bterm=0.02,
            fixed_agom=0.01,
            allow_fd_fallback=True,
            sgp4_xp_lib_path=lib_dir,
        )
    assert res.model == "sgp4-xp"
    assert res.effective_method == "fd"
    assert res.fallback_reason is not None
    assert res.fixed_bterm == 0.02 and res.fixed_agom == 0.01
    assert res.elements_coe.shape == (8,)
    assert res.covariance.shape == (6, 6)
    assert isinstance(res.satellite, Sgp4XpSatellite)
    assert res.tle_lines[0][62] == "4"
    assert res.tle_csv is not None


def test_native_sgp4_xp_propagation_and_parse(native_xp_lib):
    client = sgp4_xp.get_sgp4_xp_client(native_xp_lib)
    assert "Sgp4Prop" in client.info()

    n1, n2 = sgp4_xp.normalize_tle_lines(TYPE4_90029_L1, TYPE4_90029_L2)
    orb = TLEOrbit.from_lines(n1, n2)
    assert orb.ephtype == 4

    eph = propagate(orb, [0.0, 1.25, 1.25, 3600.0], propagator="sgp4-xp")
    assert eph.backend == "sgp4-xp"
    assert eph.frame == "TEME"
    assert eph.states.shape == (4, 2, 3)
    np.testing.assert_array_equal(eph.states[1], eph.states[2])

    # Negative-BTERM LEO case 90028 propagates cleanly via SGP4-XP.
    n28_1, n28_2 = sgp4_xp.normalize_tle_lines(
        "1 90028U RELEAS14 00 51.15714066 -.00000031      0 0 -13568-4 4 377  ",
        "2 90028  72.5158 115.6069 0011430 124.7615 235.4297 12.44396488 2428 ",
    )
    eph28 = propagate(TLEOrbit.from_lines(n28_1, n28_2), [0.0, 1800.0], propagator="sgp4-xp")
    assert np.isfinite(eph28.states).all()

    # Deliberate USSF edge/error case 90034 (hyperbolic corrected eccentricity) surfaces clear error.
    n34_1, n34_2 = sgp4_xp.normalize_tle_lines(TYPE4_90034_L1, TYPE4_90034_L2)
    with pytest.raises(RuntimeError, match="hyperbolic"):
        propagate(TLEOrbit.from_lines(n34_1, n34_2), [0.0, 1800.0], propagator="sgp4-xp")


def test_native_sgp4_xp_fit_near_circular_leo_and_fixed_params(native_xp_lib):
    n1, n2 = sgp4_xp.normalize_tle_lines(TYPE4_90029_L1, TYPE4_90029_L2)
    orb = TLEOrbit.from_lines(n1, n2)
    times = np.linspace(0.0, 72.0 * 3600.0, 121)
    eph = propagate(orb, times, propagator="sgp4-xp")

    res = solver.fit_tle(
        eph,
        model="sgp4-xp",
        satnum=90029,
        intldesg="RELEAS14",
        elnum=5319,
        revnum=1011,
        sgp4_xp_lib_path=native_xp_lib,
    )
    assert res.converged
    assert res.model == "sgp4-xp"
    assert res.elements_coe.shape == (8,)
    assert res.covariance.shape == (8, 8)
    assert res.exported_position_rms_km < 1e-3
    assert res.tle_lines[0][62] == "4"
    assert abs(res.elements_coe[6] - 0.00044365) < 1e-5

    reprop = res.satellite.propagate(times)
    np.testing.assert_allclose(reprop.states, propagate(TLEOrbit.from_lines(*res.tle_lines), times, propagator="sgp4-xp").states, rtol=0, atol=1e-12)

    fixed = solver.fit_tle(
        eph,
        model="sgp4-xp",
        fixed_bterm=0.00044365,
        fixed_agom=0.0,
        sgp4_xp_lib_path=native_xp_lib,
    )
    assert fixed.converged
    assert fixed.covariance.shape == (6, 6)
    assert fixed.fixed_bterm == pytest.approx(0.00044365)
    assert fixed.fixed_agom == 0.0
    assert fixed.exported_position_rms_km < 1e-3

    with pytest.warns(UserWarning, match="central finite differences"):
        fallback = solver.fit_tle(
            eph,
            model="sgp4-xp",
            method="jax",
            allow_fd_fallback=True,
            sgp4_xp_lib_path=native_xp_lib,
        )
    assert fallback.effective_method == "fd"
    assert fallback.converged


def test_native_sgp4_xp_geo_handles_inactive_bterm_cleanly(native_xp_lib):
    n1, n2 = sgp4_xp.normalize_tle_lines(TYPE4_90021_L1, TYPE4_90021_L2)
    orb = TLEOrbit.from_lines(n1, n2)
    times = np.linspace(0.0, 72.0 * 3600.0, 73)
    eph = propagate(orb, times, propagator="sgp4-xp")

    res = solver.fit_tle(
        eph,
        model="sgp4-xp",
        satnum=90021,
        intldesg="RELEAS14",
        elnum=814,
        revnum=1199,
        sgp4_xp_lib_path=native_xp_lib,
    )
    assert res.converged
    assert res.exported_position_rms_km < 1e-3
    assert res.elements_coe[6] == 0.0
    assert np.all(np.isfinite(res.covariance))
