"""Unit and native frame-bridge tests for Modified ITC (MEME) ephemerides."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import importlib.util
import sys
from types import MappingProxyType, SimpleNamespace

from astropy.utils import iers
import numpy as np
import pytest

import tle_tailor
from tle_tailor.propagation import (
    Ephemeris,
    ModifiedItcEphemeris,
    load_modified_itc,
    propagate_gmatpy,
    read_modified_itc,
)
from tle_tailor.propagation.modified_itc import parse_modified_itc_timestamp


def _format_itc_timestamp(dt: datetime) -> str:
    utc = dt.astimezone(timezone.utc)
    doy = utc.timetuple().tm_yday
    sec_frac = utc.second + utc.microsecond / 1_000_000.0
    return f"{utc.year:04d}{doy:03d}{utc.hour:02d}{utc.minute:02d}{sec_frac:06.3f}"


def _write_itc_file(path, records, *, header=None, covariances=None):
    lines = list(
        header
        or [
            "created:2026-12-01 06:24:44 UTC",
            "ephemeris_start:2026-12-01 06:02:42 UTC ephemeris_stop:2026-12-01 06:11:42 UTC step_size:60",
            "ephemeris_source:blend",
            "UVW",
        ]
    )
    for idx, (ts_token, state) in enumerate(records):
        vals = " ".join(f"{float(v):.17g}" for v in state)
        lines.append(f"{ts_token} {vals}")
        if covariances is not None and covariances[idx] is not None:
            lower = covariances[idx]
            lines.append(" ".join(f"{v:.12e}" for v in lower[:7]))
            lines.append(" ".join(f"{v:.12e}" for v in lower[7:14]))
            lines.append(" ".join(f"{v:.12e}" for v in lower[14:21]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _circular_orbit_records(epoch: datetime, count: int, step_s: float = 60.0, a_km: float = 6878.137):
    mu = 398600.4418
    v = np.sqrt(mu / a_km)
    n = v / a_km
    records = []
    for k in range(count):
        dt = epoch + timedelta(seconds=k * step_s)
        ang = n * (k * step_s)
        state = np.array(
            [
                a_km * np.cos(ang),
                a_km * np.sin(ang) * np.cos(np.radians(53.0)),
                a_km * np.sin(ang) * np.sin(np.radians(53.0)),
                -v * np.sin(ang),
                v * np.cos(ang) * np.cos(np.radians(53.0)),
                v * np.cos(ang) * np.sin(np.radians(53.0)),
            ],
            dtype=float,
        )
        records.append((_format_itc_timestamp(dt), state))
    return records


def test_parse_modified_itc_timestamp():
    assert parse_modified_itc_timestamp("2024366235959.500") == datetime(
        2024, 12, 31, 23, 59, 59, 500000, tzinfo=timezone.utc
    )
    assert parse_modified_itc_timestamp("2026001000059.9999999") == datetime(
        2026, 1, 1, 0, 1, 0, 0, tzinfo=timezone.utc
    )

    with pytest.raises(ValueError, match="day of year"):
        parse_modified_itc_timestamp("2026366000000.000")
    with pytest.raises(ValueError, match="leap second"):
        parse_modified_itc_timestamp("2016366235960.000")
    with pytest.raises(ValueError, match="Invalid"):
        parse_modified_itc_timestamp("2026-01-01T00:00:00Z")


def test_load_and_read_modified_itc_teme_and_covariance_offline(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gmatpy", None)
    epoch = datetime(2026, 12, 1, 6, 2, 42, tzinfo=timezone.utc)
    records = _circular_orbit_records(epoch, 18, step_s=60.0)
    cov_21 = [float(i + 1) * 1e-6 for i in range(21)]
    path = _write_itc_file(tmp_path / "starlink_teme.txt", records, covariances=[cov_21] * len(records))

    eph = load_modified_itc(path, frame="TEME")
    assert isinstance(eph, Ephemeris)
    assert eph.backend == "modified-itc"
    assert eph.frame == "TEME"
    assert len(eph.timestamps) == 18
    assert eph.states.shape == (18, 2, 3)

    # Fit directly against the loaded Ephemeris and verify ModifiedItcEphemeris wrapper too.
    fit_eph = tle_tailor.fit_tle(eph, method="fd", fixed_bstar=0.0)
    assert fit_eph.converged
    assert fit_eph.exported_position_rms_km < 10.0

    full = read_modified_itc(
        path,
        frame="TEME",
        stride=2,
        start=epoch + timedelta(seconds=60),
        stop="2026-12-01T06:19:42Z",
        include_covariance=True,
    )
    assert isinstance(full, ModifiedItcEphemeris)
    assert full.source_frame == "TEME"
    assert full.covariance_frame == "UVW"
    assert isinstance(full.metadata, MappingProxyType)
    assert full.metadata["created"] == "2026-12-01 06:24:44 UTC"
    assert full.metadata["ephemeris_start"] == "2026-12-01 06:02:42 UTC"
    assert full.metadata["ephemeris_stop"] == "2026-12-01 06:11:42 UTC"
    assert full.metadata["step_size"] == "60"
    assert full.metadata["ephemeris_source"] == "blend"
    assert len(full.timestamps) == 9
    assert full.timestamps[0] == epoch + timedelta(seconds=60)
    assert full.timestamps[-1] == epoch + timedelta(seconds=17 * 60)
    assert full.covariance.shape == (9, 6, 6)
    assert not full.covariance.flags.writeable
    np.testing.assert_array_equal(full.covariance[0], full.covariance[0].T)
    assert full.covariance[0, 5, 2] == pytest.approx(cov_21[17])

    fit_wrapper = tle_tailor.fit_tle(full, method="fd", fixed_bstar=0.0)
    assert fit_wrapper.converged


def test_modified_itc_meme_and_itrs_frame_bridges_preserve_iers(tmp_path, monkeypatch):
    epoch = datetime(2026, 12, 1, 6, 2, 42, tzinfo=timezone.utc)
    records = _circular_orbit_records(epoch, 4, step_s=60.0)
    path = _write_itc_file(tmp_path / "meme.txt", records)

    # Without gmatpy, ITRS and EarthICRF work via offline Astropy and preserve global IERS flags.
    monkeypatch.setitem(sys.modules, "gmatpy", None)
    before_auto = iers.conf.auto_download
    icrf_eph = load_modified_itc(path, frame="EarthICRF")
    itrs_eph = load_modified_itc(path, frame="ITRS")
    assert iers.conf.auto_download == before_auto
    assert icrf_eph.states.shape == (4, 2, 3)
    assert np.linalg.norm(itrs_eph.states[0, 1] - icrf_eph.states[0, 1]) > 0.1
    one = load_modified_itc(path, frame="ITRS", stride=10)
    assert one.states.shape == (1, 2, 3)

    # MEME routes through EarthMJ2000Eq -> EarthICRF before GCRS -> TEME.
    calls = []
    fake_gmat = SimpleNamespace(
        propagate=lambda *a, **kw: [],
        transform_state=lambda state, dt, *, from_frame, to_frame: (
            calls.append((tuple(state), dt, from_frame, to_frame)) or tuple(state)
        ),
    )
    monkeypatch.setitem(sys.modules, "gmatpy", fake_gmat)
    meme = read_modified_itc(path, frame="MEME")
    assert meme.source_frame == "EarthMJ2000Eq"
    assert len(calls) == 4
    assert all(f == "EarthMJ2000Eq" and t == "EarthICRF" for _, _, f, t in calls)
    np.testing.assert_allclose(meme.states, icrf_eph.states, rtol=0, atol=1e-12)
    assert iers.conf.auto_download == before_auto


def test_modified_itc_rejects_malformed_inputs(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "gmatpy", None)
    epoch = datetime(2026, 12, 1, 6, 2, 42, tzinfo=timezone.utc)
    records = _circular_orbit_records(epoch, 4, step_s=60.0)
    base_path = _write_itc_file(tmp_path / "valid.txt", records)

    for bad_frame in ("ECI", "ECEF", "J2000", ""):
        with pytest.raises(ValueError, match="frame"):
            load_modified_itc(base_path, frame=bad_frame)

    with pytest.raises(ValueError, match="stride"):
        load_modified_itc(base_path, frame="TEME", stride=0)
    with pytest.raises(ValueError, match="stride"):
        load_modified_itc(base_path, frame="TEME", stride=True)
    with pytest.raises(ValueError, match="start"):
        load_modified_itc(base_path, frame="TEME", start=epoch + timedelta(seconds=120), stop=epoch)
    with pytest.raises(ValueError, match="remain"):
        load_modified_itc(base_path, frame="TEME", start=epoch + timedelta(days=1))
    with pytest.raises(ValueError, match="covariance"):
        read_modified_itc(base_path, frame="TEME", include_covariance=True)

    # Non-monotonic / duplicate timestamps
    dup_path = _write_itc_file(tmp_path / "dup.txt", [records[0], records[0]])
    with pytest.raises(ValueError, match="strictly increasing"):
        load_modified_itc(dup_path, frame="TEME")

    # Non-finite coordinates
    bad_vec = records[1][1].copy()
    bad_vec[2] = np.nan
    nan_path = _write_itc_file(tmp_path / "nan.txt", [records[0], (records[1][0], bad_vec)])
    with pytest.raises(ValueError, match="finite"):
        load_modified_itc(nan_path, frame="TEME")

    # Truncated covariance (14 entries instead of 21)
    trunc_path = tmp_path / "trunc_cov.txt"
    trunc_path.write_text(
        "UVW\n"
        f"{records[0][0]} " + " ".join(f"{v:.12g}" for v in records[0][1]) + "\n"
        + " ".join("1.0" for _ in range(14)) + "\n"
        f"{records[1][0]} " + " ".join(f"{v:.12g}" for v in records[1][1]) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="21"):
        load_modified_itc(trunc_path, frame="TEME")

    # Leap-second crossing between timestamps
    leap_records = [
        ("2016366235959.000", records[0][1]),
        ("2017001000001.000", records[1][1]),
    ]
    leap_path = _write_itc_file(tmp_path / "leap.txt", leap_records)
    with pytest.raises(ValueError, match="leap second"):
        load_modified_itc(leap_path, frame="TEME")


@pytest.mark.gmatpy
def test_native_modified_itc_meme_matches_gmatpy_and_fits_tle(tmp_path):
    if importlib.util.find_spec("gmatpy") is None:
        pytest.fail("mandatory gmatpy==0.2.1 dependency is not installed")
    import gmatpy

    epoch = datetime(2024, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    state0 = [6878.137, 0.0, 0.0, 0.0, -0.99, 7.55]
    offsets = np.arange(0.0, 12.0 * 120.0, 120.0)
    raw_samples = gmatpy.propagate(state0, epoch, offsets)

    records = [
        (_format_itc_timestamp(epoch + timedelta(seconds=float(dt_s))), np.asarray(sample.state, dtype=float))
        for dt_s, sample in zip(offsets, raw_samples)
    ]
    itc_path = _write_itc_file(tmp_path / "native_meme.txt", records)

    eph = load_modified_itc(itc_path, frame="MEME")
    _, ref_teme = propagate_gmatpy(state0, epoch, offsets, frame="EarthMJ2000Eq")

    pos_diff = np.max(np.linalg.norm(eph.states[:, 0] - ref_teme[:, 0], axis=1))
    vel_diff = np.max(np.linalg.norm(eph.states[:, 1] - ref_teme[:, 1], axis=1))
    assert pos_diff < 1e-11
    assert vel_diff < 1e-9

    fit = tle_tailor.fit_tle(eph, method="fd", fixed_bstar=1e-4)
    assert fit.converged
    assert fit.exported_position_rms_km < 1.0
