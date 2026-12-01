"""Reader for Modified ITC (SpaceX Starlink ``MEME``) ephemeris text files."""

from __future__ import annotations

import calendar
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import math
from pathlib import Path
import re
from types import MappingProxyType

import numpy as np
import pandas as pd

from .api import Ephemeris, time_grid
from .gmatpy import _load_gmatpy, _offline_iers, _utc_epoch


_VALID_INPUT_FRAMES = ("MEME", "EarthMJ2000Eq", "EarthICRF", "TEME", "ITRS")
_ITC_TS_RE = re.compile(r"^(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(?:\.(\d+))?$")
_HEADER_KEY_RE = re.compile(r"(?:^|\s)([A-Za-z][A-Za-z0-9_]*):(?!//)")
_COV_FRAME_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_TRIL_ROWS, _TRIL_COLS = np.tril_indices(6)


@dataclass(frozen=True)
class ModifiedItcEphemeris:
    """Validated Modified ITC ephemeris with parsed header metadata and optional covariance."""

    ephemeris: Ephemeris
    metadata: Mapping[str, str]
    source_frame: str
    covariance_frame: str | None = None
    covariance: np.ndarray | None = None

    def __post_init__(self):
        if not isinstance(self.ephemeris, Ephemeris):
            raise TypeError("ephemeris must be an Ephemeris")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.covariance is not None:
            cov = np.array(self.covariance, dtype=float, copy=True)
            expected = (len(self.ephemeris.timestamps), 6, 6)
            if cov.shape != expected or not np.isfinite(cov).all():
                raise ValueError(f"covariance must have finite shape {expected}")
            cov.setflags(write=False)
            object.__setattr__(self, "covariance", cov)

    @property
    def timestamps(self):
        """UTC sample timestamps delegated from ``ephemeris`` for direct fitting."""
        return self.ephemeris.timestamps

    @property
    def states(self):
        """Read-only ``(N, 2, 3)`` TEME position/velocity array delegated from ``ephemeris``."""
        return self.ephemeris.states

    @property
    def frame(self) -> str:
        """Canonical output frame (``'TEME'``) delegated from ``ephemeris``."""
        return self.ephemeris.frame

    @property
    def backend(self) -> str:
        """Backend label delegated from ``ephemeris``."""
        return self.ephemeris.backend

    def as_fitter_inputs(self):
        """Return ``(datetimes, states)`` matching :meth:`Ephemeris.as_fitter_inputs`."""
        return self.ephemeris.as_fitter_inputs()

    def to_dataframe(self):
        """Return sample DataFrame matching :meth:`Ephemeris.to_dataframe`."""
        return self.ephemeris.to_dataframe()


def parse_modified_itc_timestamp(token: str) -> datetime:
    """Parse ``YYYYDDDHHMMSS[.fraction]`` as an aware UTC :class:`datetime`."""
    if not isinstance(token, str):
        raise ValueError("Modified ITC timestamp must be a string")
    cleaned = token.strip()
    match = _ITC_TS_RE.fullmatch(cleaned)
    if match is None:
        raise ValueError(f"Invalid Modified ITC timestamp: {token!r}")

    year = int(match.group(1))
    doy = int(match.group(2))
    hour = int(match.group(3))
    minute = int(match.group(4))
    second = int(match.group(5))
    frac_str = match.group(6)

    if year < 1:
        raise ValueError(f"Invalid year in Modified ITC timestamp: {token!r}")
    max_doy = 366 if calendar.isleap(year) else 365
    if not (1 <= doy <= max_doy):
        raise ValueError(f"Invalid day of year in Modified ITC timestamp: {token!r}")
    if not (0 <= hour <= 23) or not (0 <= minute <= 59):
        raise ValueError(f"Invalid hour or minute in Modified ITC timestamp: {token!r}")
    if second == 60:
        raise ValueError("Modified ITC timestamp contains a UTC leap second, which the fitters cannot represent")
    if second > 60:
        raise ValueError(f"Invalid second in Modified ITC timestamp: {token!r}")

    usec = 0
    if frac_str:
        usec = int((Decimal(f"0.{frac_str}") * Decimal(1_000_000)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))

    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=doy - 1,
        hours=hour,
        minutes=minute,
        seconds=second,
        microseconds=usec,
    )


def _canonical_source_frame(frame: str) -> str:
    if not isinstance(frame, str) or frame not in _VALID_INPUT_FRAMES:
        raise ValueError("frame must be 'MEME', 'EarthMJ2000Eq', 'EarthICRF', 'TEME', or 'ITRS'")
    return "EarthMJ2000Eq" if frame == "MEME" else frame


def _parse_header_line(line: str, metadata: dict[str, str], cov_frame: str | None) -> str | None:
    matches = list(_HEADER_KEY_RE.finditer(line))
    if matches:
        for index, match in enumerate(matches):
            val_start = match.end()
            val_end = matches[index + 1].start() if index + 1 < len(matches) else len(line)
            metadata[match.group(1)] = line[val_start:val_end].strip()
        return cov_frame
    stripped = line.strip()
    if _COV_FRAME_RE.fullmatch(stripped):
        return stripped
    return cov_frame


def _unpack_covariance_block(values: list[float]) -> np.ndarray:
    matrix = np.zeros((6, 6), dtype=float)
    matrix[_TRIL_ROWS, _TRIL_COLS] = values
    matrix[_TRIL_COLS, _TRIL_ROWS] = values
    return matrix


def _to_teme_vectorized(states_6: np.ndarray, dts: list[datetime], *, astropy_frame_name: str) -> np.ndarray:
    from astropy import units as u
    from astropy.coordinates import (
        CartesianDifferential,
        CartesianRepresentation,
        GCRS,
        ITRS,
        TEME,
    )
    from astropy.time import Time

    source_cls = GCRS if astropy_frame_name == "GCRS" else ITRS
    with _offline_iers():
        obstimes = Time(dts)
        pos = CartesianRepresentation(
            states_6[:, 0] * u.km,
            states_6[:, 1] * u.km,
            states_6[:, 2] * u.km,
        )
        vel = CartesianDifferential(
            states_6[:, 3] * u.km / u.s,
            states_6[:, 4] * u.km / u.s,
            states_6[:, 5] * u.km / u.s,
        )
        teme = source_cls(pos.with_differentials(vel), obstime=obstimes).transform_to(TEME(obstime=obstimes))
        xyz = teme.cartesian.xyz.to_value(u.km).T
        dxyz = teme.velocity.d_xyz.to_value(u.km / u.s).T
    return np.stack((xyz, dxyz), axis=1)


def _convert_states_to_teme(states_6: np.ndarray, dts: list[datetime], *, source_frame: str) -> np.ndarray:
    if source_frame == "TEME":
        return states_6.reshape(-1, 2, 3)

    if source_frame == "EarthMJ2000Eq":
        gmat = _load_gmatpy()
        icrf = np.empty_like(states_6)
        for index, (row, dt) in enumerate(zip(states_6, dts)):
            icrf[index] = gmat.transform_state(
                row,
                dt,
                from_frame="EarthMJ2000Eq",
                to_frame="EarthICRF",
            )
        teme = _to_teme_vectorized(icrf, dts, astropy_frame_name="GCRS")
    elif source_frame == "EarthICRF":
        teme = _to_teme_vectorized(states_6, dts, astropy_frame_name="GCRS")
    elif source_frame == "ITRS":
        teme = _to_teme_vectorized(states_6, dts, astropy_frame_name="ITRS")
    else:
        raise ValueError(f"Unsupported Modified ITC frame: {source_frame!r}")

    if not np.isfinite(teme).all():
        raise RuntimeError("Modified ITC frame conversion returned a non-finite state")
    return teme


def _parse_itc_text(text: str):
    metadata: dict[str, str] = {}
    cov_frame: str | None = None
    in_body = False

    dts: list[datetime] = []
    states: list[list[float]] = []
    cov_blocks: list[list[float] | None] = []
    pending_cov: list[float] | None = None

    def finalize_pending_cov():
        nonlocal pending_cov
        if pending_cov is None:
            return
        if len(pending_cov) not in (0, 21):
            raise ValueError(f"Expected 21 lower-triangular covariance values per epoch, got {len(pending_cov)}")
        cov_blocks.append(pending_cov if len(pending_cov) == 21 else None)
        pending_cov = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        tokens = line.split()
        is_ts_line = bool(_ITC_TS_RE.fullmatch(tokens[0]))

        if not in_body and not is_ts_line:
            cov_frame = _parse_header_line(line, metadata, cov_frame)
            continue

        in_body = True
        if is_ts_line:
            finalize_pending_cov()
            if len(tokens) != 7:
                raise ValueError(f"Modified ITC state line must contain 7 whitespace-separated tokens: {line!r}")
            dt = parse_modified_itc_timestamp(tokens[0])
            try:
                vec = [float(val) for val in tokens[1:]]
            except ValueError as exc:
                raise ValueError(f"Invalid numeric coordinate in Modified ITC state line: {line!r}") from exc
            if not all(math.isfinite(val) for val in vec):
                raise ValueError("Modified ITC states must be finite km and km/s values")
            if vec[0] * vec[0] + vec[1] * vec[1] + vec[2] * vec[2] == 0.0:
                raise ValueError("Modified ITC position vector must be nonzero")
            if dts and dt <= dts[-1]:
                raise ValueError("Modified ITC timestamps must be strictly increasing and unique")
            dts.append(dt)
            states.append(vec)
            pending_cov = []
        else:
            if pending_cov is None:
                raise ValueError(f"Unexpected covariance data before state line: {line!r}")
            try:
                vals = [float(val) for val in tokens]
            except ValueError as exc:
                raise ValueError(f"Invalid covariance entry in Modified ITC file: {line!r}") from exc
            if not all(math.isfinite(val) for val in vals):
                raise ValueError("Modified ITC covariance entries must be finite")
            pending_cov.extend(vals)
            if len(pending_cov) > 21:
                raise ValueError(f"Expected 21 lower-triangular covariance values per epoch, got {len(pending_cov)}")

    finalize_pending_cov()
    if not dts:
        raise ValueError("Modified ITC file contains no state records")
    return metadata, cov_frame, dts, np.asarray(states, dtype=float), cov_blocks


def read_modified_itc(
    path: str | Path,
    *,
    frame: str = "MEME",
    stride: int = 1,
    start: datetime | str | None = None,
    stop: datetime | str | None = None,
    include_covariance: bool = False,
) -> ModifiedItcEphemeris:
    """Load a Modified ITC ephemeris text file and convert states to TEME."""
    source_frame = _canonical_source_frame(frame)
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")
    if not isinstance(include_covariance, bool):
        raise ValueError("include_covariance must be a boolean")

    start_dt = _utc_epoch(start) if start is not None else None
    stop_dt = _utc_epoch(stop) if stop is not None else None
    if start_dt is not None and stop_dt is not None and start_dt > stop_dt:
        raise ValueError("start must be less than or equal to stop")

    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Modified ITC file does not exist: {file_path}")
    text = file_path.read_text(encoding="utf-8")

    metadata, cov_frame, dts, raw_states, cov_blocks = _parse_itc_text(text)

    selected_indices = [
        idx for idx, dt in enumerate(dts)
        if (start_dt is None or dt >= start_dt) and (stop_dt is None or dt <= stop_dt)
    ][::stride]
    if not selected_indices:
        raise ValueError("No Modified ITC epochs remain after applying start/stop/stride filtering")

    selected_dts = [dts[idx] for idx in selected_indices]
    selected_raw = raw_states[selected_indices]

    offsets_s = [(dt - selected_dts[0]).total_seconds() for dt in selected_dts]
    time_grid(selected_dts[0], offsets_s)

    cov_array: np.ndarray | None = None
    if include_covariance:
        selected_cov_blocks = [cov_blocks[idx] for idx in selected_indices]
        if any(block is None for block in selected_cov_blocks):
            raise ValueError("Modified ITC file does not contain complete lower-triangular covariance blocks")
        cov_array = np.stack([_unpack_covariance_block(block) for block in selected_cov_blocks], axis=0)

    teme_states = _convert_states_to_teme(selected_raw, selected_dts, source_frame=source_frame)
    eph = Ephemeris(pd.DatetimeIndex(selected_dts), teme_states, backend="modified-itc", frame="TEME")
    return ModifiedItcEphemeris(
        ephemeris=eph,
        metadata=metadata,
        source_frame=source_frame,
        covariance_frame=cov_frame,
        covariance=cov_array,
    )


def load_modified_itc(
    path: str | Path,
    *,
    frame: str = "MEME",
    stride: int = 1,
    start: datetime | str | None = None,
    stop: datetime | str | None = None,
) -> Ephemeris:
    """Load a Modified ITC ephemeris text file directly as a TEME :class:`Ephemeris`."""
    return read_modified_itc(
        path,
        frame=frame,
        stride=stride,
        start=start,
        stop=stop,
        include_covariance=False,
    ).ephemeris
