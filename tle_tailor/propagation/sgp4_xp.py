"""Bring-your-own-binaries adapter for USSF Astrodynamics Standards SGP4-XP (Type 4 TLEs)."""

from __future__ import annotations

import atexit
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json
import math
import os
from pathlib import Path
import platform
import select
import subprocess
import sys
import threading

import numpy as np

from .api import CartesianState, Ephemeris, TLEOrbit, time_grid


MU_EGM96 = 398600.4415
RADIUS_EARTH_EGM96_KM = 6378.1363
DS50_UTC_EPOCH = datetime(1949, 12, 31, 0, 0, 0, tzinfo=timezone.utc)

TLETYPE_XP = 4
XA_TLE_SIZE = 64
XA_TLE_SATNUM = 0
XA_TLE_EPOCH = 1
XA_TLE_NDOT = 2
XA_TLE_NDOTDOT = 3
XA_TLE_BSTAR = 4
XA_TLE_EPHTYPE = 5
XA_TLE_INCLI = 20
XA_TLE_NODE = 21
XA_TLE_ECCEN = 22
XA_TLE_OMEGA = 23
XA_TLE_MNANOM = 24
XA_TLE_MNMOTN = 25
XA_TLE_REVNUM = 26
XA_TLE_ELSETNUM = 30
XA_TLE_BTERM = 32
XA_TLE_AGOMGP = 38

_ENV_PATH_VARS = ("SGP4_XP_LIB_PATH", "ASTROSTDS_LIB_PATH")
_PRIMARY_LIB = {
    "Linux": "libsgp4prop.so",
    "Darwin": "libsgp4prop.dylib",
    "Windows": "Sgp4Prop.dll",
}


def datetime_to_ds50_utc(dt: datetime) -> float:
    """Convert a timezone-aware datetime to days since 1949-12-31T00:00:00Z."""
    from .gmatpy import _utc_epoch

    utc_dt = _utc_epoch(dt)
    delta = utc_dt - DS50_UTC_EPOCH
    seconds = (
        Decimal(delta.days) * Decimal(86400)
        + Decimal(delta.seconds)
        + Decimal(delta.microseconds) / Decimal(1_000_000)
    )
    return float(seconds / Decimal(86400))


def ds50_utc_to_datetime(ds50: float) -> datetime:
    """Convert AstroStds ds50UTC (days since 1949-12-31T00:00:00Z) to UTC datetime."""
    if not math.isfinite(ds50):
        raise ValueError("ds50UTC must be finite")
    return DS50_UTC_EPOCH + timedelta(days=float(ds50))


def tle_checksum(line_prefix: str) -> str:
    """Compute modulo-10 TLE checksum over characters 0..67."""
    if len(line_prefix) != 68:
        raise ValueError(f"Expected 68 characters before checksum, got {len(line_prefix)}")
    total = sum(int(ch) if ch.isdigit() else int(ch == "-") for ch in line_prefix)
    return str(total % 10)


def normalize_tle_lines(line1: str, line2: str) -> tuple[str, str]:
    """Validate and normalize two-line elements to 69-character checksummed ASCII strings."""
    if not isinstance(line1, str) or not isinstance(line2, str):
        raise ValueError("TLE must contain matching, complete line 1 and line 2 records")
    if "\n" in line1 or "\r" in line1 or "\n" in line2 or "\r" in line2:
        raise ValueError("TLE lines must be single lines without embedded newlines")
    l1 = line1.rstrip("\r\n")
    l2 = line2.rstrip("\r\n")
    if len(l1) > 69 and not l1[69:].strip():
        l1 = l1[:69]
    if len(l2) > 69 and not l2[69:].strip():
        l2 = l2[:69]
    if len(l1) == 69 and l1[68] == " ":
        l1 = l1[:68]
    if len(l2) == 69 and l2[68] == " ":
        l2 = l2[:68]
    if 63 <= len(l1) < 68:
        l1 = l1.ljust(68)
    if 63 <= len(l2) < 68:
        l2 = l2.ljust(68)
    if (
        len(l1) not in (68, 69)
        or len(l2) not in (68, 69)
        or not l1.startswith("1 ")
        or not l2.startswith("2 ")
        or not l1.isascii()
        or not l2.isascii()
        or l1[2:7] != l2[2:7]
    ):
        raise ValueError("TLE must contain matching 68- or 69-character line 1 and line 2 records")

    out: list[str] = []
    for raw in (l1, l2):
        if len(raw) == 68:
            out.append(raw + tle_checksum(raw))
        else:
            if not raw[-1].isdigit():
                raise ValueError("TLE line checksum is missing or invalid")
            if raw[-1] != tle_checksum(raw[:68]):
                raise ValueError("TLE line checksum verification failed")
            out.append(raw)
    return out[0], out[1]


def build_xp_tle_array(
    elements_coe_xp,
    epoch_ds50: float,
    *,
    satnum: int = 99999,
    classification: str = "U",
    intldesg: str = "1800100",
    elnum: int = 999,
    revnum: int = 1,
) -> tuple[list[float], str]:
    """Pack 8 classical SGP4-XP elements into an AstroStds ``(xa_tle, xs_tle)`` pair.

    ``elements_coe_xp`` is ``(a_km, ecc, incl_rad, raan_rad, argp_rad, mean_anom_rad, bterm, agom)``
    with EGM-96 gravitational parameter mapping ``a_km -> n_rev_day``.
    """
    values = np.asarray(elements_coe_xp, dtype=float)
    if values.shape != (8,) or not np.isfinite(values).all():
        raise ValueError("SGP4-XP elements must contain eight finite values")
    a_km, ecc, incl_rad, raan_rad, argp_rad, mn_anom_rad, bterm, agom = values
    if a_km <= 0.0 or not (0.0 <= ecc < 1.0):
        raise ValueError("trial orbit must have positive semi-major axis and 0 <= e < 1")
    if not math.isfinite(epoch_ds50):
        raise ValueError("epoch_ds50 must be finite")

    mean_motion_rev_day = math.sqrt(MU_EGM96 / (a_km**3)) * 86400.0 / (2.0 * math.pi)
    xa_tle = [0.0] * XA_TLE_SIZE
    xa_tle[XA_TLE_SATNUM] = float(satnum)
    xa_tle[XA_TLE_EPOCH] = float(epoch_ds50)
    xa_tle[XA_TLE_EPHTYPE] = float(TLETYPE_XP)
    xa_tle[XA_TLE_INCLI] = math.degrees(float(incl_rad)) % 360.0
    xa_tle[XA_TLE_NODE] = math.degrees(float(raan_rad)) % 360.0
    xa_tle[XA_TLE_ECCEN] = float(ecc)
    xa_tle[XA_TLE_OMEGA] = math.degrees(float(argp_rad)) % 360.0
    xa_tle[XA_TLE_MNANOM] = math.degrees(float(mn_anom_rad)) % 360.0
    xa_tle[XA_TLE_MNMOTN] = float(mean_motion_rev_day)
    xa_tle[XA_TLE_REVNUM] = float(revnum)
    xa_tle[XA_TLE_ELSETNUM] = float(elnum)
    xa_tle[XA_TLE_BTERM] = float(bterm)
    xa_tle[XA_TLE_AGOMGP] = float(agom)
    xs_tle = f"{classification[0]}{intldesg[:8].ljust(8)}"
    return xa_tle, xs_tle


def _candidate_lib_subdirs() -> tuple[Path, ...]:
    system = platform.system()
    machine = platform.machine().lower()
    is_arm = "arm" in machine or "aarch64" in machine
    if system == "Linux":
        if is_arm:
            return (
                Path("Sgp4Prop/Lib/Linux/ARM64"),
                Path("Sgp4Prop/Lib/Linux/x86/IFORT"),
                Path("Lib/Linux/ARM64"),
                Path("Lib/Linux/x86/IFORT"),
            )
        return (
            Path("Sgp4Prop/Lib/Linux/x86/IFORT"),
            Path("Lib/Linux/x86/IFORT"),
            Path("Linux/x86/IFORT"),
            Path("Sgp4Prop/Lib/Linux/x86/GFORTRAN"),
            Path("Lib/Linux/x86/GFORTRAN"),
        )
    if system == "Darwin":
        if is_arm:
            return (
                Path("Sgp4Prop/Lib/MacOS/ARM"),
                Path("Sgp4Prop/Lib/MacOS/IFORT"),
                Path("Lib/MacOS/ARM"),
                Path("Lib/MacOS/IFORT"),
            )
        return (
            Path("Sgp4Prop/Lib/MacOS/IFORT"),
            Path("Sgp4Prop/Lib/MacOS/GFORTRAN"),
            Path("Lib/MacOS/IFORT"),
        )
    if system == "Windows":
        return (
            Path("Sgp4Prop/Lib/Win64"),
            Path("Sgp4Prop/Lib/Windows"),
            Path("Lib/Win64"),
            Path("Lib/Windows"),
        )
    return ()


def resolve_sgp4_xp_lib_path(lib_path: str | os.PathLike | None = None) -> Path:
    """Resolve and validate a user-provided USSF Astrodynamics Standards library directory."""
    system = platform.system()
    primary = _PRIMARY_LIB.get(system)
    if primary is None:
        raise RuntimeError(f"Unsupported platform for SGP4-XP binaries: {system}")

    raw = lib_path
    source = "lib_path"
    if raw is None:
        for env_key in _ENV_PATH_VARS:
            env_val = os.environ.get(env_key)
            if env_val and env_val.strip():
                raw = env_val.strip()
                source = env_key
                break

    if raw is None or not str(raw).strip():
        raise ImportError(
            "SGP4-XP requires external USSF Astrodynamics Standards libraries obtained separately "
            "from Space-Track.org. Set SGP4_XP_LIB_PATH or pass lib_path to the extracted "
            "Sgp4Prop library directory (for example .../Sgp4Prop/Lib/Linux/x86/IFORT)."
        )

    candidate = Path(raw).expanduser()
    if candidate.is_file():
        candidate = candidate.parent
    resolved = candidate.resolve()

    search_dirs = [resolved]
    for sub in _candidate_lib_subdirs():
        search_dirs.append(resolved / sub)

    for directory in search_dirs:
        if (directory / primary).is_file():
            return directory

    raise ImportError(
        f"Could not find {primary} under {resolved} (from {source}). Point {source} to the "
        "extracted Sgp4Prop root or its compiler-specific library folder such as "
        "Sgp4Prop/Lib/Linux/x86/IFORT."
    )


class Sgp4XpClient:
    """Thread-safe persistent worker subprocess manager for SGP4-XP binaries."""

    def __init__(self, lib_dir: Path, timeout_s: float = 60.0):
        self.lib_dir = Path(lib_dir).resolve()
        self.timeout_s = float(timeout_s)
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._info: str | None = None

    def _worker_env(self) -> dict[str, str]:
        env = dict(os.environ)
        lib_str = str(self.lib_dir)
        system = platform.system()
        if system == "Linux":
            existing = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
        elif system == "Darwin":
            existing = env.get("DYLD_LIBRARY_PATH", "")
            env["DYLD_LIBRARY_PATH"] = f"{lib_str}:{existing}" if existing else lib_str
        elif system == "Windows":
            existing = env.get("PATH", "")
            env["PATH"] = f"{lib_str};{existing}" if existing else lib_str
        return env

    def _read_line_with_timeout(self, proc: subprocess.Popen[str]) -> str:
        assert proc.stdout is not None
        if platform.system() != "Windows":
            ready, _, _ = select.select([proc.stdout], [], [], self.timeout_s)
            if not ready:
                raise RuntimeError(
                    f"SGP4-XP worker timed out after {self.timeout_s:g}s waiting for response"
                )
        line = proc.stdout.readline()
        if not line:
            stderr_tail = ""
            if proc.stderr is not None:
                try:
                    stderr_tail = proc.stderr.read().strip()[-1500:]
                except Exception:
                    pass
            raise RuntimeError(f"SGP4-XP worker exited unexpectedly. {stderr_tail}".strip())
        return line

    def _ensure_started(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            return
        self._proc = None
        worker_script = Path(__file__).with_name("_sgp4_xp_worker.py")
        proc = subprocess.Popen(
            [sys.executable, "-I", str(worker_script), str(self.lib_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self._worker_env(),
        )
        try:
            line = self._read_line_with_timeout(proc)
            handshake = json.loads(line)
        except Exception as exc:
            proc.kill()
            proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            msg = str(exc)
            if "GLIBC_PRIVATE" in msg or ("GFORTRAN" in str(self.lib_dir) and "libpthread" in msg):
                raise RuntimeError(
                    f"Failed to load GFORTRAN libraries from {self.lib_dir}: USSF's bundled "
                    "GFORTRAN libpthread.so.0 conflicts with newer glibc. Point SGP4_XP_LIB_PATH "
                    "or lib_path to the IFORT library directory instead."
                ) from exc
            raise RuntimeError(f"Failed to start SGP4-XP worker for {self.lib_dir}: {msg}") from exc

        if not handshake.get("ok"):
            proc.kill()
            proc.wait()
            for stream in (proc.stdin, proc.stdout, proc.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            raise RuntimeError(
                f"SGP4-XP worker initialization failed: {handshake.get('error', 'unknown error')}"
            )
        self._proc = proc
        self._info = handshake.get("info", "")

    def _request(self, payload: dict) -> dict:
        with self._lock:
            self._ensure_started()
            assert self._proc is not None and self._proc.stdin is not None
            try:
                self._proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                self._proc.stdin.flush()
                raw = self._read_line_with_timeout(self._proc)
            except Exception:
                self._terminate_unlocked()
                # Retry once on transient subprocess death.
                self._ensure_started()
                assert self._proc is not None and self._proc.stdin is not None
                self._proc.stdin.write(json.dumps(payload, allow_nan=False) + "\n")
                self._proc.stdin.flush()
                raw = self._read_line_with_timeout(self._proc)
            reply = json.loads(raw)
            if not reply.get("ok"):
                raise RuntimeError(reply.get("error", "SGP4-XP worker returned an error"))
            return reply

    def _terminate_unlocked(self) -> None:
        if self._proc is not None:
            proc = self._proc
            self._proc = None
            try:
                if proc.stdin and not proc.stdin.closed:
                    proc.stdin.write('{"cmd":"quit"}\n')
                    proc.stdin.flush()
                proc.wait(timeout=2.0)
            except Exception:
                proc.kill()
                proc.wait()
            finally:
                for stream in (proc.stdin, proc.stdout, proc.stderr):
                    if stream is not None:
                        try:
                            stream.close()
                        except OSError:
                            pass

    def close(self) -> None:
        with self._lock:
            self._terminate_unlocked()

    def info(self) -> str:
        if self._info is None:
            return str(self._request({"cmd": "info"})["info"])
        return self._info

    def parse_lines(self, line1: str, line2: str) -> dict:
        l1, l2 = normalize_tle_lines(line1, line2)
        reply = self._request({"cmd": "parse_lines", "line1": l1, "line2": l2})
        n1, n2 = normalize_tle_lines(reply["line1"], reply["line2"])
        reply["line1"] = n1
        reply["line2"] = n2
        return reply

    def propagate_lines(self, line1: str, line2: str, timestamps) -> np.ndarray:
        l1, l2 = normalize_tle_lines(line1, line2)
        ds50_values = [datetime_to_ds50_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts) for ts in timestamps]
        reply = self._request({"cmd": "propagate_lines", "line1": l1, "line2": l2, "ds50_utc": ds50_values})
        arr = np.asarray(reply["states"], dtype=float)
        if arr.shape != (len(ds50_values), 2, 3) or not np.isfinite(arr).all():
            raise RuntimeError("SGP4-XP worker returned invalid propagation states")
        return arr

    def propagate_array_ds50(self, xa_tle, xs_tle: str, timestamps) -> np.ndarray:
        ds50_values = [datetime_to_ds50_utc(ts.to_pydatetime() if hasattr(ts, "to_pydatetime") else ts) for ts in timestamps]
        reply = self._request(
            {
                "cmd": "propagate_array_ds50",
                "xa_tle": [float(v) for v in xa_tle],
                "xs_tle": str(xs_tle),
                "ds50_utc": ds50_values,
            }
        )
        arr = np.asarray(reply["states"], dtype=float)
        if arr.shape != (len(ds50_values), 2, 3) or not np.isfinite(arr).all():
            raise RuntimeError("SGP4-XP worker returned invalid full-precision states")
        return arr

    def propagate_batch(self, trials: list[tuple[list[float], str]], offsets_min) -> list[np.ndarray | None]:
        offsets_list = [float(m) for m in offsets_min]
        payload = {
            "cmd": "propagate_batch",
            "trials": [{"xa_tle": [float(v) for v in xa], "xs_tle": str(xs)} for xa, xs in trials],
            "offsets_min": offsets_list,
        }
        reply = self._request(payload)
        parsed: list[np.ndarray | None] = []
        for item in reply["results"]:
            if not item.get("ok"):
                parsed.append(None)
                continue
            arr = np.asarray(item["states"], dtype=float)
            if arr.shape != (len(offsets_list), 2, 3) or not np.isfinite(arr).all():
                parsed.append(None)
            else:
                parsed.append(arr)
        return parsed

    def export_tle(self, xa_tle, xs_tle: str) -> tuple[tuple[str, str], str]:
        reply = self._request(
            {
                "cmd": "export_tle",
                "xa_tle": [float(v) for v in xa_tle],
                "xs_tle": str(xs_tle),
            }
        )
        lines = normalize_tle_lines(reply["line1"], reply["line2"])
        return lines, str(reply["csv"])


_CLIENT_LOCK = threading.Lock()
_CLIENTS: dict[tuple[Path, float], Sgp4XpClient] = {}


def get_sgp4_xp_client(lib_path: str | os.PathLike | None = None, *, timeout_s: float = 60.0) -> Sgp4XpClient:
    """Return a cached thread-safe Sgp4XpClient for the resolved library directory."""
    resolved = resolve_sgp4_xp_lib_path(lib_path)
    key = (resolved, float(timeout_s))
    with _CLIENT_LOCK:
        client = _CLIENTS.get(key)
        if client is None:
            client = Sgp4XpClient(resolved, timeout_s=float(timeout_s))
            _CLIENTS[key] = client
        return client


def close_all_sgp4_xp_clients() -> None:
    """Terminate all cached SGP4-XP worker subprocesses."""
    with _CLIENT_LOCK:
        clients = list(_CLIENTS.values())
        _CLIENTS.clear()
    for client in clients:
        client.close()


atexit.register(close_all_sgp4_xp_clients)


@dataclass(frozen=True)
class Sgp4XpSatellite:
    """Fitted or parsed SGP4-XP (Ephemeris Type 4) orbital element set."""

    tle_lines: tuple[str, str]
    csv_line: str
    xa_tle: tuple[float, ...]
    xs_tle: str
    epoch: datetime
    lib_path: Path | None = None
    ephtype: int = 4

    @property
    def satnum(self) -> int:
        return int(round(self.xa_tle[XA_TLE_SATNUM]))

    @property
    def bterm(self) -> float:
        return float(self.xa_tle[XA_TLE_BTERM])

    @property
    def agom(self) -> float:
        return float(self.xa_tle[XA_TLE_AGOMGP])

    @property
    def elements_coe(self) -> np.ndarray:
        """Return (a_km, e, i_rad, raan_rad, argp_rad, mean_anom_rad, bterm, agom)."""
        n_rev_day = float(self.xa_tle[XA_TLE_MNMOTN])
        n_rad_s = n_rev_day * (2.0 * math.pi) / 86400.0
        a_km = (MU_EGM96 / (n_rad_s**2)) ** (1.0 / 3.0)
        return np.array(
            [
                a_km,
                float(self.xa_tle[XA_TLE_ECCEN]),
                math.radians(float(self.xa_tle[XA_TLE_INCLI])),
                math.radians(float(self.xa_tle[XA_TLE_NODE])),
                math.radians(float(self.xa_tle[XA_TLE_OMEGA])),
                math.radians(float(self.xa_tle[XA_TLE_MNANOM])),
                float(self.xa_tle[XA_TLE_BTERM]),
                float(self.xa_tle[XA_TLE_AGOMGP]),
            ],
            dtype=float,
        )

    def propagate(self, times) -> Ephemeris:
        """Propagate this Type 4 satellite at elapsed SI seconds from its epoch."""
        return Sgp4XpPropagator(lib_path=self.lib_path).propagate(self, times)


@dataclass(frozen=True)
class Sgp4XpPropagator:
    """Propagate a TLEOrbit or Sgp4XpSatellite with external USSF SGP4-XP binaries."""

    lib_path: object = None
    timeout_s: float = 60.0

    def __post_init__(self):
        if self.lib_path is not None and not isinstance(self.lib_path, (str, os.PathLike)):
            raise TypeError("lib_path must be a path or None")
        if (
            isinstance(self.timeout_s, (bool, np.bool_))
            or not isinstance(self.timeout_s, (int, float, np.number))
            or not math.isfinite(float(self.timeout_s))
            or float(self.timeout_s) <= 0.0
        ):
            raise ValueError("timeout_s must be finite and positive")
        object.__setattr__(self, "timeout_s", float(self.timeout_s))

    def propagate(self, initial, times) -> Ephemeris:
        if isinstance(initial, CartesianState):
            raise TypeError(
                "SGP4-XP requires a TLEOrbit or Sgp4XpSatellite; Cartesian states cannot be propagated directly without fitting"
            )
        if not isinstance(initial, (TLEOrbit, Sgp4XpSatellite)):
            raise TypeError("sgp4-xp requires a TLEOrbit or Sgp4XpSatellite")

        offsets, timestamps = time_grid(initial.epoch, times)
        if not offsets.size:
            return Ephemeris(timestamps, np.empty((0, 2, 3), dtype=float), "sgp4-xp")

        if isinstance(initial, Sgp4XpSatellite):
            lines = initial.tle_lines
            effective_lib = self.lib_path if self.lib_path is not None else initial.lib_path
        else:
            effective_lib = self.lib_path
            if initial.lines is not None:
                lines = initial.lines
            else:
                from sgp4.exporter import export_tle

                lines = normalize_tle_lines(*export_tle(initial.model))

        client = get_sgp4_xp_client(effective_lib, timeout_s=self.timeout_s)
        states = client.propagate_lines(lines[0], lines[1], timestamps)
        return Ephemeris(timestamps, states, "sgp4-xp")
