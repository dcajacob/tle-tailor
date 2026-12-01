"""Standard-library-only persistent worker for USSF Astrodynamics Standards SGP4-XP.

Communicates over newline-delimited JSON on stdin/stdout with LD_LIBRARY_PATH /
DYLD_LIBRARY_PATH / PATH configured by the parent client process so callers do
not need to export shared-library paths before starting Python and Intel OpenMP
runtimes stay isolated from JAX and NumPy.
"""

from __future__ import annotations

import ctypes
import json
import math
from pathlib import Path
import platform
import sys


_LIB_NAMES = {
    "Linux": (
        "libdllmain.so",
        "libenvconst.so",
        "libtimefunc.so",
        "libastrofunc.so",
        "libtle.so",
        "libsgp4prop.so",
    ),
    "Darwin": (
        "libdllmain.dylib",
        "libenvconst.dylib",
        "libtimefunc.dylib",
        "libastrofunc.dylib",
        "libtle.dylib",
        "libsgp4prop.dylib",
    ),
    "Windows": (
        "DllMain.dll",
        "EnvConst.dll",
        "TimeFunc.dll",
        "AstroFunc.dll",
        "Tle.dll",
        "Sgp4Prop.dll",
    ),
}


class _AstroStdsRuntime:
    """Thin ctypes wrapper around the USSF DllMain, Tle, and Sgp4Prop shared libraries."""

    def __init__(self, lib_dir: Path):
        system = platform.system()
        names = _LIB_NAMES.get(system)
        if names is None:
            raise RuntimeError(f"Unsupported OS for SGP4-XP shared libraries: {system}")
        resolved_dir = lib_dir.resolve()
        if system == "Windows" and hasattr(os_mod := __import__("os"), "add_dll_directory"):
            self._dll_dir_handle = os_mod.add_dll_directory(str(resolved_dir))
        else:
            self._dll_dir_handle = None

        loaded = {}
        mode = getattr(ctypes, "RTLD_GLOBAL", ctypes.DEFAULT_MODE)
        for name in names:
            path = resolved_dir / name
            if not path.is_file():
                raise FileNotFoundError(f"Missing required Astrodynamics Standards library: {path}")
            loaded[name] = ctypes.CDLL(str(path), mode=mode)

        self._dllmain = loaded[names[0]]
        self._tle = loaded[names[4]]
        self._sgp4 = loaded[names[5]]
        self._configure_signatures()

        lic_file = resolved_dir / "SGP4_Open_License.txt"
        if lic_file.is_file():
            lic_arg = str(resolved_dir) + __import__("os").sep
            self._sgp4.Sgp4SetLicFilePath(lic_arg.encode("ascii"))

    def _configure_signatures(self):
        c_dbl_p = ctypes.POINTER(ctypes.c_double)

        self._dllmain.GetLastErrMsg.argtypes = [ctypes.c_char_p]
        self._dllmain.GetLastErrMsg.restype = None

        self._tle.TleAddSatFrLines.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self._tle.TleAddSatFrLines.restype = ctypes.c_longlong
        self._tle.TleAddSatFrArray.argtypes = [c_dbl_p, ctypes.c_char_p]
        self._tle.TleAddSatFrArray.restype = ctypes.c_longlong
        self._tle.TleDataToArray.argtypes = [ctypes.c_longlong, c_dbl_p, ctypes.c_char_p]
        self._tle.TleDataToArray.restype = ctypes.c_int
        self._tle.TleGetLines.argtypes = [ctypes.c_longlong, ctypes.c_char_p, ctypes.c_char_p]
        self._tle.TleGetLines.restype = ctypes.c_int
        self._tle.TleGetCsv.argtypes = [ctypes.c_longlong, ctypes.c_char_p]
        self._tle.TleGetCsv.restype = ctypes.c_int
        self._tle.TleRemoveSat.argtypes = [ctypes.c_longlong]
        self._tle.TleRemoveSat.restype = ctypes.c_int
        self._tle.TleRemoveAllSats.argtypes = []
        self._tle.TleRemoveAllSats.restype = ctypes.c_int

        self._sgp4.Sgp4GetInfo.argtypes = [ctypes.c_char_p]
        self._sgp4.Sgp4GetInfo.restype = None
        self._sgp4.Sgp4SetLicFilePath.argtypes = [ctypes.c_char_p]
        self._sgp4.Sgp4SetLicFilePath.restype = None
        self._sgp4.Sgp4InitSat.argtypes = [ctypes.c_longlong]
        self._sgp4.Sgp4InitSat.restype = ctypes.c_int
        self._sgp4.Sgp4PropMse.argtypes = [
            ctypes.c_longlong,
            ctypes.c_double,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
            c_dbl_p,
        ]
        self._sgp4.Sgp4PropMse.restype = ctypes.c_int
        self._sgp4.Sgp4PropDs50UtcPosVel.argtypes = [
            ctypes.c_longlong,
            ctypes.c_double,
            c_dbl_p,
            c_dbl_p,
        ]
        self._sgp4.Sgp4PropDs50UtcPosVel.restype = ctypes.c_int
        self._sgp4.Sgp4RemoveSat.argtypes = [ctypes.c_longlong]
        self._sgp4.Sgp4RemoveSat.restype = ctypes.c_int
        self._sgp4.Sgp4RemoveAllSats.argtypes = []
        self._sgp4.Sgp4RemoveAllSats.restype = ctypes.c_int
        self._sgp4.XpGetNativeElts.argtypes = [
            ctypes.c_longlong,
            ctypes.c_double,
            c_dbl_p,
            c_dbl_p,
        ]
        self._sgp4.XpGetNativeElts.restype = ctypes.c_int

    def last_err_msg(self) -> str:
        buf = ctypes.create_string_buffer(128)
        self._dllmain.GetLastErrMsg(buf)
        return buf.value.decode("ascii", errors="replace").rstrip()

    def info(self) -> str:
        buf = ctypes.create_string_buffer(128)
        self._sgp4.Sgp4GetInfo(buf)
        return buf.value.decode("ascii", errors="replace").rstrip()

    def _remove_sat(self, sat_key: int) -> None:
        if sat_key >= 0:
            self._sgp4.Sgp4RemoveSat(sat_key)
            self._tle.TleRemoveSat(sat_key)

    def _add_fr_lines(self, line1: str, line2: str) -> int:
        b1 = line1.encode("ascii")
        b2 = line2.encode("ascii")
        sat_key = int(self._tle.TleAddSatFrLines(b1, b2))
        if sat_key < 0:
            raise RuntimeError(f"TleAddSatFrLines failed ({sat_key}): {self.last_err_msg()}")
        return sat_key

    def _add_fr_array(self, xa_tle: list[float], xs_tle: str) -> int:
        if len(xa_tle) != 64:
            raise ValueError(f"xa_tle must have length 64, got {len(xa_tle)}")
        c_xa = (ctypes.c_double * 64)(*(float(v) for v in xa_tle))
        c_xs = ctypes.create_string_buffer(xs_tle.encode("ascii"), 512)
        sat_key = int(self._tle.TleAddSatFrArray(c_xa, c_xs))
        if sat_key < 0:
            raise RuntimeError(f"TleAddSatFrArray failed ({sat_key}): {self.last_err_msg()}")
        return sat_key

    def _get_lines_and_csv(self, sat_key: int) -> tuple[str, str, str]:
        c_l1 = ctypes.create_string_buffer(512)
        c_l2 = ctypes.create_string_buffer(512)
        err = int(self._tle.TleGetLines(sat_key, c_l1, c_l2))
        if err != 0:
            raise RuntimeError(f"TleGetLines failed ({err}): {self.last_err_msg()}")
        c_csv = ctypes.create_string_buffer(512)
        err_csv = int(self._tle.TleGetCsv(sat_key, c_csv))
        if err_csv != 0:
            raise RuntimeError(f"TleGetCsv failed ({err_csv}): {self.last_err_msg()}")
        l1 = c_l1.value.decode("ascii").rstrip("\r\n")
        l2 = c_l2.value.decode("ascii").rstrip("\r\n")
        csv = c_csv.value.decode("ascii").rstrip("\r\n")
        return l1, l2, csv

    def parse_lines(self, line1: str, line2: str) -> dict:
        sat_key = self._add_fr_lines(line1, line2)
        try:
            c_xa = (ctypes.c_double * 64)()
            c_xs = ctypes.create_string_buffer(512)
            err = int(self._tle.TleDataToArray(sat_key, c_xa, c_xs))
            if err != 0:
                raise RuntimeError(f"TleDataToArray failed ({err}): {self.last_err_msg()}")
            l1, l2, csv = self._get_lines_and_csv(sat_key)
            return {
                "xa_tle": [float(c_xa[i]) for i in range(64)],
                "xs_tle": c_xs.value.decode("ascii").rstrip("\r\n"),
                "line1": l1,
                "line2": l2,
                "csv": csv,
            }
        finally:
            self._remove_sat(sat_key)

    def _propagate_sat_ds50(self, sat_key: int, ds50_values: list[float]) -> list[list[list[float]]]:
        err_init = int(self._sgp4.Sgp4InitSat(sat_key))
        if err_init != 0:
            raise RuntimeError(f"Sgp4InitSat failed ({err_init}): {self.last_err_msg()}")
        pos = (ctypes.c_double * 3)()
        vel = (ctypes.c_double * 3)()
        states: list[list[list[float]]] = []
        for ds50 in ds50_values:
            err = int(self._sgp4.Sgp4PropDs50UtcPosVel(sat_key, float(ds50), pos, vel))
            if err != 0:
                raise RuntimeError(
                    f"Sgp4PropDs50UtcPosVel failed at ds50={ds50} ({err}): {self.last_err_msg()}"
                )
            p_list = [float(pos[0]), float(pos[1]), float(pos[2])]
            v_list = [float(vel[0]), float(vel[1]), float(vel[2])]
            if not (all(math.isfinite(x) for x in p_list) and all(math.isfinite(x) for x in v_list)):
                raise RuntimeError("SGP4-XP returned nonfinite state components")
            states.append([p_list, v_list])
        return states

    def _propagate_sat_mse(self, sat_key: int, offsets_min: list[float]) -> list[list[list[float]]]:
        err_init = int(self._sgp4.Sgp4InitSat(sat_key))
        if err_init != 0:
            raise RuntimeError(f"Sgp4InitSat failed ({err_init}): {self.last_err_msg()}")
        ds50_out = ctypes.c_double()
        pos = (ctypes.c_double * 3)()
        vel = (ctypes.c_double * 3)()
        llh = (ctypes.c_double * 3)()
        states: list[list[list[float]]] = []
        for mse in offsets_min:
            err = int(
                self._sgp4.Sgp4PropMse(sat_key, float(mse), ctypes.byref(ds50_out), pos, vel, llh)
            )
            if err != 0:
                raise RuntimeError(
                    f"Sgp4PropMse failed at mse={mse} ({err}): {self.last_err_msg()}"
                )
            p_list = [float(pos[0]), float(pos[1]), float(pos[2])]
            v_list = [float(vel[0]), float(vel[1]), float(vel[2])]
            if not (all(math.isfinite(x) for x in p_list) and all(math.isfinite(x) for x in v_list)):
                raise RuntimeError("SGP4-XP returned nonfinite state components")
            states.append([p_list, v_list])
        return states

    def propagate_lines(self, line1: str, line2: str, ds50_utc: list[float]) -> dict:
        sat_key = self._add_fr_lines(line1, line2)
        try:
            return {"states": self._propagate_sat_ds50(sat_key, ds50_utc)}
        finally:
            self._remove_sat(sat_key)

    def propagate_array_ds50(self, xa_tle: list[float], xs_tle: str, ds50_utc: list[float]) -> dict:
        sat_key = self._add_fr_array(xa_tle, xs_tle)
        try:
            return {"states": self._propagate_sat_ds50(sat_key, ds50_utc)}
        finally:
            self._remove_sat(sat_key)

    def propagate_batch(self, trials: list[dict], offsets_min: list[float]) -> dict:
        results = []
        for trial in trials:
            sat_key = -1
            try:
                sat_key = self._add_fr_array(trial["xa_tle"], trial["xs_tle"])
                states = self._propagate_sat_mse(sat_key, offsets_min)
                results.append({"ok": True, "states": states})
            except Exception as exc:
                results.append({"ok": False, "error": str(exc)})
            finally:
                self._remove_sat(sat_key)
        return {"results": results}

    def export_tle(self, xa_tle: list[float], xs_tle: str) -> dict:
        sat_key = self._add_fr_array(xa_tle, xs_tle)
        try:
            l1, l2, csv = self._get_lines_and_csv(sat_key)
            return {"line1": l1, "line2": l2, "csv": csv}
        finally:
            self._remove_sat(sat_key)

    def handle(self, request: dict) -> dict:
        cmd = request.get("cmd")
        if cmd == "info":
            return {"ok": True, "info": self.info()}
        if cmd == "parse_lines":
            return {"ok": True, **self.parse_lines(request["line1"], request["line2"])}
        if cmd == "propagate_lines":
            return {
                "ok": True,
                **self.propagate_lines(request["line1"], request["line2"], request["ds50_utc"]),
            }
        if cmd == "propagate_array_ds50":
            return {
                "ok": True,
                **self.propagate_array_ds50(
                    request["xa_tle"], request["xs_tle"], request["ds50_utc"]
                ),
            }
        if cmd == "propagate_batch":
            return {
                "ok": True,
                **self.propagate_batch(request["trials"], request["offsets_min"]),
            }
        if cmd == "export_tle":
            return {"ok": True, **self.export_tle(request["xa_tle"], request["xs_tle"])}
        raise ValueError(f"Unknown SGP4-XP worker command: {cmd!r}")


def _write_json(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, allow_nan=False) + "\n")
    sys.stdout.flush()


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 1:
        _write_json({"ok": False, "error": "Expected library directory argument"})
        return 2
    try:
        runtime = _AstroStdsRuntime(Path(args[0]))
        _write_json({"ok": True, "info": runtime.info()})
    except Exception as exc:
        _write_json({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        return 1

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
            if request.get("cmd") == "quit":
                _write_json({"ok": True})
                break
            response = runtime.handle(request)
        except Exception as exc:
            response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        _write_json(response)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
