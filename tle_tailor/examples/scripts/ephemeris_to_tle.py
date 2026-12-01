"""Fit supplied UTC Cartesian ephemerides directly, without reference propagation.

Input is a Feather table with timestamp (or legacy time), x, y, z, xdot, ydot,
zdot columns. State units must be km and km/s. Declare TEME or ITRS explicitly;
generic ECI/ECEF labels are ambiguous. Timestamps must be timezone-aware UTC.
"""

import argparse
from datetime import timedelta
import math
from pathlib import Path


def load_samples(path, *, frame):
    import numpy as np
    import pandas as pd
    from tle_tailor.propagation import Ephemeris

    if frame not in ('TEME', 'ITRS'):
        raise ValueError('declare input frame as TEME or ITRS')
    table = pd.read_feather(path)
    time_column = 'timestamp' if 'timestamp' in table else 'time'
    columns = ('x', 'y', 'z', 'xdot', 'ydot', 'zdot')
    if time_column not in table or any(name not in table for name in columns):
        raise ValueError('Feather input needs timestamp (or time), x, y, z, xdot, ydot, zdot')
    # Do not interpret naive dates as UTC or reorder observations silently.
    timestamps = pd.DatetimeIndex(table[time_column])
    if timestamps.tz is None or timestamps.hasnans:
        raise ValueError('input timestamps must be timezone-aware UTC; convert the source time scale explicitly')
    zero_offset = timedelta(0)
    if any(ts.utcoffset() != zero_offset for ts in timestamps):
        raise ValueError('input timestamps must be timezone-aware UTC; convert the source time scale explicitly')
    timestamps = timestamps.tz_convert('UTC')
    if not timestamps.is_monotonic_increasing or timestamps.has_duplicates:
        raise ValueError('timestamps must be finite, strictly increasing and unique')
    if len(timestamps) < 8:
        raise ValueError('at least 8 samples are required')
    states = np.asarray(table[list(columns)], dtype=float).reshape(-1, 2, 3)
    if not np.isfinite(states).all():
        raise ValueError('state components must be finite km and km/s values')
    from tle_tailor.propagation.api import time_grid
    time_grid(timestamps[0].to_pydatetime(), (timestamps - timestamps[0]).total_seconds())
    if frame == 'ITRS':
        from tle_tailor.propagation.gmatpy import _offline_iers
        from tle_tailor.core.coord_astropy import ITRF2TEME
        with _offline_iers():
            states = ITRF2TEME(timestamps.to_pydatetime(), states)
    return Ephemeris(timestamps, states, 'supplied ephemeris (no propagation)')


def _finite_bstar(value):
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError('must be a finite number') from exc
    if not math.isfinite(parsed) or not (-1.0 <= parsed <= 1.0):
        raise argparse.ArgumentTypeError('must be finite and in [-1, 1]')
    return parsed


def _satnum(value):
    if not value.isascii() or not value.isdecimal():
        raise argparse.ArgumentTypeError('must be an integer between 1 and 339999')
    parsed = int(value)
    if not (1 <= parsed <= 339999):
        raise argparse.ArgumentTypeError('must be an integer between 1 and 339999')
    return parsed


def _intldesg(value):
    if (
        not value
        or len(value) > 8
        or not value.isascii()
        or any(ch.isspace() or ord(ch) < 33 or ord(ch) > 126 for ch in value)
    ):
        raise argparse.ArgumentTypeError('must be 1 to 8 printable non-whitespace ASCII characters')
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, help='caller-owned Feather ephemeris')
    parser.add_argument('--frame', required=True, choices=('TEME', 'ITRS'), help='frame of the supplied positions AND velocities')
    parser.add_argument('--method', choices=('fd', 'jax'), default='fd')
    parser.add_argument('--fixed-bstar', type=_finite_bstar, default=None, help='hold B* fixed instead of solving for it')
    parser.add_argument('--epoch-obs', type=int, default=0, help='observation index defining the fitted TLE epoch (default: 0)')
    parser.add_argument('--satnum', type=_satnum, default=99999, help='NORAD catalog number 1..339999 (default: 99999)')
    parser.add_argument('--intldesg', type=_intldesg, default='1800100', help='international designator (default: 1800100)')
    parser.add_argument('--output', type=Path, help='save TLE to a new file; never overwrite an existing file')
    args = parser.parse_args(argv)
    import numpy as np
    from ._fitting import fit_samples
    try:
        if args.output is not None and (args.output.exists() or args.output.is_symlink()):
            raise ValueError('output file already exists; choose a new filename')
        fit_samples(
            load_samples(args.file, frame=args.frame),
            method=args.method,
            output=args.output,
            fixed_bstar=args.fixed_bstar,
            epoch_obs=args.epoch_obs,
            satnum=args.satnum,
            intldesg=args.intldesg,
        )
    except (ValueError, OSError, ImportError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f'Ephemeris fit failed: {error}\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
