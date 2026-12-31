"""Turn raw location samples into per-car s(t) / lateral-offset timelines.

Interpolation is along cumulative *track distance* (monotone cubic, PCHIP), never in
raw x/y. Holes in the data are recorded and left empty.
"""
import numpy as np
from scipy.interpolate import PchipInterpolator

RATE = 10.0          # Hz
MAX_DT = 1.0         # s between samples before it counts as a hole
BACKWARD_TOL = 5.0   # m of reversal before it is reported


def clean_samples(t, xyz, t_start, t_end):
    """Drop all-zero rows and rows outside the window. Returns ``(t, xyz, dropped)``."""
    zero = np.all(xyz == 0, axis=1)
    outside = (t < t_start) | (t > t_end)
    keep = ~zero & ~outside
    order = np.argsort(t[keep], kind="stable")
    t, xyz = t[keep][order], xyz[keep][order]
    unique = np.r_[True, np.diff(t) > 0]
    dropped = dict(zero_rows=int((zero & ~outside).sum()), zero_rows_outside_window=int((zero & outside).sum()),
                   outside_window=int((outside & ~zero).sum()), duplicate_time=int((~unique).sum()))
    return t[unique], xyz[unique], dropped


def unwrap(s, length):
    """Cumulative distance from lap-relative ``s``; the first sample lands in [-L/2, L/2).

    Each step takes the shorter way round, so it is only valid while the car moves
    less than half a lap between samples.
    """
    s = np.asarray(s, float)
    step = (np.diff(s) + length / 2) % length - length / 2
    first = (s[0] + length / 2) % length - length / 2
    return first + np.r_[0, np.cumsum(step)]


def find_holes(t, max_dt=MAX_DT):
    i = np.nonzero(np.diff(t) > max_dt)[0]
    return [(float(t[k]), float(t[k + 1])) for k in i]


def resample(t, cum, d, grid, max_dt=MAX_DT):
    """Sample cum(t) and d(t) on ``grid``; NaN outside the data and inside holes."""
    out_c = np.full(len(grid), np.nan)
    out_d = np.full(len(grid), np.nan)
    breaks = np.nonzero(np.diff(t) > max_dt)[0] + 1
    for seg in np.split(np.arange(len(t)), breaks):
        if len(seg) < 2:
            continue
        a, b = t[seg[0]], t[seg[-1]]
        sel = (grid >= a) & (grid <= b)
        out_c[sel] = PchipInterpolator(t[seg], cum[seg])(grid[sel])
        out_d[sel] = np.interp(grid[sel], t[seg], d[seg])
    return out_c, out_d


def crossing_time(t, cum, target):
    """First time ``cum`` reaches ``target``; None if that moment falls in a gap (NaN)."""
    above = np.nonzero(cum >= target)[0]  # NaN compares False
    if not len(above) or above[0] == 0:
        return None
    i = above[0]
    lo = cum[i - 1]
    if np.isnan(lo):
        return None
    if cum[i] == lo:
        return float(t[i])
    return float(t[i - 1] + (target - lo) / (cum[i] - lo) * (t[i] - t[i - 1]))


def backward_events(cum, tol=BACKWARD_TOL):
    """``(number of reversals deeper than tol, largest reversal in metres)``."""
    c = cum[~np.isnan(cum)]
    if not len(c):
        return 0, 0.0
    drop = np.maximum.accumulate(c) - c
    over = drop > tol
    return int(np.sum(over[1:] & ~over[:-1])), float(drop.max())


def retirement_time(t, xy, after, window=30.0, radius=20.0):
    """First time past ``after`` from which the car stays within ``radius`` for ``window`` s."""
    start = np.searchsorted(t, after)
    for i in range(start, len(t), 4):
        j = np.searchsorted(t, t[i] + window)
        if j >= len(t):
            break
        if np.max(np.hypot(*(xy[i:j] - xy[i]).T)) < radius:
            return float(t[i])
    return None


def worst_reversal(cum):
    """Index of the deepest point below the running maximum (NaN rows ignored)."""
    filled = np.where(np.isnan(cum), -np.inf, cum)
    drop = np.maximum.accumulate(filled) - np.where(np.isnan(cum), np.inf, cum)
    return int(np.argmax(drop))
