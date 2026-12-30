"""Ties the picture map of a circuit with painted lines (Austria) to those lines. Both methods give the sideways place of the same cars at the
same moments; their usual difference at each place is where the map's reference line runs between the white lines. What is left over compares
two methods that share only the video: one reads paint, the other recognises everything else."""
import csv
import lzma

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import street_check

STEP = 5.0


def paint(path):
    """Time, lap distance, sideways place, basis of the paint method's table."""
    out = {k: [] for k in ("t_s", "s_m", "lateral_offset_m", "lateral_basis")}
    with (lzma.open(path, "rt") if str(path).endswith("xz") else open(path)) as f:
        for r in csv.DictReader(f):
            for k in out:
                out[k].append(r[k])
    out["basis"] = out.pop("lateral_basis")
    return {k: np.array(v) if k == "basis" else np.array([float(x or "nan") for x in v]) for k, v in out.items()}


def pairs(folder, old):
    """Rows: car number, t, place (map), sideways (map), place (feed), sideways (paint); only moments measured by both."""
    rows = []
    for i, p in enumerate(sorted(folder.glob("???.csv"))):
        q = next(iter(old.glob(f"{p.stem}.csv*")), None)
        if q is None:
            continue
        a, b = street_check.read(p), paint(q)
        n = min(len(a["t_s"]), len(b["t_s"]))
        k = np.flatnonzero((a["basis"][:n] == "measured") & (b["basis"][:n] == "measured") & (np.abs(a["t_s"][:n] - b["t_s"][:n]) < .01))
        rows.append(np.column_stack([np.full(len(k), i), a["t_s"][k], a["dist_m"][k], a["lateral_offset_m"][k], b["s_m"][k], b["lateral_offset_m"][k]]))
    return np.vstack(rows)


def fit(R, length, feed):
    """{grid, side, along}: what to add to the map's sideways place, and to its place scaled to the feed's lap."""
    s = R[:, 2] % length
    dd, ds = R[:, 5] - R[:, 3], (R[:, 4] - s * feed / length + feed / 2) % feed - feed / 2
    grid = np.arange(0, length, STEP)
    side, along, n = np.full(len(grid), np.nan), np.full(len(grid), np.nan), np.zeros(len(grid), int)
    o = np.argsort(s)
    lo, hi = np.searchsorted(s[o], [grid - STEP, grid + STEP])
    for i in range(len(grid)):
        k = o[lo[i]:hi[i]]
        n[i] = len(k)
        if len(k) >= 30:
            side[i], along[i] = np.median(dd[k]), np.median(ds[k])
    good = np.isfinite(side)
    fill = lambda v: gaussian_filter1d(median_filter(np.interp(grid, grid[good], v[good], period=length), 3, mode="wrap"), 1.0, mode="wrap")  # noqa: E731
    return dict(grid=grid, side=fill(side), along=fill(along), count=n, length=length, feed=feed)


def apply(tie, dist, d):
    """Map place (distance driven in the map) and sideways place to the feed's lap and the middle between the white lines."""
    L, F = float(tie["length"]), float(tie["feed"])
    s = np.asarray(dist) % L
    at = lambda v: np.interp(s, tie["grid"], v, period=L)  # noqa: E731
    return np.floor(np.asarray(dist) / L) * F + s * F / L + at(tie["along"]), np.asarray(d) + at(tie["side"])


__all__ = ["pairs", "fit", "apply"]
