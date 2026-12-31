"""Ties the picture map of a circuit with painted lines (Austria) to those lines. Both methods give the sideways place of the same cars at the
same moments; their usual difference at each place is where the map's reference line runs between the white lines. What is left over compares
two methods that share only the video: one reads paint, the other recognises everything else."""
import csv
import lzma
from functools import partial

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import street_check

WEAK = 5.0                         # steps: how smooth the carried stretches are
FEW = .35                          # of the usual number of shared moments
STEP = 5.0


def paint(path, late=None):
    """Time, lap distance, sideways place, basis of the paint method's table. ``late``: function of the times, s to add to them (the samples stay)."""
    out = {k: [] for k in ("t_s", "s_m", "lateral_offset_m", "lateral_basis")}
    with (lzma.open(path, "rt") if str(path).endswith("xz") else open(path)) as f:
        for r in csv.DictReader(f):
            for k in out:
                out[k].append(r[k])
    out["basis"] = out.pop("lateral_basis")
    out = {k: np.array(v) if k == "basis" else np.array([float(x or "nan") for x in v]) for k, v in out.items()}
    return later(out, late(out["t_s"])) if late else out


def later(q, clock, wrap=("s_m",)):
    """Columns on the same times after the car's clock was corrected by ``clock`` s (a number or one per sample): straight lines between neighbours
    that are both there; a sample with a gap beside it on that side becomes a gap."""
    n = len(q["t_s"])
    x = np.arange(n) - np.round(np.asarray(clock, float) * np.ones(n) * 10, 6)
    i = np.floor(x).astype(int)
    u, i = x - i, np.clip(i, 0, n - 1)
    j = np.where(u > 0, np.clip(i + 1, 0, n - 1), i)
    out = dict(q)
    for k, v in q.items():
        if k not in ("t_s", "basis") and v.dtype.kind == "f":
            step = v[j] - v[i]
            out[k] = v[i] + u * np.where(np.abs(step) > 1000, 0, step) if k in wrap else v[i] + u * step
    b = q["basis"]
    out["basis"] = np.where((b[i] == "gap") | (b[j] == "gap"), "gap", np.where((b[i] == "measured") & (b[j] == "measured"), "measured", "inferred"))
    return out


def pairs(folder, old, late=None):
    """Rows: car number, t, place (map), sideways (map), place (feed), sideways (paint); only moments measured by both."""
    rows = []
    for i, p in enumerate(sorted(folder.glob("???.csv"))):
        q = next(iter(old.glob(f"{p.stem}.csv*")), None)
        if q is None:
            continue
        a, b = street_check.read(p), paint(q, partial(late, p.stem) if late else None)
        n = min(len(a["t_s"]), len(b["t_s"]))
        k = np.flatnonzero((a["basis"][:n] == "measured") & (b["basis"][:n] == "measured") & (np.abs(a["t_s"][:n] - b["t_s"][:n]) < .01))
        rows.append(np.column_stack([np.full(len(k), i), a["t_s"][k], a["dist_m"][k], a["lateral_offset_m"][k], b["s_m"][k], b["lateral_offset_m"][k]]))
    return np.vstack(rows)


def carry(grid, side, along, good, length, feed, line, point_at):
    """(side, along) where ``good`` is False: the map's own line is moved like the good places before and after it and then read off in the feed's frame.
    ``line`` = its points at ``grid``; ``point_at(s, d)`` = x, y of the feed's frame."""
    place = grid * feed / length
    off = point_at((place + along) % feed, side)[:, :2] - line
    there = line + np.column_stack([np.interp(grid, grid[good], off[good, k], period=length) for k in range(2)])
    rough = np.interp(grid, grid[good], along[good], period=length)
    side, along, u = side.copy(), along.copy(), np.arange(-15, 15, .05)
    for i in np.flatnonzero(~good):
        s = (place[i] + rough[i] + u) % feed
        c = point_at(s, 0 * s)[:, :2]
        n = point_at(s, 0 * s + 1)[:, :2] - c
        d = np.sum((there[i] - c) * n, 1)
        k = np.argmin(np.hypot(*(there[i] - c - d[:, None] * n).T) + 50 * (np.abs(d) > 9))
        side[i], along[i] = d[k], rough[i] + u[k]
    return side, along


def fit(R, length, feed, line=None, point_at=None):
    """{grid, side, along}: what to add to the map's sideways place, and to its place scaled to the feed's lap. Where few moments are shared the paint method had
    trouble, and what it did read there is often another line: such places count only where they fit what is carried from the good places on either side."""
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
    fill = lambda v, k: np.interp(grid, grid[k], v[k], period=length)  # noqa: E731
    good = np.isfinite(side)
    strong = good & (n > FEW * np.median(n[good])) if point_at else good
    a, b = fill(side, strong), fill(along, strong)
    if point_at:
        at = np.column_stack([np.interp(grid, np.arange(len(line)) * length / len(line), line[:, k], period=length) for k in range(2)])
        a, b = carry(grid, a, b, strong, length, feed, at, point_at)
        fits = good & ~strong & (np.abs(side - a) < .5) & (np.abs(along - b) < 1.5)
        a, b, strong = np.where(fits, side, a), np.where(fits, along, b), strong | fits
        calm = lambda v: np.where(strong, v, gaussian_filter1d(v, WEAK, mode="wrap"))  # noqa: E731     read off a line with corners it swings by metres from one step to the next
        a, b = calm(a), calm(b)
    soft = lambda v: gaussian_filter1d(median_filter(v, 3, mode="wrap"), 1.0, mode="wrap")  # noqa: E731
    return dict(grid=grid, side=soft(a), along=soft(b), count=n, used=strong, length=length, feed=feed)


def apply(tie, dist, d):
    """Map place (distance driven in the map) and sideways place to the feed's lap and the feed's own line."""
    L, F = float(tie["length"]), float(tie["feed"])
    s = np.asarray(dist) % L
    at = lambda v: np.interp(s, tie["grid"], v, period=L)  # noqa: E731
    return np.floor(np.asarray(dist) / L) * F + s * F / L + at(tie["along"]), np.asarray(d) + at(tie["side"])


def undo(tie, dist, d, h=None):
    """The other way round: from the feed's lap and line back to the map's; ``h``: headings against the line."""
    L, F = float(tie["length"]), float(tie["feed"])
    g = np.arange(0, L, 1.0)
    far = np.maximum.accumulate(apply(tie, g, 0 * g)[0])
    dist = np.asarray(dist, float)
    lap = np.floor((dist - far[0]) / F)
    s = np.interp(dist - lap * F, np.r_[far, far[0] + F], np.r_[g, L])
    at = lambda v: np.interp(s % L, tie["grid"], v, period=L)  # noqa: E731
    out = lap * L + s, np.asarray(d, float) - at(tie["side"])
    return out if h is None else (*out, h - at(np.gradient(tie["side"], tie["grid"])))


__all__ = ["pairs", "carry", "fit", "apply", "undo"]
