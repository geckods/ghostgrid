"""Austria: the picture map and the paint method as one table. Both measured the same sample and agree: their mean. They disagree: the map
(it was nearer to what the cars behind saw), with half the difference as its error. Only one of them has it: that one, but not the paint method's
place right beside moments where the map contradicts it (it has locked on another line there). Every sample says which in ``source`` (both / map / map_not_paint / paint). Nothing is filled in. The pit lane stays the paint method's, on its own route.
The speed comes from the map's places only: the two methods differ by metres along the track, which would show as jumps."""
import csv
import lzma

import numpy as np
from scipy.ndimage import median_filter

from . import street_tie

AGREE = .6
BESIDE = 2.0                       # s: a place of the paint method alone is not used this near to a moment where the map contradicts it
FIELDS = ("t_s", "lap", "s_m", "dist_m", "route", "lateral_offset_m", "basis", "source", "sigma_m", "to_left_line_m", "to_right_line_m", "heading_rad", "speed_mps", "regime",
          "difference_m", "camera", "gap_reason")


def column(rows, k):
    return np.array([float(r[k] or "nan") for r in rows])


def rows(path):
    with (lzma.open(path, "rt") if str(path).endswith("xz") else open(path)) as f:
        return list(csv.DictReader(f))


def contradicted(diff):
    """For every sample: does the nearest earlier or later moment that both methods have, at most ``BESIDE`` away, show them apart?"""
    n, both = len(diff), np.flatnonzero(np.isfinite(diff))
    if not len(both):
        return np.zeros(n, bool)
    i, out = np.arange(n), np.zeros(n, bool)
    j = np.searchsorted(both, i)
    for q, there in ((np.maximum(j - 1, 0), j > 0), (np.minimum(j, len(both) - 1), j < len(both))):
        out |= there & (np.abs(both[q] - i) <= BESIDE * 10) & (np.abs(diff[both[q]]) > AGREE)
    return out


def merge(map_rows, paint_rows, tie, late=None):
    """(columns of the merged table on the feed's lap, the same places in the map's own frame for the checks)."""
    n = min(len(map_rows), len(paint_rows))
    A, B, L, F = map_rows[:n], paint_rows[:n], float(tie["length"]), float(tie["feed"])
    dist = column(A, "dist_m")
    slope = np.gradient(tie["side"], tie["grid"])
    a = dict(zip(("s", "d"), street_tie.apply(tie, dist, column(A, "lateral_offset_m"))))
    turn = np.interp(dist % L, tie["grid"], slope, period=L)
    a.update(h=column(A, "heading_rad") + turn, sig=column(A, "sigma_m"))
    b = dict(s=column(B, "dist_m"), d=column(B, "lateral_offset_m"), h=column(B, "heading_rad"), sig=column(B, "sigma_m"))
    bb = np.array([r["lateral_basis"] for r in B])
    if late:
        b = street_tie.later(dict(b, t_s=column(A, "t_s"), basis=bb), late(column(A, "t_s")), ())
        bb = b.pop("basis")
        b.pop("t_s")
    b["s"] = b["s"] + np.round((a["s"] - b["s"]) / F) * F            # the lap number of the map
    ba = np.array([r["basis"] for r in A])
    pit = np.array([r["route"] == "pit" for r in B])
    ba = np.where(pit, "gap", ba)
    ma, mb, ia, ib = ba == "measured", bb == "measured", ba == "inferred", bb == "inferred"
    diff = np.where((ma & mb), a["d"] - b["d"], np.nan)
    mean = ma & mb & (np.abs(diff) <= AGREE)
    apart = ma & mb & ~mean
    doubt = contradicted(np.where(ba != "gap", a["d"], np.nan) - np.where(bb != "gap", b["d"], np.nan)) & (ba == "gap")
    mb, ib = mb & ~doubt, ib & ~doubt
    one = np.where(ma, 1, np.where(mb, 2, np.where(ia, 1, np.where(ib, 2, 0))))          # whose value: 1 map, 2 paint
    pick = {k: np.where(one == 1, a[k], np.where(one == 2, b[k], np.nan)) for k in a}
    for k in ("s", "d", "h"):
        pick[k] = np.where(mean, (a[k] + b[k]) / 2, pick[k])
    pick["s"] = np.where(one == 0, np.where(np.isfinite(b["s"]), b["s"], a["s"]), pick["s"])
    pick["sig"] = np.where(mean, np.hypot(a["sig"], b["sig"]) / 2, np.where(apart, np.maximum(a["sig"], np.abs(diff) / 2), pick["sig"]))
    source = np.where(mean, "both", np.where(apart, "map_not_paint", np.where(one == 1, "map", np.where(one == 2, "paint", ""))))
    basis = np.where(one == 0, "gap", np.where((one == 1) & ma | (one == 2) & mb, "measured", "inferred"))
    # back into the map's frame
    g, side = np.arange(0, L + 5, 5.0), None
    far = street_tie.apply(tie, np.minimum(g, L - 1e-6), 0 * g)[0]
    s = pick["s"]
    lap = np.floor((s - far[0]) / F)
    m = np.interp(s - lap * F, far, np.minimum(g, L))
    side = np.interp(m % L, tie["grid"], tie["side"], period=L)
    own = dict(dist=lap * L + m, d=pick["d"] - side, h=pick["h"] - np.interp(m % L, tie["grid"], slope, period=L))
    return dict(t=column(A, "t_s"), **pick, basis=basis, source=source, diff=diff, pit=pit, own=np.where(one == 1, a["s"], np.nan), a=A, b=B, feed=F), own


def lines(paint, step=5.0):
    """Where the white lines are, (place grid, left, right) from the middle, learned from the paint tables' own distances to them."""
    s, left, right = [], [], []
    for r in paint:
        k = np.array([x["route"] == "track" and x["to_left_line_m"] != "" and x["lateral_offset_m"] != "" for x in r])
        q = [x for x, u in zip(r, k) if u]
        d = column(q, "lateral_offset_m")
        s.append(column(q, "s_m")), left.append(column(q, "to_left_line_m") + d), right.append(d - column(q, "to_right_line_m"))
    s, left, right = map(np.concatenate, (s, left, right))
    i = np.floor(s / step).astype(int)
    grid = np.arange(i.max() + 1)
    med = lambda v: np.array([np.median(v[i == g]) if (i == g).any() else np.nan for g in grid])  # noqa: E731
    return (grid + .5) * step, med(left), med(right)


def write(path, m, edge, situation=None, conflict=None):
    none = [""] * len(m["t"])
    situation, conflict = situation if situation is not None else none, conflict if conflict is not None else none
    f = lambda v, p: f"{v:.{p}f}" if np.isfinite(v) else ""  # noqa: E731
    F = m["feed"]
    left, right = (np.interp(m["s"] % F, edge[0], e, period=F) for e in edge[1:])
    v = np.gradient(m["own"], m["t"])
    none = m["basis"] == "gap"
    none = none | ~np.isfinite(m["own"])                           # speed only where the map gives the place
    v = median_filter(v, 5, mode="nearest")
    v[none | np.roll(none, 1) | np.roll(none, -1)] = np.nan
    with (lzma.open(path, "wt", preset=6) if str(path).endswith("xz") else open(path, "w")) as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow((*FIELDS, "situation", "conflict"))
        for i in range(len(m["t"])):
            a, b, p = m["a"][i], m["b"][i], m["pit"][i]
            w.writerow((f"{m['t'][i]:.1f}", max(1, int(m["s"][i] // F) + 1), f"{m['s'][i] % F:.2f}", f"{m['s'][i]:.2f}", b["route"], f(m["d"][i], 3), m["basis"][i], m["source"][i],
                        f(m["sig"][i], 2), b["to_left_line_m"] if p else f(left[i] - m["d"][i], 2), b["to_right_line_m"] if p else f(m["d"][i] - right[i], 2), f(m["h"][i], 4),
                        f(v[i], 1), b["regime"], f(m["diff"][i], 3), a["camera"] if m["source"][i] in ("map", "map_not_paint", "both") else "",
                        (a["gap_reason"] + "; " + (b["gap_reason"] or "contradicted_beside")) if m["basis"][i] == "gap" else "", situation[i], conflict[i]))


__all__ = ["merge", "write", "rows", "lines"]
