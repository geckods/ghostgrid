"""One table per car, ten samples a second, from the poses of ``street.py``. Same rule as for the paint method: measured (a recognised picture
within 0.13 s), inferred (between two recognised pictures at most 1 s apart) or gap with its reason. Nothing is made up."""
import csv
import json
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import median_filter

from . import street, street_map
from .onboard_merge import CAMERA_LEFT

RATE, NEAR, BRIDGE = 10, .13, 1.0
LEAST = 25                         # recognised points a picture needs
HEIGHT = .20                       # m: a camera that seems this much higher or lower over the road than the car's median is wrong
FIELDS = ("t_s", "lap", "s_m", "dist_m", "lateral_offset_m", "basis", "sigma_m", "to_left_wall_m", "to_right_wall_m", "heading_rad", "speed_mps", "points", "nearest_car", "nearest_along_m", "gap_reason")


def walls(road, cloud, step=2.0, reach=5.0):
    """Nearest upright surface left and right of the reference line, m, from the map's own points 0.2 to 1.2 m above the road. NaN: too few points."""
    X = cloud[road.tree.query(cloud[:, :2])[0] < 16]
    s, d, h = road.project(X)
    ok = (h > .2) & (h < 1.2)
    s, d, out = s[ok], d[ok], []
    grid = np.arange(0, road.length, step)
    for sign in (1, -1):
        w = np.full(len(grid), np.nan)
        for i, g in enumerate(grid):
            x = np.sort(sign * d[(np.abs((s - g + road.length / 2) % road.length - road.length / 2) < reach) & (sign * d > .8)])
            if len(x) < 6:
                continue
            n = np.searchsorted(x, x + .5) - np.arange(len(x))
            k = np.flatnonzero(n >= max(5, .3 * n.max()))
            if len(k):
                w[i] = np.median(x[k[0]:k[0] + n[k[0]]])
        good = np.isfinite(w)
        m = median_filter(np.interp(grid, grid[good], w[good], period=road.length), 7, mode="wrap")
        m[~good | (np.abs(w - m) > .6)] = np.nan
        out.append(sign * m)
    return grid, out[0], out[1]


def load(folder, code):
    parts = [np.load(p)["rows"] for p in sorted(folder.glob(f"{code}_?????.npz"))]
    parts = [p for p in parts if len(p)]
    if not parts:
        return None
    r = np.vstack(parts)
    return r[np.unique(np.round(r[:, 0], 3), return_index=True)[1]]


def clean(r, road):
    """Recognised pictures that are also possible: right height, and in line with their neighbours. Columns t, s (unwrapped), d, heading against the line, points."""
    k = r[:, 14] >= LEAST
    q = r[k]
    if len(q) < 8:
        return np.zeros((0, 6)), np.nan
    s, d, h = road.project(q[:, 2:5])
    f = q[:, 5:14].reshape(-1, 3, 3)[:, 2]
    yaw = np.arctan2(f[:, 1], f[:, 0]) - road.heading(s)
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    high = np.median(h)
    ok = (np.abs(h - high) < HEIGHT) & (np.abs(yaw) < 1.2)
    A = np.column_stack([q[:, 0], s, d, yaw, q[:, 14], h])[ok]
    # the rough place says which lap; it is good to a few tens of metres
    A[:, 1] += np.round((q[ok, 16] - A[:, 1]) / road.length) * road.length
    A[:, 1] = np.where(np.abs(q[ok, 16] - A[:, 1]) > road.length / 2, A[:, 1] + np.sign(q[ok, 16] - A[:, 1]) * road.length, A[:, 1])
    keep = np.ones(len(A), bool)
    for _ in range(3):
        B = A[keep]
        bad = np.zeros(len(B), bool)
        for i in range(len(B)):
            a, b = max(0, i - 4), min(len(B), i + 5)
            j = np.array([x for x in range(a, b) if x != i and abs(B[x, 0] - B[i, 0]) < .9])
            if len(j) < 4:
                continue
            x = B[j, 0] - B[i, 0]
            for c, tol in ((1, 1.5), (2, .35)):
                p = np.polyfit(x, B[j, c], 2 if len(j) >= 5 else 1)
                e = np.median(np.abs(np.polyval(p, x) - B[j, c]))
                bad[i] |= abs(p[-1] - B[i, c]) > max(tol, 5 * e)
        if not bad.any():
            break
        keep[np.flatnonzero(keep)[bad]] = False
    return A[keep], float(high)


def table(args):
    """One car as columns."""
    circuit, code, folder, stop = args
    road = street_map.Road.load(circuit.work / "road.npz")
    r = load(folder, code)
    if r is None:
        return code, None
    A, high = clean(r, road)
    end = min(circuit.end(code), stop)
    t = np.arange(0, end, 1 / RATE)
    n = len(t)
    val, basis, reason = np.full((n, 4), np.nan), np.full(n, "gap", object), np.full(n, "", object)
    rough = circuit.place(code, t) * road.length / circuit.length
    if len(A) > 8:
        j = np.searchsorted(A[:, 0], t)
        a, b = np.clip(j - 1, 0, len(A) - 1), np.clip(j, 0, len(A) - 1)
        inside, gap = (j > 0) & (j < len(A)), A[b, 0] - A[a, 0]
        near = np.minimum(np.where(j > 0, np.abs(t - A[a, 0]), 9), np.where(j < len(A), np.abs(A[b, 0] - t), 9))
        u = np.where(gap > 0, (t - A[a, 0]) / np.maximum(gap, 1e-9), 0)
        got = A[a, 1:5] * (1 - u)[:, None] + A[b, 1:5] * u[:, None]
        meas = inside & (near <= NEAR) & (gap <= .5)
        inf = inside & ~meas & (gap <= BRIDGE)
        val[meas | inf] = got[meas | inf]
        basis[meas], basis[inf] = "measured", "inferred"
        spread = np.where(inf, .25 * gap, 0)
    else:
        spread = np.zeros(n)
    none = basis == "gap"
    i = np.clip(np.searchsorted(r[:, 0], t), 0, len(r) - 1)
    i0 = np.maximum(i - 1, 0)
    i = np.where(np.abs(r[i0, 0] - t) < np.abs(r[i, 0] - t), i0, i)
    seen = np.abs(r[i, 0] - t) < .21
    view = r[i, 17].astype(int) if r.shape[1] > 17 else np.full(n, -1)
    words = {-1: "not_consistent", 0: "not_recognised", 1: "rear_camera", 2: "helmet_camera", 3: "other_picture"}
    reason[none] = np.where(seen, np.array([words[v] for v in view], object), "no_picture_processed")[none]
    s = np.where(none, rough, val[:, 0])
    v = np.gradient(s, t) if n > 2 else np.zeros(n)
    v[none | np.roll(none, 1) | np.roll(none, -1)] = np.nan
    sig = np.where(none, np.nan, np.hypot(street.SIGMA * np.sqrt(np.clip(60 / np.maximum(val[:, 3], 1), .5, 3)), spread))
    return code, dict(t=t, s=s, d=val[:, 1] - CAMERA_LEFT * np.cos(np.nan_to_num(val[:, 2])), yaw=val[:, 2], points=val[:, 3], basis=basis, reason=reason, sigma=sig, v=v, height=high,
                      pictures=len(r), used=len(A))


def write(circuit, folder, out, stop=1e9, workers=8, log=print):
    out.mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        tabs = {c: v for c, v in pool.imap_unordered(table, [(circuit, c, folder, stop) for c in circuit.codes]) if v is not None}
    road = street_map.Road.load(circuit.work / "road.npz")
    g, wl, wr = walls(road, np.load(circuit.work / "cloud.npz")["xyz"])
    L, n = road.length, max(len(v["t"]) for v in tabs.values())
    S = np.array([np.r_[v["s"], np.full(n - len(v["s"]), np.nan)] for v in tabs.values()])
    names, manifest = list(tabs), {}
    f = lambda v, p: "" if not np.isfinite(v) else f"{v:.{p}f}"  # noqa: E731
    at = lambda w, s: w[np.round((s % L) / (g[1] - g[0])).astype(int) % len(w)]  # noqa: E731
    for i, (c, r) in enumerate(tabs.items()):
        m = len(r["t"])
        gap = (S[:, :m] - r["s"] + L / 2) % L - L / 2
        gap[i] = np.nan
        k = np.where(np.isfinite(gap), np.abs(gap), 1e9).argmin(0)
        gap, r["other"] = gap[k, np.arange(m)], np.array(names)[k]
        r["gap"], r["lap"] = gap, np.maximum(1, np.floor(r["s"] / L).astype(int) + 1)
        r["left"], r["right"] = at(wl, r["s"]) - r["d"], r["d"] - at(wr, r["s"])
        with (out / f"{c}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            for q in range(m):
                w.writerow((f"{r['t'][q]:.1f}", r["lap"][q], f"{r['s'][q] % L:.2f}", f"{r['s'][q]:.2f}", f(r["d"][q], 3), r["basis"][q], f(r["sigma"][q], 2), f(r["left"][q], 2), f(r["right"][q], 2),
                            f(r["yaw"][q], 4), f(r["v"][q], 1), f(r["points"][q], 0), r["other"][q], f(gap[q], 1), r["reason"][q]))
        why, cnt = np.unique(r["reason"][r["reason"] != ""], return_counts=True)
        manifest[c] = dict(samples=m, camera_height_m=round(r["height"], 3), **{b: round(float(np.mean(r["basis"] == b)), 4) for b in ("measured", "inferred", "gap")},
                           gap_reasons={str(a): round(float(b / m), 4) for a, b in zip(why, cnt)})
    (out / "manifest.json").write_text(json.dumps(dict(session=circuit.key, circuit=circuit.name, rate_hz=RATE, lap_m=L, reference="lateral_offset_m is left of the path of the map's main car", cars=manifest), indent=1))
    np.savez(out / "walls.npz", s=g, left=wl, right=wr)
    log({b: round(float(np.mean(np.concatenate([v["basis"] for v in tabs.values()]) == b)), 4) for b in ("measured", "inferred", "gap")}, "walls known:", np.isfinite(wl).mean().round(2), np.isfinite(wr).mean().round(2), flush=True)
    return tabs


__all__ = ["write", "walls", "table"]
