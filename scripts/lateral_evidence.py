#!/usr/bin/env python3
"""Reproduce the measurements quoted in docs/log/LATERAL.md. Read-only apart from its download cache.

Sections run in parallel. "ac" and "raceline" need scripts/ac_align.py to have run.
"""
import contextlib
import io
import itertools
import sys
import urllib.request
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from ghostgrid import fetch  # noqa: E402
from ghostgrid.ac_files import grid_slots, track_edges  # noqa: E402
from ghostgrid.pipeline import load_track  # noqa: E402
from ghostgrid.session import Session, epoch  # noqa: E402
from ghostgrid.timeline import unwrap  # noqa: E402
from ghostgrid.transform import fit_loops, fit_similarity  # noqa: E402

KEY = 11315
RAW = "https://raw.githubusercontent.com/"
SOURCES = {
    "tumftm/tracks_Spielberg.csv": RAW + "TUMFTM/racetrack-database/master/tracks/Spielberg.csv",
    "humanoidsbonn/spielberg.csv": RAW + "HumanoidsBonn/f1-optimization/main/data/split_01/train/spielberg.csv",
    "multiviewer/circuit19_2026.json": "https://api.multiviewer.app/api/v1/circuits/19/2026",
}


def external(name):
    path = fetch.DATA_ROOT / "external" / name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(SOURCES[name], headers={"User-Agent": "ghostgrid/0.1"})
        path.write_bytes(urllib.request.urlopen(req, timeout=60).read())
    return path


def straight_rms(xy):
    xy = xy - xy.mean(0)
    return float(np.sqrt(np.mean((xy @ np.linalg.svd(xy, full_matrices=False)[2][1]) ** 2)))


def cars(session, lo=-5.0, hi=5270.0):
    for d in session.drivers:
        n = d["driver_number"]
        t, xyz = session.location(n)
        keep = (t >= lo) & (t <= min(session.nominal_end(n), hi)) & ~np.all(xyz == 0, axis=1)
        yield n, d["name_acronym"], t[keep], xyz[keep]


def snapped():
    session, track = Session(KEY), load_track(KEY)
    data = list(cars(session))
    cloud = np.vstack([x for *_, x in data])
    s, d = track.project(cloud[:, :2])
    on = np.abs(d) < 5
    sel = on & (s >= 4050) & (s < 4200)
    print(f"main straight, all cars: n={sel.sum()}, RMS from one straight line {straight_rms(cloud[sel, :2]):.3f} m "
          f"(rounding to 0.1 m alone gives {0.1 / np.sqrt(12):.3f} m)")
    grid = [track.project(x[[np.searchsorted(t, -3.0)], :2]) for _, _, t, x in data]
    off = [float(g[1][0]) for g in grid]
    print(f"start grid, {len(off)} cars: feed offsets {min(off):+.2f} to {max(off):+.2f} m")
    along = np.sort([(float(g[0][0]) + track.length / 2) % track.length - track.length / 2 for g in grid])
    fit = np.polyfit(np.arange(len(along)), along, 1)
    print(f"  spacing along track {fit[0]:.2f} m per slot, scatter about that {np.std(along - np.polyval(fit, np.arange(len(along)))):.2f} m")
    slots = grid_slots(KEY, track)
    print(f"  same slots in the game's track model: columns at {np.median(slots[1][::2]):+.1f} and {np.median(slots[1][1::2]):+.1f} m")
    pit = (d < -8) & (s >= 4050) & (s < 4200)
    print(f"pit lane beside the boxes: n={pit.sum()}, RMS from one straight line {straight_rms(cloud[pit, :2]):.3f} m")
    z, spread = cloud[on, 2], []
    bins = (s[on] / 5).astype(int)
    order = np.argsort(bins)
    for g in np.split(order, np.flatnonzero(np.diff(bins[order])) + 1):
        spread.append(np.std(z[g] - np.polyval(np.polyfit(s[on][g] - s[on][g].mean(), z[g], 1), s[on][g] - s[on][g].mean())))
    print(f"height within 5 m of track, slope removed: median spread {np.median(spread):.3f} m")


def older():
    track = load_track(KEY)
    for year, key in ((2023, 9118), (2024, 9550), (2025, 9955)):
        xy = np.array([[r["x"], r["y"]] for r in fetch.load_location(key, 44)], float) / 10
        xy = xy[np.r_[False, np.hypot(*np.diff(xy, axis=0).T) > 1]]
        s, d = track.project(xy)
        on = np.abs(d) < 8
        print(f"{year} Austrian GP, car 44: median distance from the 2026 line {np.median(np.abs(d[on])):.3f} m, "
              f"p95 {np.percentile(np.abs(d[on]), 95):.3f} m (n={on.sum()})")


def relative():
    session, track = Session(KEY), load_track(KEY)
    data = {}
    for _, name, t, x in cars(session):
        s, d = track.project(x[:, :2])
        data[name] = (t, unwrap(s, track.length), d)

    def scatter(t, y, h=5):
        out = []
        for i in range(h, len(t) - h, 7):
            k = np.r_[i - h:i, i + 1:i + h + 1]
            if t[k[-1]] - t[k[0]] < 4:
                out.append(y[i] - np.polyfit(t[k] - t[i], y[k], 2)[2])
        return out
    alone, pair = [], []
    for a, b in itertools.combinations(data.values(), 2):
        n = min(len(a[0]), len(b[0]))
        assert np.array_equal(a[0][:n], b[0][:n]), "cars do not share sample times"
        gap = a[1][:n] - b[1][:n]
        near = (np.abs(gap) < 40) & (a[2][:n] > -8) & (b[2][:n] > -8) & (a[0][:n] > 30)
        edge = np.flatnonzero(np.diff(np.r_[0, near.astype(int), 0]))
        for i, j in zip(edge[::2], edge[1::2]):
            if j - i >= 15:
                alone += scatter(a[0][i:j], a[1][i:j])
                pair += scatter(a[0][i:j], gap[i:j])
    for label, v in (("one car's position", alone), ("gap between two cars", pair)):
        print(f"{label:21s}: single-sample scatter median {np.median(np.abs(v)):.2f} m, "
              f"p95 {np.percentile(np.abs(v), 95):.2f} m (n={len(v)})")


def speed():
    session, dev = Session(KEY), {1: [], 2: [], 3: []}
    for d in session.drivers:
        n = d["driver_number"]
        rows = fetch.get(f"car_data?session_key={KEY}&driver_number={n}")
        t = np.array([epoch(r["date"]) for r in rows]) - session.t0
        v = np.array([r["speed"] for r in rows]) / 3.6
        dist, laps, mine = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))], session.laps[n], []
        for k, lap in laps.items():
            a, parts = session.lap_start(n, k), [lap[f"duration_sector_{i}"] for i in (1, 2, 3)]
            if (k < 3 or None in parts or lap["is_pit_out_lap"] or laps.get(k + 1, {}).get("is_pit_out_lap")
                    or 1700 < a < 1960 or 3740 < a < 3880):  # the two VSC periods
                continue
            mine.append(np.diff(np.interp(np.r_[a, a + np.cumsum(parts)], t, dist)))
        if len(mine) > 15:
            for i, col in enumerate(np.array(mine).T, 1):
                dev[i] += list(col - np.median(col))
    for i, x in dev.items():
        print(f"distance from speed, sector {i}: lap-to-lap scatter {1.4826 * np.median(np.abs(x)):.1f} m (n={len(x)})")
    print(f"signal sought: driving 3 m wider adds {1.5 * np.pi:.1f} m in a 90 deg corner, {3 * np.pi:.1f} m in 180 deg")


def published_raceline():
    track = load_track(KEY)
    h = np.genfromtxt(external("humanoidsbonn/spielberg.csv"), delimiter=",", names=True)
    centre = np.column_stack([h["x_m"], h["y_m"]])
    tan = np.roll(centre, -1, 0) - np.roll(centre, 1, 0)
    tan /= np.hypot(*tan.T)[:, None]
    line = centre + np.column_stack([tan[:, 1], -tan[:, 0]]) * h["d_m"][:, None]
    tf, _, _ = fit_loops(line, track.xy, n=400)
    for _ in range(10):
        s, d = track.project(tf.apply(line))
        tf = fit_similarity(line, track.point_at(s), allow_mirror=tf.mirrored)
    d = np.abs(track.project(tf.apply(line))[1])
    print(f"published 2024/25 'F1 raceline' v our 2026 feed line: median {np.median(d):.2f} m, p95 {np.percentile(d, 95):.2f} m")


def edges():
    track = load_track(KEY)
    grid, left, right = track_edges(KEY, track)
    print(f"game track edges: width median {np.median(left - right):.1f} m; feed line inside them "
          f"{np.mean((left > 0) & (right < 0)) * 100:.1f}% of the lap")
    t = np.loadtxt(external("tumftm/tracks_Spielberg.csv"), delimiter=",")
    tf, _, _ = fit_loops(t[:, :2], track.xy, n=400)
    line = tf.apply(t[:, :2])
    tan = np.roll(line, -1, 0) - np.roll(line, 1, 0)
    tan /= np.hypot(*tan.T)[:, None]
    normal = np.column_stack([-tan[:, 1], tan[:, 0]])
    for label, pts, ours in (("left", line + normal * t[:, 3:4], left), ("right", line - normal * t[:, 2:3], right)):
        s, d = track.project(pts)
        o = np.argsort(s)
        print(f"  {label} edge, game v TUM satellite-derived: median difference "
              f"{np.median(np.abs(np.interp(grid, s[o], d[o], period=track.length) - ours)):.2f} m")


def section(name):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        globals()[name]()
    return f"== {name}\n{buffer.getvalue()}"


if __name__ == "__main__":
    with ProcessPoolExecutor(6) as pool:
        for text in pool.map(section, ("snapped", "older", "relative", "speed", "published_raceline", "edges")):
            print(text)
