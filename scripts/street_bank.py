#!/usr/bin/env python3
"""Tables of a session from its picture map, checked and packed into dataset/<name>_2026_race_pointmap/ (no graphics card).
Same steps for every session: tables, clocks of the videos (constant from the speed channel and cars seeing cars, then their slow wander from all witnesses), tables again, checks, situations, score. Where the session file
names tables of the paint method (``paint_tables``; only circuits whose white lines are visible all round), they are tied in and merged first."""
import argparse
import csv
import io
import json
import lzma
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from ghostgrid import circuits, overlap, street_check, street_clock, street_export, street_map, street_merge, street_regimes, street_tie  # noqa: E402

WORKERS = 8
BASES = ("measured", "inferred", "gap")


def packed(path, out, situation, conflict):
    """The table with its last columns: situation, and the car whose body the table puts into this one's (one of the two places is wrong)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    text = io.StringIO()
    w = csv.DictWriter(text, list(rows[0]) + ["situation", "conflict"], lineterminator="\n")
    w.writeheader()
    for i, r in enumerate(rows):
        w.writerow({**r, "situation": situation[i], "conflict": conflict[i]})
    out.write_bytes(lzma.compress(text.getvalue().encode(), preset=6))


def judge(c, folder, inside, skip=None):
    """One folder of tables against the detector: (numbers, {car: situation of every sample}, {car: whom it is in}). J = share of car-time placed x share of checks
    within half a metre; a stopped race is left out, and so is ``skip`` {car: samples that belong to another route}. ``overlap``: two cars in one place."""
    e, names = street_check.checks(c, folder, c.seen)
    e = e[inside(e[:, 0])]
    tabs = {p.stem: street_check.read(p) for p in sorted(folder.glob("???.csv"))}
    length = street_map.Road.load(c.work / "road.npz").length
    said = street_regimes.label(tabs, length, street_regimes.pits(c.key), street_regimes.events(c))
    placed = total = 0
    for k, v in tabs.items():
        w = inside(v["t_s"]) & (said[k] != street_regimes.STOPPED_RACE)
        w &= ~skip[k] if skip else True
        placed, total = placed + int(np.sum((v["basis"] != "gap") & w)), total + int(w.sum())
    share, every = placed / total, street_check.summary(e)
    out = dict(J=round(share * every.get("within_half_m", 0), 4), placed=round(share, 4), all=every, straight_ahead_6_to_22_m=street_check.summary(e[street_check.straight(e)]))
    off = {k: ~inside(v["t_s"]) | np.isin(said[k], (street_regimes.STOPPED_RACE, "pit_lane")) | (skip[k][:len(said[k])] if skip else False) for k, v in tabs.items()}
    out["turned_cars_corrected"] = street_check.summary(street_check.flank(e))
    out["overlap"], clash = overlap.report(tabs, length, off), overlap.marks(tabs, length, off)
    out["stretches"] = {k: street_check.summary(e[w]) for k, w in street_check.stretches(c, e).items()}
    out["by_100_s"] = {int(w) * 100: street_check.summary(e[e[:, 0] // 100 == w]) for w in np.unique(e[:, 0] // 100)}
    cut = {k: {q: x[inside(v["t_s"])] if q != "t_s" else x[inside(x)] for q, x in v.items()} for k, v in tabs.items()}
    out["situations"] = street_regimes.report(cut, {k: said[k][inside(tabs[k]["t_s"])] for k in tabs}, e, names, said)
    return out, said, clash


def merged(c, home, inside):
    """Map and paint as one: writes each alone and the merge as tables in the map's frame. {car: what the final table needs}, their agreement."""
    old = circuits.data(c.facts["paint_tables"])
    R = street_tie.pairs(home / "street", old, c.late)
    from ghostgrid.pipeline import load_track
    road, track = street_map.Road.load(c.work / "road.npz"), load_track(c.key)
    tie = street_tie.fit(R, road.length, c.length, road.line[:, :2], track.point_at)
    np.savez(home / "street" / "tie.npz", **tie)
    rest = np.abs(R[:, 5] - street_tie.apply(tie, R[:, 2], R[:, 3])[1])
    paint = {p.name[:3]: street_merge.rows(p) for p in sorted(old.glob("???.csv*"))}
    out = {}
    for k, b in paint.items():
        p = home / "street" / f"{k}.csv"
        a = street_merge.rows(p) if p.exists() else []
        if not a:
            continue
        m, own = street_merge.merge(a, b, tie, partial(c.late, k))
        _, q = street_merge.merge([dict(r, basis="gap") for r in a], b, tie, partial(c.late, k))             # the paint method alone, in the map's frame
        n, col = len(m["t"]), street_merge.column
        for name, v, z in (("merged", own, m["basis"]), ("paint", q, np.array([r["lateral_basis"] if r["route"] != "pit" else "gap" for r in b[:n]])),
                           ("map", dict(dist=col(a[:n], "dist_m"), d=col(a[:n], "lateral_offset_m"), h=col(a[:n], "heading_rad")), np.array([r["basis"] for r in a[:n]]))):
            (home / name).mkdir(exist_ok=True)
            with open(home / name / f"{k}.csv", "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(("t_s", "dist_m", "lateral_offset_m", "heading_rad", "basis"))
                w.writerows((f"{t:.1f}", f"{x:.3f}", f"{y:.4f}", f"{h:.5f}", g) for t, x, y, h, g in zip(m["t"], v["dist"], v["d"], v["h"], np.where(m["pit"], "gap", z)))
        out[k] = m
    return out, street_merge.lines(paint.values()), dict(moments=len(rest), median_m=round(float(np.median(rest)), 3), within_half_m=round(float(np.mean(rest < .5)), 3), within_0_6_m=round(float(np.mean(rest < .6)), 3))


def before(c, street, out):
    """start.csv.xz: the seconds before t = 0, in the frame of the tables beside it."""
    if not (street / "start.csv").exists():
        return
    with open(street / "start.csv") as f:
        rows = list(csv.DictReader(f))
    if c.facts.get("paint_tables"):
        tie = dict(np.load(street / "tie.npz"))
        s, d = street_tie.apply(tie, street_merge.column(rows, "dist_m"), street_merge.column(rows, "lateral_offset_m"))
        rows = [dict(r, dist_m=f"{x:.2f}", lateral_offset_m=f"{y:.3f}" if np.isfinite(y) else "") for r, x, y in zip(rows, s, d)]
    text = io.StringIO()
    w = csv.DictWriter(text, list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    (out / "start.csv.xz").write_bytes(lzma.compress(text.getvalue().encode(), preset=6))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("session", choices=circuits.names())
    p.add_argument("windows", nargs="?", type=json.loads, help="[[from, to], ...] s: judge only these (the clocks are then not learned again)")
    p.add_argument("out", nargs="?", type=Path)
    a = p.parse_args()
    c = circuits.Circuit(a.session)
    home, out = c.work.parent, a.out or ROOT / "dataset" / f"{c.name}_2026_race_pointmap"
    out.mkdir(parents=True, exist_ok=True)

    def inside(t):
        return np.any([(t >= x) & (t < y) for x, y in a.windows], 0) if a.windows else np.ones(len(t), bool)
    raw = dict(steady=False)
    if not (c.work / "clock.json").exists() or not a.windows:
        with Pool(WORKERS) as pool:
            street_check.first_clocks(c, home / "pose", pool)
        street_export.write(c, home / "pose", home / "street", **raw)
        for _ in range(5):                                       # until nothing moves: with the first corrections more sightings find their car
            most = street_check.clocks(c, home / "street", c.seen)
            street_export.write(c, home / "pose", home / "street", **raw)
            if most < .01:
                break
        street_clock.learn(c, home / "street", c.seen)
    street_export.write(c, home / "pose", home / "street")
    manifest = json.loads((home / "street" / "manifest.json").read_text())
    if c.facts.get("paint_tables"):
        both, edge, agree = merged(c, home, inside)
        pit, score = {k: m["pit"] for k, m in both.items()}, {}
        for name in ("map", "paint", "merged"):
            score[name], said, clash = judge(c, home / name, inside, pit)
        score["map_against_paint"] = agree
        with Pool(WORKERS) as pool:
            pool.starmap(street_merge.write, [(out / f"{k}.csv.xz", m, edge, said[k], clash[k]) for k, m in both.items()])
        for k, m in both.items():
            w = inside(m["t"])
            manifest["cars"][k] = dict(samples=int(w.sum()), **{x: round(float(np.mean(m["basis"][w] == x)), 4) for x in BASES}, source={str(x): round(float(np.mean(m["source"][w] == x)), 4) for x in np.unique(m["source"][w]) if x})
        manifest.update(lap_m=c.length, reference="lateral_offset_m is left of the feed's own line of the lap, as in the paint method's tables, not of the road's middle; where the car is between the white lines: to_left_line_m, to_right_line_m",
                        source=dict(both="picture map and paint method agree within 0.6 m: three parts map, one part paint", map="picture map alone", map_not_paint="the methods disagree by difference_m; the map's value", paint="paint method alone, where it fits the map's path before and after", other_car="no usable picture of its own: seen by the car behind"))
        shown = score["merged"]
    else:
        score, said, clash = judge(c, home / "street", inside)
        with Pool(WORKERS) as pool:
            pool.starmap(packed, [(home / "street" / f"{k}.csv", out / f"{k}.csv.xz", said[k], clash[k]) for k in said])
        shown = score
    before(c, home / "street", out)
    score["grid"] = street_check.ladder(home / "street" / "start.csv", c.lights_t)
    manifest["conflict"] = f"the other car's code where two bodies of {overlap.LONG} x {overlap.WIDE} m would be more than {overlap.DEEP} m in each other: one of the two places is wrong, the table does not know which"
    manifest["clocks"] = json.loads((c.work / "clock.json").read_text())
    (out / "score.json").write_text(json.dumps(score, indent=1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps({k: shown[k] if k != "overlap" else {q: x for q, x in shown[k].items() if q != "longest"} for k in ("J", "placed", "all", "straight_ahead_6_to_22_m", "overlap")} | dict(grid=score["grid"])), flush=True)


if __name__ == "__main__":
    main()
