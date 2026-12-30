#!/usr/bin/env python3
"""Tables of a race from the picture maps, checked and packed into dataset/<name>_2026_street/ (no graphics card).
Austria: also tied to the white lines, by the paint method's tables in dataset/austria_2026_race/."""
import csv
import io
import json
import lzma
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from f1ghost import sightings, street_check, street_export, street_map, street_merge, street_regimes, street_tie  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402


def packed(path, out, regime):
    """The table with its last column (situation)."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    text = io.StringIO()
    w = csv.DictWriter(text, list(rows[0]) + ["situation"], lineterminator="\n")
    w.writeheader()
    for i, r in enumerate(rows):
        w.writerow({**r, "situation": regime[i]})
    out.write_bytes(lzma.compress(text.getvalue().encode(), preset=6))


def austria(c, home, out, windows=None):
    """Both methods as one table, checked by the same detector: each alone, and merged."""
    old = ROOT / "dataset" / "austria_2026_race"
    L = street_map.Road.load(c.work / "road.npz").length
    late = c.clock
    R = street_tie.pairs(home / "street", old, late)
    tie = street_tie.fit(R, L, c.length)
    np.savez(home / "street" / "tie.npz", **tie)
    rest = R[:, 5] - street_tie.apply(tie, R[:, 2], R[:, 3])[1]
    paint = {p.name[:3]: street_merge.rows(p) for p in sorted(old.glob("???.csv.xz"))}
    edge = street_merge.lines(paint.values())
    inside = lambda t: np.any([(t >= a) & (t < b) for a, b in windows], 0) if windows else np.ones(len(t), bool)  # noqa: E731
    share, source, basis = {}, {}, {}
    for name in ("map", "paint", "merged"):
        (home / name).mkdir(exist_ok=True)
    for k, b in paint.items():
        a = street_merge.rows(home / "street" / f"{k}.csv") if (home / "street" / f"{k}.csv").exists() else []
        if not a:
            continue
        m, own = street_merge.merge(a, b, tie, late.get(k, 0.0))
        no = [dict(r, basis="gap") for r in a]
        _, q = street_merge.merge(no, b, tie, late.get(k, 0.0))                       # the paint method alone, in the map's frame
        w = inside(m["t"])
        n = len(w)
        sets = dict(merged=(own, m["basis"]), paint=(q, np.array([r["lateral_basis"] if r["route"] != "pit" else "gap" for r in b[:n]])),
                    map=(dict(dist=street_merge.column(a[:n], "dist_m"), d=street_merge.column(a[:n], "lateral_offset_m"), h=street_merge.column(a[:n], "heading_rad")), np.array([r["basis"] for r in a[:n]])))
        for name, (v, z) in sets.items():
            z = np.where(m["pit"], "gap", z)                         # another route, not judged here
            share.setdefault(name, []).append((np.sum((z != "gap") & w), np.sum(w & ~m["pit"])))
            with open(home / name / f"{k}.csv", "w", newline="") as f:
                q2 = csv.writer(f)
                q2.writerow(("t_s", "dist_m", "lateral_offset_m", "heading_rad", "basis"))
                q2.writerows((f"{t:.1f}", f"{x:.3f}", f"{y:.4f}", f"{h:.5f}", g) for t, x, y, h, g in zip(m["t"], v["dist"], v["d"], v["h"], z))
        if w.any():
            source[k], basis[k] = m["source"][w], m["basis"][w]
        street_merge.write(out / f"{k}.csv.xz", m, edge)
    score = {}
    for name in share:
        e, _ = street_check.checks(c, home / name, sightings.FOLDER / "sightings_net.json")
        e = e[inside(e[:, 0])]
        q, (x, y) = street_check.summary(e), np.sum(share[name], 0)
        near = (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)
        score[name] = dict(J=round(float(x / y * q["within_half_m"]), 4), placed=round(float(x / y), 4), **q, straight_ahead_6_to_22_m=street_check.summary(e[near]))
        print(name, json.dumps(score[name]), flush=True)
    score["map_against_paint"] = dict(moments=len(rest), median_m=round(float(np.median(np.abs(rest))), 3), within_half_m=round(float(np.mean(np.abs(rest) < .5)), 3), within_0_6_m=round(float(np.mean(np.abs(rest) < .6)), 3))
    print(json.dumps(score["map_against_paint"]))
    cars = {k: dict(samples=len(v), **{x: round(float(np.mean(basis[k] == x)), 4) for x in ("measured", "inferred", "gap")}, source={str(x): round(float(np.mean(v == x)), 4) for x in np.unique(v) if x}) for k, v in source.items()}
    (out / "score.json").write_text(json.dumps(score, indent=1))
    (out / "manifest.json").write_text(json.dumps(dict(session=c.key, circuit=c.name, rate_hz=10, lap_m=c.length, reference="lateral_offset_m is left of the middle between the white lines; on route pit, of the track's middle as in austria_2026_race",
                                                       clocks=json.loads((c.work / "clock.json").read_text()), source=dict(both="mean of picture map and paint method, which agree within 0.6 m", map="picture map alone", map_not_paint="the methods disagree by difference_m; the map's value", paint="paint method alone"), cars=cars), indent=1))


if __name__ == "__main__":
    c = Circuit(sys.argv[1])
    home, monaco = c.work.parent, c.name == "monaco"
    out = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "dataset" / f"{c.name}_2026_street"
    out.mkdir(parents=True, exist_ok=True)
    street_export.write(c, home / "pose", home / "street")
    if not (c.work / "clock.json").exists() or len(sys.argv) < 3:          # the videos' clocks, then the tables with them
        for _ in range(2):
            street_check.clocks(c, home / "street", home / "net" if monaco else sightings.FOLDER / "sightings_net.json")
            street_export.write(c, home / "pose", home / "street")
    if not monaco:
        austria(c, home, out, json.loads(sys.argv[2]) if len(sys.argv) > 2 else None)
        sys.exit()
    e, names = street_check.checks(c, home / "street", home / "net")
    near = (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)
    got = dict(all=e, straight_ahead_6_to_22_m=e[near])
    tunnel = (e[:, 1] > 1450) & (e[:, 1] < 1950)
    got.update(tunnel=e[tunnel], elsewhere=e[~tunnel])
    got.update({f"t_{int(w) * 100}": e[e[:, 0] // 100 == w] for w in np.unique(e[:, 0] // 100)})
    score = {k: street_check.summary(v) for k, v in got.items()}
    tabs = {p.stem: street_check.read(p) for p in sorted((home / "street").glob("???.csv"))}
    manifest = json.loads((home / "street" / "manifest.json").read_text())
    basis = np.concatenate([v["basis"] for v in tabs.values()])
    regimes = street_regimes.label(tabs, street_map.Road.load(c.work / "road.npz").length)
    score["situations"] = street_regimes.report(tabs, regimes, e, names)
    racing = np.concatenate([regimes[k] for k in tabs]) != "stopped_race"
    basis = basis[racing]
    placed = float(np.mean(basis != "gap"))
    score["J"] = dict(J=round(placed * score["all"]["within_half_m"], 4), placed=round(placed, 4), within_half_m=score["all"]["within_half_m"], note="placed: share of car-time, red flag left out")
    (out / "score.json").write_text(json.dumps(score, indent=1))
    manifest["clocks"] = json.loads((c.work / "clock.json").read_text())
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for k in tabs:
        packed(home / "street" / f"{k}.csv", out / f"{k}.csv.xz", regimes[k])
    print(json.dumps(dict(J=score["J"], all=score["all"])), flush=True)
