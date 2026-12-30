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

from f1ghost import sightings, street_check, street_export, street_map, street_regimes, street_tie  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402


def packed(path, out, regime=None, tie=None):
    """The table with its last column (situation), and tied to the feed's lap and the white lines when ``tie`` is given."""
    with open(path) as f:
        rows = list(csv.DictReader(f))
    if tie is not None:
        dist, d = (np.array([float(r[k] or "nan") for r in rows]) for k in ("dist_m", "lateral_offset_m"))
        dist, d = street_tie.apply(tie, dist, d)
        F = float(tie["feed"])
        for r, a, b in zip(rows, dist, d):
            r.update(s_m=f"{a % F:.2f}", dist_m=f"{a:.2f}", lap=max(1, int(a // F) + 1), lateral_offset_m=f"{b:.3f}" if np.isfinite(b) else "")
    text = io.StringIO()
    w = csv.DictWriter(text, list(rows[0]) + (["situation"] if regime is not None else []), lineterminator="\n")
    w.writeheader()
    for i, r in enumerate(rows):
        w.writerow({**r, "situation": regime[i]} if regime is not None else r)
    out.write_bytes(lzma.compress(text.getvalue().encode(), preset=6))


if __name__ == "__main__":
    c = Circuit(sys.argv[1])
    home, monaco = c.work.parent, c.name == "monaco"
    out = ROOT / "dataset" / f"{c.name}_2026_street"
    out.mkdir(parents=True, exist_ok=True)
    street_export.write(c, home / "pose", home / "street")
    e, names = street_check.checks(c, home / "street", home / "net" if monaco else sightings.FOLDER / "sightings_net.json")
    near = (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)
    got = dict(all=e, straight_ahead_6_to_22_m=e[near])
    if monaco:
        tunnel = (e[:, 1] > 1450) & (e[:, 1] < 1950)
        got.update(tunnel=e[tunnel], elsewhere=e[~tunnel])
    got.update({f"t_{int(w) * 100}": e[e[:, 0] // 100 == w] for w in np.unique(e[:, 0] // 100)})
    score = {k: street_check.summary(v) for k, v in got.items()}
    tabs = {p.stem: street_check.read(p) for p in sorted((home / "street").glob("???.csv"))}
    manifest = json.loads((home / "street" / "manifest.json").read_text())
    basis = np.concatenate([v["basis"] for v in tabs.values()])
    regimes, tie = {}, None
    if monaco:
        regimes = street_regimes.label(tabs, street_map.Road.load(c.work / "road.npz").length)
        score["situations"] = street_regimes.report(tabs, regimes, e, names)
        racing = np.concatenate([regimes[k] for k in tabs]) != "stopped_race"
        basis = basis[racing]
    else:
        R = street_tie.pairs(home / "street", ROOT / "dataset" / "austria_2026_race")
        tie = street_tie.fit(R, street_map.Road.load(c.work / "road.npz").length, c.length)
        np.savez(home / "street" / "tie.npz", **tie)
        rest = R[:, 5] - street_tie.apply(tie, R[:, 2], R[:, 3])[1]
        score["against_the_paint_method"] = dict(moments=len(rest), median_m=round(float(np.median(np.abs(rest))), 3), within_half_m=round(float(np.mean(np.abs(rest) < .5)), 3))
        manifest.update(reference="lateral_offset_m is left of the middle between the white lines, s_m on the feed's lap, both by the paint method's tables", lap_m=c.length)
    placed = float(np.mean(basis != "gap"))
    score["J"] = dict(J=round(placed * score["all"]["within_half_m"], 4), placed=round(placed, 4), within_half_m=score["all"]["within_half_m"], note="placed: share of car-time, red flag left out")
    (out / "score.json").write_text(json.dumps(score, indent=1))
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for k in tabs:
        packed(home / "street" / f"{k}.csv", out / f"{k}.csv.xz", regimes.get(k), tie)
    print(json.dumps(dict(J=score["J"], all=score["all"], paint=score.get("against_the_paint_method"))), flush=True)
