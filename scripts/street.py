#!/usr/bin/env python3
"""Position of every car from a 3-D picture map of the circuit (walls, signs, houses, paint). What belongs to one session is in sessions/<name>.json
(new one: scripts/session.py). Stages: map (build it), track (every picture of every car), grid (the seconds before t = 0), tunnel and pit (denser maps of their own, only where the
session file names them), watch (cars seen by cars: the independent
check), rear (camera looking back; rejected, see docs/log/RACE_POSITIONS.md), table (no graphics card). Then scripts/street_bank.py."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ghostgrid import circuits, street, street_patch, street_sfm  # noqa: E402


def pieces(spans, step):
    return [(t, min(t + step, e)) for b, e in spans for t in range(int(b), int(e), step)]


def patch(c, name, new, folder, windows, cars, **kw):
    if name not in c.facts:
        print(f"{c.name}: the session file names no {name}; nothing to do")
        return
    if not (c.work / name / "points.npz").exists():
        street_patch.run(new())
    street_patch.track(c, c.work / name, folder, windows, cars, **kw)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("map", "track", "again", "grid", "tunnel", "pit", "watch", "seen", "pairs", "moments", "rear", "table"))
    p.add_argument("session", choices=circuits.names())
    p.add_argument("--out", default="pose", help="folder name of the poses")
    p.add_argument("--windows", type=json.loads, help="[[from, to], ...] s; default: all of the session file's spans in stretches of 100 s")
    p.add_argument("--cars", type=lambda v: v.split(","))
    p.add_argument("--readers", type=int, default=6)
    p.add_argument("--until", type=float, help="again: stop at this time (seconds since 1970)")
    p.add_argument("--dataset", default="out", help="folder for the tables")
    a = p.parse_args()
    c = circuits.Circuit(a.session)
    home = c.work.parent
    if a.stage == "map":
        street_sfm.run(street_sfm.Laps(c, c.laps, c.work))
    elif a.stage == "grid":                                 # the cars standing before the start, and the start itself where t = 0 is later than the lights
        street.run(c, home / (a.out + "_grid"), [(min(-7, int(c.lights_t) - 6), 0)], codes=a.cars, readers=a.readers)
    elif a.stage == "again":                                # pictures not recognised between recognised ones, compared with more of the map
        from ghostgrid import street_again
        street_again.run(c, home / a.out, home / (a.out + "_again"), a.windows or c.spans, a.cars, until=a.until)
    elif a.stage == "tunnel":
        patch(c, "tunnel", lambda: street_patch.tunnel(c), home / "pose_tunnel", a.windows or pieces(c.spans, 300), a.cars)
    elif a.stage == "pit":
        v = street_patch.visits(c)
        patch(c, "pit", lambda: street_patch.pit(c, v), home / "pose_pit", a.windows or c.facts.get("pit", {}).get("windows_s", c.spans), a.cars, step=10, visits=v)
    elif a.stage == "watch":                                # a sample of the race is enough: the start, then 40 s out of every 500
        from ghostgrid import netcars
        spread = [(t, t + 40) for b, e in c.spans for t in range(int(b) + 200, int(e) - 40, 500)]
        netcars.run(c.video, c._lights, c.lights_t, a.windows or [(c.spans[0][0], c.spans[0][0] + 60), *spread], c.net, a.cars or c.codes)
    elif a.stage == "seen":                                 # cars without a place that are in the picture of the car behind, from the finished tables
        from ghostgrid import netcars, street_seen
        from ghostgrid.street_map import Road
        todo = street_seen.jobs(a.dataset, Road.load(c.work / "road.npz").length if not c.facts.get("paint_tables") else c.length)
        print(len(todo), "stretches,", sum(y - x for x, y, _ in todo), "s", flush=True)
        netcars.run(c.video, c._lights, c.lights_t, None, home / "seen", jobs=todo)
    elif a.stage == "pairs":                                # moments when the finished tables have two cars in one place: how far apart does the car behind see them?
        from ghostgrid import netcars, street_pairs
        todo = street_pairs.jobs(a.dataset)
        print(len(todo), "stretches,", sum(y - x for x, y, _ in todo), "s", flush=True)
        netcars.run(c.video, c._lights, c.lights_t, None, home / "pairs", jobs=todo)
    elif a.stage == "moments":                              # all cars' pictures around the moments that are filmed (data/moments.json): the car ahead, for the distances between cars
        from ghostgrid import netcars
        M = [m["t_s"] for m in json.loads((ROOT / "data" / "moments.json").read_text())["moments"] if m["race"] == c.name]
        netcars.run(c.video, c._lights, c.lights_t, [(max(0, x - 6), y + 6) for x, y in M], home / "moments", a.cars or c.codes)
    elif a.stage == "rear":                                 # pictures of the camera that looks back, where the others found nothing
        front = home / a.out
        street.run(c, front.parent / (front.name + "_rear"), None, readers=a.readers, map_path=c.work / "rear" / "points.npz", back=True, jobs=street.empty(front))
    elif a.stage == "table":
        from ghostgrid import street_export
        street_export.write(c, home / a.out, Path(a.dataset))
    else:
        street.run(c, home / a.out, a.windows or pieces(c.spans, 100), codes=a.cars, readers=a.readers)
