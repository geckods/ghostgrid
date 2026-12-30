#!/usr/bin/env python3
"""Position of every car from a 3-D picture map of the circuit (walls, signs, houses, paint). Stages: map, track, rear (camera looking back), pit, tunnel (Monaco's own map of the tunnel, then the pictures in it), table (no GPU)."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost import street, street_patch, street_sfm  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("map", "track", "tunnel", "rear", "pit", "table"))
    p.add_argument("circuit", choices=("monaco", "austria"))
    p.add_argument("--out", default="pose", help="folder name of the poses")
    p.add_argument("--windows", type=json.loads, help="[[from, to], ...] s; default: the whole race in stretches of 100 s")
    p.add_argument("--cars", type=lambda v: v.split(","))
    p.add_argument("--readers", type=int, default=6)
    p.add_argument("--dataset", default="out", help="folder for the tables")
    a = p.parse_args()
    c = Circuit(a.circuit)
    if a.stage == "map":
        street_sfm.run(street_sfm.Laps(c, c.laps, c.work))
    elif a.stage == "tunnel":
        home = c.work / "tunnel"
        if not (home / "points.npz").exists():
            street_patch.run(street_patch.Patch(c, ["HAM31", "OCO11", "HAD64", "ALO26", "HUL14", "PIA30", "LIN40", "COL20", "PER35", "ALB60", "RUS45"], home, (1330., 2060.), (1430., 1970.)))
        street_patch.track(c, home, c.work.parent / "pose_tunnel", a.windows or [(t, min(t + 300, e)) for b, e in c.spans for t in range(b, e, 300)], a.cars)
    elif a.stage == "pit":
        from f1ghost import street_regimes
        v = {k: [x for x in p if x[1] - x[0] < 120] for k, p in street_regimes.pits().items()}       # not the red flag
        if not (c.work / "pit" / "points.npz").exists():
            street_patch.run(street_patch.pit(c, v))
        street_patch.track(c, c.work / "pit", c.work.parent / "pose_pit", [(-1, 5520), (7700, 8800)], a.cars, step=10, visits=v)
    elif a.stage == "rear":                                 # pictures of the camera that looks back, where the others found nothing
        front = c.work.parent / a.out
        street.run(c, front.parent / (front.name + "_rear"), None, readers=a.readers, map_path=c.work / "rear" / "points.npz", back=True, jobs=street.empty(front))
    elif a.stage == "table":
        from f1ghost import street_export
        street_export.write(c, c.work.parent / a.out, Path(a.dataset))
    else:
        w = a.windows or [(t, min(t + 100, e)) for b, e in c.spans for t in range(b, e, 100)]
        street.run(c, c.work.parent / a.out, w, codes=a.cars, readers=a.readers)
