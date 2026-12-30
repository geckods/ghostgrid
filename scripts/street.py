#!/usr/bin/env python3
"""Position of every car from a 3-D picture map of the circuit (walls, signs, houses, paint). Stages: map, track. Needs the GPU environment."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost import street, street_sfm  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("map", "track"))
    p.add_argument("circuit", choices=("monaco", "austria"))
    p.add_argument("--out", default="pose", help="folder name of the poses")
    p.add_argument("--windows", type=json.loads, help="[[from, to], ...] s; default: the whole race in stretches of 100 s")
    p.add_argument("--cars", type=lambda v: v.split(","))
    p.add_argument("--readers", type=int, default=5)
    a = p.parse_args()
    c = Circuit(a.circuit)
    if a.stage == "map":
        street_sfm.run(street_sfm.Laps(c, c.laps, c.work))
    else:
        w = a.windows or [(t, min(t + 100, e)) for b, e in c.spans for t in range(b, e, 100)]
        street.run(c, c.work.parent / a.out, w, codes=a.cars, readers=a.readers)
