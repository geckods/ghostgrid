#!/usr/bin/env python3
"""The map for the cameras that look back: backmap.py <session> <folder> <CARlap,CARlap,...> <folder of placed pictures> ... (first folder wins; needs a graphics card)"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ghostgrid import street_backmap as B  # noqa: E402
from ghostgrid import street_drawn as D  # noqa: E402
from ghostgrid import street_flat as F  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402


def placed(folders):
    """({car: placed pictures that can hold a map}, {car: mounting of its camera})."""
    rows, mounts = {}, {}
    for f in folders:
        for p in sorted(Path(f).glob("*_?????.npz")):
            z, code = np.load(p), p.stem[:3]
            r = z["rows"]
            many = r[:, 17] >= 3 if "again" in str(f) else np.ones(len(r), bool)          # there column 17 = pages that agree
            r = r[(r[:, 14] >= 60) & (r[:, 14] > .6 * r[:, 15]) & many]
            rows.setdefault(code, []).append(r)
            if len(r) > 10:
                mounts.setdefault(code, []).append(z["mounting"][:3])
    out = {}
    for c, v in rows.items():
        v = np.vstack(v)
        out[c] = v[np.unique(v[:, 1], return_index=True)[1]]
    return out, {c: np.median(v, 0) for c, v in mounts.items()}


def main():
    c, laps, T = Circuit(sys.argv[1]), sys.argv[3].split(","), time.time()
    q = B.BackMap(c, laps, c.work.parent / sys.argv[2])
    log = lambda *a, **k: print(f"[{time.time() - T:.0f} s]", *a, **k)  # noqa: E731
    ground = F.Ground(c, 1)
    rows, mounts = placed(sys.argv[4:])
    B.extract(q, F.rough(c, ground.road), {k: v[:, 1] for k, v in rows.items()}, log)
    B.begin(q, ground, D.line(c, ground.road), mounts, rows, log)
    B.run(q, log)


if __name__ == "__main__":
    main()
