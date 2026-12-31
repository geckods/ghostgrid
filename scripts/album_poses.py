#!/usr/bin/env python3
"""Places of the backward pictures from what album.py found: album_poses.py <session> <folder of drawn.py[,another]> <folder of album.py> <out folder> [CAR_00000 ...] (processor only)"""
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from f1ghost import street_album as A  # noqa: E402
from f1ghost import street_map  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402

LIMIT = {"monaco": 25.0, "azerbaijan": 14.0, "austria": 14.0}                          # m a picture may lie from its expected place along the road


def main():
    c, drawn, src, out = Circuit(sys.argv[1]), [Path(p) for p in sys.argv[2].split(",")], Path(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    road = street_map.frame(c.work)
    with ProcessPoolExecutor(int(os.environ.get("F1GHOST_JOBS", 8))) as pool:
        for p in sorted(src.glob("*.npz")):
            if p.stem == "pages" or sys.argv[5:] and p.stem not in sys.argv[5:]:
                continue
            T, z = time.time(), np.load(p)
            z = {k: z[k] for k in z.files}
            rows = [np.load(x)["rows"] for f in drawn for x in sorted(f.glob(p.stem[:3] + "_?????.npz"))]        # all of this car: a constant step beyond them
            old = np.vstack([r[r[:, 14] >= 40] for r in rows]) if rows else np.zeros((0, 27))
            old = old[np.argsort(old[:, 0])]
            old = old[(old[:, 0] >= z["t"][0] - 5) & (old[:, 0] <= z["t"][-1] + 5)]
            off, limit = 0 * z["t"], LIMIT.get(sys.argv[1], 8.0)
            if len(old):                                                           # how far the rough place is off, from the pictures the drawing placed
                o = (road.project(old[:, 2:5])[0] - np.interp(old[:, 0], z["t"], z["s0"]) + road.length / 2) % road.length - road.length / 2
                off = np.interp(z["t"], old[:, 0], o)
            r = A.way(z["t"], z["f"], z["s0"], A.poses(z, tuple(z["lens"]), pool, road.length, off, limit, fine=dict(side=.1, up=.07, px=2.0) if "fine" in z else None), road, sure=(100, .6) if "fine" in z else None)
            np.savez(out / p.name, rows=r, mounting=z["mounting"], lens=z["lens"])
            k = r[:, 14] >= 40
            print(p.stem, "placed %.3f" % k.mean(), "points", np.percentile(r[k, 14], [10, 50, 90]).round() if k.any() else None, "agree %.2f" % np.median(r[k, 14] / r[k, 15]) if k.any() else "",
                  round(time.time() - T), "s", flush=True)


if __name__ == "__main__":
    main()
