#!/usr/bin/env python3
"""Places of the backward pictures from what album.py found: album_poses.py <session> <folder of album.py> <out folder> [CAR_00000 ...] (processor only)"""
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


def main():
    c, src, out = Circuit(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    road = street_map.frame(c.work)
    with ProcessPoolExecutor(int(os.environ.get("F1GHOST_JOBS", 8))) as pool:
        for p in sorted(src.glob("*.npz")):
            if p.stem == "pages" or sys.argv[4:] and p.stem not in sys.argv[4:]:
                continue
            T, z = time.time(), np.load(p)
            z = {k: z[k] for k in z.files}
            r = A.way(z["t"], z["f"], z["s0"], A.poses(z, tuple(z["lens"]), pool), road)
            np.savez(out / p.name, rows=r, mounting=z["mounting"], lens=z["lens"])
            k = r[:, 14] >= 40
            print(p.stem, "placed %.3f" % k.mean(), "points", np.percentile(r[k, 14], [10, 50, 90]).round() if k.any() else None, "agree %.2f" % np.median(r[k, 14] / r[k, 15]) if k.any() else "",
                  round(time.time() - T), "s", flush=True)


if __name__ == "__main__":
    main()
