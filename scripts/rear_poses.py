#!/usr/bin/env python3
"""Places of the cameras that look back, in the form the tables read: rear_poses.py <session> <folder of drawn.py> [folder of album.py] -> multi/<session>/pose_rear/
A picture counts with ``LEAST`` points that agree; where both know a picture, the one with more points is taken."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ghostgrid.circuits import Circuit  # noqa: E402

LEAST = 40


def main():
    c, folders = Circuit(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
    out = c.work.parent / "pose_rear"
    out.mkdir(exist_ok=True)
    for p in out.glob("*.npz"):
        p.unlink()
    for name in sorted({p.stem for f in folders for p in f.glob("*.npz")}):
        r = np.vstack([np.load(f / f"{name}.npz")["rows"] for f in folders if (f / f"{name}.npz").exists()])
        r = r[r[:, 14] >= LEAST]
        r = r[np.lexsort((-r[:, 14], r[:, 1]))]
        r = r[np.unique(r[:, 1], return_index=True)[1]]
        code = name.split("_")[0]
        q = np.column_stack([r[:, :17], np.full(len(r), -1.0), np.full(len(r), 3.0)])
        q[:, 0] = c.time(code, r[:, 1])                                # the tables add the video's own delay themselves
        np.savez(out / f"{name}.npz", rows=q)
        print(name, len(q))


if __name__ == "__main__":
    main()
