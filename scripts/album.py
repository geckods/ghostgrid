#!/usr/bin/env python3
"""The second look of the cameras that look back: album.py <session> <folder of drawn.py> <out folder> [CAR_00000 ...] -> <out>/<CAR>_<from>.npz (needs a graphics card)
All placed pictures of the first folder are the album; every stretch (or the named ones) is then placed from it. F1GHOST_EVERY = frames between two pictures."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from f1ghost import street_album as A  # noqa: E402
from f1ghost import street_drawn as D  # noqa: E402
from f1ghost import street_flat as F  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402


def main():
    c, src, out, T = Circuit(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), time.time()
    out.mkdir(parents=True, exist_ok=True)
    every = int(os.environ.get("F1GHOST_EVERY", 20))
    ground, finders, data = F.Ground(c, 1), {}, {}
    near, usual, album = F.rough(c, ground.road), D.line(c, ground.road), A.Album(ground)

    def seen(name):
        rows, _, lens = data[name]
        f = np.arange(int(rows[0, 1]), int(rows[-1, 1]) + 1, every)
        return f, A.points(c.video / f"{name.split('_')[0]}.mp4", f, every, finders[lens], src.parent / "points" / f"{name}_{every}.npz")
    for p in sorted(src.glob("*.npz")):
        z = np.load(p)
        data[p.stem] = rows, _, lens = z["rows"], z["mounting"], tuple(float(v) for v in z["lens"])
        if lens not in finders:
            finders[lens] = D.Finder(ground, lens)
        f, v = seen(p.stem)
        r = rows[(rows[:, 14] >= A.LEAST) & np.isin(rows[:, 1], f)]
        k = np.searchsorted(f, r[:, 1])
        if len(r):
            album.add(finders[lens], p.stem.split("_")[0], tuple(x[k] for x in v), r)
        print(p.stem, len(f), "pictures,", len(r), "for the album,", round(time.time() - T), "s", flush=True)
    album.ready()
    for name in sys.argv[4:] or data:
        if (out / f"{name}.npz").exists() or name not in data:
            continue
        T = time.time()
        rows, m, lens = data[name]
        f, v = seen(name)
        r = A.stretch(c, name.split("_")[0], f, rows, v, m, album, finders[lens], near, usual)
        np.savez(out / f"{name}.npz", rows=r, mounting=m, lens=lens)
        k = r[:, 14] > 0
        print(name, json.dumps(dict(drawn=round(float((rows[:, 14] > 0).mean()), 3), placed=round(float(k.mean()), 3), points=np.percentile(r[k, 14], [10, 50, 90]).tolist() if k.any() else None,
                                    seconds=round(time.time() - T))), flush=True)


if __name__ == "__main__":
    main()
