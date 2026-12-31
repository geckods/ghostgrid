#!/usr/bin/env python3
"""The second look of the cameras that look back: album.py <session> <folder of drawn.py> <out folder> [CAR_00000 ...] -> <out>/<CAR>_<from>.npz (needs a graphics card)
This only finds what the pictures have in common; album_poses.py makes places of it. All placed pictures of the first folder are the album; every stretch (or the named ones) is then placed from it. GHOSTGRID_EVERY = frames between two pictures.
GHOSTGRID_SECOND = <folder of album_poses.py>: a second generation. Pictures there that two or more pages placed become pages too, and only what is still without a place is looked
at. GHOSTGRID_CARD=0: on the processor."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

if os.environ.get("GHOSTGRID_CARD") == "0":
    from ghostgrid import nocard  # noqa: E402, F401

from ghostgrid import street_album as A  # noqa: E402
from ghostgrid import street_drawn as D  # noqa: E402
from ghostgrid import street_flat as F  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402


def main():
    c, src, out, T = Circuit(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), time.time()
    out.mkdir(parents=True, exist_ok=True)
    every = int(os.environ.get("GHOSTGRID_EVERY", 20))
    second = Path(os.environ["GHOSTGRID_SECOND"]) if "GHOSTGRID_SECOND" in os.environ else None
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
        if second and (second / "pages.npz").exists():
            continue
        f, v = seen(p.stem)
        r = rows[(rows[:, 14] >= A.LEAST) & np.isin(rows[:, 1], f)]
        if second and (second / p.name).exists():
            q = np.load(second / p.name)["rows"]
            q = q[(q[:, 14] >= 60) & (q[:, 17] >= 2) & (q[:, 14] > .5 * q[:, 15]) & ~np.isin(q[:, 1], r[:, 1])]
            r = np.vstack([r, q])
            r = r[np.argsort(r[:, 1])]
        k = np.searchsorted(f, r[:, 1])
        if len(r):
            album.add(finders[lens], p.stem.split("_")[0], tuple(x[k] for x in v), r)
        print(p.stem, len(f), "pictures,", len(r), "for the album,", round(time.time() - T), "s", flush=True)
    if second and (second / "pages.npz").exists():
        album.load(second / "pages.npz")
    else:
        album.ready().save((second or out) / "pages")                             # pages.npz
    print(len(album.pages), "pages", round(time.time() - T), "s", flush=True)
    for name in sys.argv[4:] or data:
        if (out / f"{name}.npz").exists() or name not in data:
            continue
        T = time.time()
        rows, m, lens = data[name]
        code = name.split("_")[0]
        f, v = seen(name)
        t, s0, off = A.rough(c, code, f, rows, near, ground.road)
        which = None
        if second and (second / f"{name}.npz").exists():                          # what neither the drawing nor the first album placed
            q = np.vstack([rows[:, [1, 14]], np.load(second / f"{name}.npz")["rows"][:, [1, 14]]])
            which = np.flatnonzero(~np.isin(f, q[q[:, 1] >= A.LEAST, 0]))
        z = A.matches(album, finders[lens], code, t, s0 + off, usual(s0 + off), v, m, which=which)
        if z is not None:
            np.savez(out / f"{name}.npz", t=t, f=f, s0=s0, lens=lens, mounting=m, table=album.table, **z)
            print(name, len(f), "pictures,", len(np.unique(z["picture"])), "with pages,", round(time.time() - T), "s", flush=True)


if __name__ == "__main__":
    main()
