#!/usr/bin/env python3
"""Every picture of the cameras that look back against their map (backmap.py): backplace.py <session> <map folder> <folder for album_poses.py> <placed pictures[,...]> <car:from:to> ...
GHOSTGRID_EVERY = frames between two pictures. Only the matching; album_poses.py makes places of it. Needs a graphics card."""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GHOSTGRID_POINTS", "1400")

import numpy as np  # noqa: E402

from backmap import placed  # noqa: E402
from ghostgrid import street_album as A  # noqa: E402
from ghostgrid import street_backmap as B  # noqa: E402
from ghostgrid import street_drawn as D  # noqa: E402
from ghostgrid import street_flat as F  # noqa: E402
from ghostgrid import visual  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402


def points(c, code, f, step, eye, name):
    """As ``street_album.points``, for the smaller but higher pictures of the map."""
    if name.exists():
        z = np.load(name)
        if len(z["frames"]) == len(f) and (z["frames"] == f).all():
            return z["xy"], z["des"], z["score"]
    out = []
    for P in D.blocks(visual.pictures(c.video / f"{code}.mp4", int(f[0]), len(f), step, card=os.environ.get("GHOSTGRID_DECODE", "card") == "card"), 64):
        out.append([v.cpu().numpy().astype(q) for v, q in zip(eye.look(np.array(P)), (np.uint16, np.float16, np.float16))])
    v = [np.concatenate(x) for x in zip(*out)]
    name.parent.mkdir(parents=True, exist_ok=True)
    np.savez(name, frames=f[:len(v[0])], xy=v[0], des=v[1], score=v[2])
    return v


def ahead():
    """``backplace.py <session> points <car:from:to> ...``: only reads the pictures."""
    c, eyes, step = Circuit(sys.argv[1]), {}, int(os.environ.get("GHOSTGRID_EVERY", 20))
    for job in sys.argv[3:]:
        code, a, b = job.split(":")
        T, lens = time.time(), F.lens_of(c.name, code)
        if lens not in eyes:
            eyes[lens] = B.Eye(lens)
        f = frames(c, code, float(a), float(b), step)
        points(c, code, f, step, eyes[lens], c.work.parent / "points720" / f"{code}_{int(float(a)):05d}_{step}.npz")
        print(code, a, b, len(f), "pictures", round(time.time() - T), "s", flush=True)


def frames(c, code, a, b, step):
    first, last = (int(c.frame(code, t - float(c.late(code, t)))) for t in (a, b))
    return np.arange(first + -first % 40, last + 1, step)


def main():
    if sys.argv[2] == "points":
        return ahead()
    c, out, T0 = Circuit(sys.argv[1]), Path(sys.argv[3]), time.time()
    out.mkdir(parents=True, exist_ok=True)
    q, step = B.BackMap(c, [], c.work.parent / sys.argv[2]), int(os.environ.get("GHOSTGRID_EVERY", 20))
    ground = F.Ground(c, 1)
    near, usual, eyes, album = F.rough(c, ground.road), D.line(c, ground.road), {}, B.album(q, ground)
    rows, mounts = placed(sys.argv[4].split(","))
    all_ = np.median(list(mounts.values()), 0) if mounts else B.USUAL_MOUNT
    print(len(album.pages), "pages", round(time.time() - T0), "s", flush=True)
    for job in sys.argv[5:]:
        code, a, b = job.split(":")
        T, lens, name = time.time(), F.lens_of(c.name, code), f"{code}_{int(float(a)):05d}"
        if (out / f"{name}.npz").exists():
            continue
        f = frames(c, code, float(a), float(b), step)
        if lens not in eyes:
            eyes[lens] = B.Eye(lens)
        v = points(c, code, f, step, eyes[lens], c.work.parent / "points720" / f"{name}_{step}.npz")
        f = f[:len(v[0])]
        t, s0, off = A.rough(c, code, f, rows.get(code, np.zeros((0, 27))), near, ground.road)
        m = mounts.get(code, all_)
        z = A.matches(album, eyes[lens], code, t, s0 + off, usual(s0 + off), v, m)
        if z is not None:
            np.savez(out / f"{name}.npz", t=t, f=f, s0=s0, lens=B.lens(q, code), mounting=m, table=album.table, fine=1, **z)
            print(name, len(f), "pictures,", len(np.unique(z["picture"])), "with pages,", round(time.time() - T), "s", flush=True)


if __name__ == "__main__":
    main()
