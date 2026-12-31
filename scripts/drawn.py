#!/usr/bin/env python3
"""Places from the cameras that look back: drawn.py <session> <out folder> <car:from:to[:tilt]> ... -> <out>/<CAR>_<from>.npz (needs a graphics card)
Pictures are compared with drawings of the road and its walls as seen from the front (``surface.py`` and ``walls.py`` first)."""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ghostgrid import street_drawn as D  # noqa: E402
from ghostgrid import street_flat as F  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402


def main():
    c, out = Circuit(sys.argv[1]), Path(sys.argv[2])
    reach = c.facts.get("backward", {}).get("drawing_search_m", 0.0)
    out.mkdir(parents=True, exist_ok=True)
    ground, finders = F.Ground(c, 1), {}
    near, usual = F.rough(c, ground.road), D.line(c, ground.road)
    for job in sys.argv[3:]:
        code, a, b, *tilt = job.split(":")
        a, b, lens, T = float(a), float(b), F.lens_of(sys.argv[1], code), time.time()
        name = out / f"{code}_{int(a):05d}.npz"
        if name.exists():
            continue
        if lens not in finders:
            finders[lens] = D.Finder(ground, lens)
        m = (float(tilt[0]), 0.0, F.HIGH, 0) if tilt else D.mounting(c, code, a, b, finders[lens], near, usual, reach or 6.0)
        first = time.time() - T
        if not np.isfinite(m[0]):
            print(code, int(a), int(b), "nothing recognised", flush=True)
            continue
        r = D.stretch(c, code, a, b, finders[lens], near, m[0], usual, m[1], m[2], reach, step=int(os.environ.get("GHOSTGRID_EVERY", 20)), keep_points=(out.parent / "points" / f"{name.stem}_20.npz", 20) if int(os.environ.get("GHOSTGRID_EVERY", 20)) % 20 == 0 else None)
        np.savez(name, rows=r, mounting=m, lens=lens)
        k = r[:, 14] > 0
        print(code, int(a), int(b), json.dumps(dict(mounting=np.round(m, 4).tolist(), placed=round(float(k.mean()), 3), points=np.percentile(r[k, 14], [10, 50, 90]).tolist() if k.any() else None,
                                                    s=[round(first), round(time.time() - T)])), flush=True)


if __name__ == "__main__":
    main()
