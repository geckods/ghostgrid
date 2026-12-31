#!/usr/bin/env python3
"""Places from the cameras that look back: flat.py <session> <out folder> <car:from:to[:tilt]> ... -> <out>/<CAR>_<from>.npz (needs a graphics card)
The road in the pictures is laid flat and compared with the road from above (``surface.py`` first)."""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from f1ghost import street_flat as F  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402


def tilts(c, code, a, b, grounds, mask, near, lens, reach):
    """The camera's tilt in its mounting: the one with which short samples of the stretch fit best, then what the best of those pictures say themselves."""
    at, best = np.linspace(a + 2, b - 8, 5), None
    for tilt in np.arange(-.04, .0401, .01):
        r = np.vstack([F.stretch(c, code, x, x + 5, grounds, mask, near, lens, tilt, reach=reach) for x in at])
        good = r[:, 23] > np.percentile(r[:, 23], 60)
        v = r[:, 23].mean(), float(np.median(r[good, 18]))
        best = v if best is None or v > best else best
    return best[1]


def main():
    c, out, reach = Circuit(sys.argv[1]), Path(sys.argv[2]), 30.0 if sys.argv[1] == "monaco" else 12.0
    out.mkdir(parents=True, exist_ok=True)
    grounds = F.Ground(c, 2), F.Ground(c, 1)
    near = F.rough(c, grounds[0].road)
    for job in sys.argv[3:]:
        code, a, b, *tilt = job.split(":")
        T, a, b, lens = time.time(), float(a), float(b), F.LENS.get(code, F.USUAL)
        mask = torch.from_numpy(F.covered(lens)).cuda()
        tilt = float(tilt[0]) if tilt else tilts(c, code, a, b, grounds, mask, near, lens, reach)
        first = time.time() - T
        r = F.stretch(c, code, a, b, grounds, mask, near, lens, tilt, reach=reach)
        np.savez(out / f"{code}_{int(a):05d}.npz", rows=r, tilt=tilt, lens=lens)
        good = r[:, 23] > .3
        print(code, int(a), int(b), json.dumps(dict(tilt=round(tilt, 4), likeness=np.round(r[:, 21:25].mean(0), 3).tolist(), good=round(float(good.mean()), 3), alone=round(float(r[:, 28].mean()), 3),
                                                    own=np.round(np.median(r[good][:, 18:21], 0), 4).tolist() if good.any() else None, s=[round(first), round(time.time() - T)])), flush=True)


if __name__ == "__main__":
    main()
