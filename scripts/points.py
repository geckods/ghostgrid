#!/usr/bin/env python3
"""Reads the points of the backward pictures ahead of drawn.py and album.py: points.py <session> <car:from:to> ... -> multi/<session>/points/ (decodes on the processor)"""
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
from ghostgrid import visual  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402

STEP, ROUND = 20, 40                              # frames between pictures; the first is a multiple of ROUND, as in street_drawn.stretch


class Eye:
    """Only the part of ``Finder`` that looks."""

    def __init__(self, lens):
        self.points = visual.Points(1024, D.covered(lens), rows=D.H)
    look = D.Finder.look


def main():
    c, eyes = Circuit(sys.argv[1]), {}
    for job in sys.argv[2:]:
        code, a, b = job.split(":")
        T, lens = time.time(), F.lens_of(sys.argv[1], code)
        first, last = (int(c.frame(code, t - float(c.late(code, t)))) for t in (float(a), float(b)))
        first += -first % ROUND
        name = c.work.parent / "points" / f"{code}_{int(float(a)):05d}_{STEP}.npz"
        if name.exists():
            continue
        if lens not in eyes:
            eyes[lens] = Eye(lens)
        f = np.arange(first, first + ((last - first) // ROUND) * ROUND + 1, STEP)
        A.points(c.video / f"{code}.mp4", f, STEP, eyes[lens], name, workers=4)
        print(code, a, b, len(f), "pictures", round(time.time() - T), "s", flush=True)


if __name__ == "__main__":
    main()
