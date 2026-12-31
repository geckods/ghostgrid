#!/usr/bin/env python3
"""How far the walls beside the road stand and what is written on them, from the cameras that look forward: walls.py <session> [laps] -> <work>/../surface/walls.npz (graphics card)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from ghostgrid import street_walls  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402

c = Circuit(sys.argv[1])
many = int(sys.argv[2]) if len(sys.argv) > 2 else 10
w = street_walls.build(c, many)
w.update(street_walls.sharp(c, w, many))
np.savez(c.work.parent / "surface" / (sys.argv[3] if len(sys.argv) > 3 else "walls.npz"), **w)
print("written", flush=True)
