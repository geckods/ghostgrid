#!/usr/bin/env python3
"""The road from above, from the cars' own pictures: surface.py <session> [laps] -> <work>/../surface/surface.npz"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import surface  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402

c = Circuit(sys.argv[1])
surface.build(c, c.work.parent / "surface", many=int(sys.argv[2]) if len(sys.argv) > 2 else 16)
