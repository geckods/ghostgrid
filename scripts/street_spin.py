#!/usr/bin/env python3
"""Cars that spin, followed in their own pictures (ghostgrid/street_spin.py; needs the graphics card, about 40 s a car): street_spin.py <session> [CAR ...]. Then scripts/street_bank.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import street_map, street_spin  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402

c = Circuit(sys.argv[1])
street_spin.run(c, street_map.Road.load(c.work / "road.npz"), sys.argv[2:] or None)
