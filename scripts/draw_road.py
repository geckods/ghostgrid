#!/usr/bin/env python3
"""The measured road as a drawing, for films that hold nothing of the videos: draw_road.py <scene>   (after scripts/scene.py <scene> ... game). Then ac_film.py ... --drawn"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import ac_film, circuits, drawn_road, fetch  # noqa: E402

name = sys.argv[1]
c = circuits.Circuit(name)
folder, tracks = fetch.DATA_ROOT / "scene" / name, ac_film.GAME / "content/tracks"
drawn_road.scene(folder, float(np.load(c.work.parent / "surface" / "surface.npz")["cell"]), c.facts["scene"].get("asphalt", 98))
track = c.facts["scene"]["track"]
print(track + "_drawn", drawn_road.track(tracks / (track + "_measured"), folder, tracks / (track + "_drawn")), "pieces of road")
