#!/usr/bin/env python3
"""Tables of a race from the picture map, checked and packed into dataset/<name>_2026_street/ (no graphics card)."""
import json
import lzma
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from f1ghost import street_check, street_export  # noqa: E402
from f1ghost.circuits import Circuit  # noqa: E402

if __name__ == "__main__":
    c = Circuit(sys.argv[1])
    home = c.work.parent
    street_export.write(c, home / "pose", home / "street")
    e, names = street_check.checks(c, home / "street", home / "net")
    tunnel, near = (e[:, 1] > 1450) & (e[:, 1] < 1950), (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)
    got = dict(all=e, straight_ahead_6_to_22_m=e[near])
    if c.name == "monaco":
        got.update(tunnel=e[tunnel], elsewhere=e[~tunnel])
    got.update({f"t_{int(w) * 100}": e[e[:, 0] // 100 == w] for w in np.unique(e[:, 0] // 100)})
    score = {k: street_check.summary(v) for k, v in got.items()}
    out = ROOT / "dataset" / f"{c.name}_2026_street"
    out.mkdir(parents=True, exist_ok=True)
    (out / "score.json").write_text(json.dumps(score, indent=1))
    (out / "manifest.json").write_text((home / "street" / "manifest.json").read_text())
    for p in sorted((home / "street").glob("???.csv")):
        (out / f"{p.name}.xz").write_bytes(lzma.compress(p.read_bytes(), preset=6))
    print(json.dumps(score["all"]), flush=True)
