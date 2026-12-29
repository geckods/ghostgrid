#!/usr/bin/env python3
"""Whole race, every car. Stages: calibrate, pit, track, rear, refine, sightings, read, export. Each skips what is already on disk."""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost import pitlane, race, race_cameras, race_export, race_rear, race_refine, race_score, sightings  # noqa: E402


def export(key, tag):
    rows = [r for r in json.loads((sightings.FOLDER / "sightings.json").read_text()) if r[6] > 45]
    tabs, tr = race_export.assemble(key, tag)
    result, _, checks = race_score.objective(key, tag, tr=tr, rows=rows)
    race_export.write(key, tabs)
    regimes = race_export.regimes(tabs, checks)
    out = race_export.output_dir(key) / "positions"
    (out / "score.json").write_text(json.dumps(dict(tag=tag, **result, regimes=regimes), indent=1))
    (out / "checks.json").write_text(json.dumps(checks))


def rear(key, workers):
    if not race_rear.SAVED.exists():
        race_rear.calibrate_all(key, workers=workers)
    race_rear.run(key, workers=workers)
    if race_rear.settle(key):                    # angles from the whole race; then once more with them
        race_rear.run(key, workers=workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "pit", "track", "rear", "refine", "sightings", "read", "export"))
    p.add_argument("--session", type=int, default=11315)
    p.add_argument("--tag", default="m1", help="name of the set of candidate poses")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    {"calibrate": lambda: race_cameras.run(a.session, a.workers), "pit": lambda: pitlane.run(a.session, workers=a.workers),
     "track": lambda: race.run(a.session, a.tag, a.workers), "rear": lambda: rear(a.session, a.workers), "refine": lambda: race_refine.run(a.session, "m1", "r1", a.workers), "sightings": lambda: sightings.grab_all(a.session, min(a.workers, 6)),
     "read": lambda: sightings.read_all(a.workers), "export": lambda: export(a.session, a.tag)}[a.stage]()
