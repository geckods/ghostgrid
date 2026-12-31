#!/usr/bin/env python3
"""Whole race, every car. Stages: calibrate, pit, track, rear, refine, sightings, read, others, export. Each skips what is already on disk."""
import argparse
import json
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import pitlane, race, race_cameras, race_export, race_other, race_rear, race_refine, race_score, sightings  # noqa: E402


def export(key, tag):
    """The dataset, its manifest, the regime report and the score. The newer judge (``netcars.py``) is used when it has been run."""
    net, old = sightings.FOLDER / "sightings_net.json", sightings.FOLDER / "sightings.json"
    others = race.RACE / race_other.FOLDER
    tabs, tr = race_export.assemble(key, tag, others=others if (others / "DONE").exists() else None)
    out = race_export.output_dir(key) / "positions"
    out.mkdir(exist_ok=True)
    result = {}
    for name, path in (("tyres", old), ("net", net)):
        if path.exists():
            rows = [r for r in json.loads(path.read_text()) if name == "net" or r[6] > 45]
            result[name], _, checks = race_score.objective(key, tag, tr=tr, rows=rows)
    race_export.write(key, tabs)
    regimes = race_export.regimes(tabs, checks)
    (out / "score.json").write_text(json.dumps(dict(tag=tag, judges=result, regimes=regimes), indent=1))
    (out / "checks.json").write_text(json.dumps(checks))
    with (out / "tables.pkl").open("wb") as fh:
        pickle.dump(tabs, fh)


def others(key):
    """Ten pictures a second from cars that follow a car without a position (after ``export``). Needs the GPU environment."""
    from ghostgrid import channels, netcars
    tabs = pickle.loads((race_export.output_dir(key) / "positions" / "tables.pkl").read_bytes())
    jobs = race_other.wanted(key, tabs)
    print(len(jobs), "parts of 20 s", flush=True)
    netcars.run(channels.SOURCE, json.loads((channels.WORK / "lights.json").read_text()), channels.LIGHTS_T, [], race.RACE / race_other.FOLDER, jobs=jobs)


def rear(key, workers):
    if not race_rear.SAVED.exists():
        race_rear.calibrate_all(key, workers=workers)
    race_rear.run(key, workers=workers)
    if race_rear.settle(key):                    # angles from the whole race; then once more with them
        race_rear.run(key, workers=workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("calibrate", "pit", "track", "rear", "refine", "sightings", "read", "others", "export"))
    p.add_argument("--session", type=int, default=11315)
    p.add_argument("--tag", default="m1", help="name of the set of candidate poses")
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args()
    {"calibrate": lambda: race_cameras.run(a.session, a.workers), "pit": lambda: pitlane.run(a.session, workers=a.workers),
     "track": lambda: race.run(a.session, a.tag, a.workers), "rear": lambda: rear(a.session, a.workers), "refine": lambda: race_refine.run(a.session, "m1", "r1", a.workers), "sightings": lambda: sightings.grab_all(a.session, min(a.workers, 6)),
     "read": lambda: sightings.read_all(a.workers), "others": lambda: others(a.session), "export": lambda: export(a.session, a.tag)}[a.stage]()
