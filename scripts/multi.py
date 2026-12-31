#!/usr/bin/env python3
"""Several cars' videos and an aerial photo together (docs/log/LATERAL_MULTI.md).

Stages: lights, extract, track, cross, errors, photo, photomap, merge, plot. "all" runs cross to plot on what is already extracted.
"""
import argparse
import json
import os
import sys
import time
from multiprocessing.pool import ThreadPool
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import channels as ch, cross, multi_merge, multi_plot, ortho, refine_map  # noqa: E402

CARS = ("NOR", "VER", "HAD", "ANT", "BOR")
CLEAN = 32


def lights(key):
    path = ch.WORK / "lights.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**{c: ch.find_lights(c) for c in CARS}, **old}))


def extract(key):
    jobs = [(c, lap) for c in CARS for lap in (1, CLEAN)]
    with ThreadPool(3) as pool:
        pool.starmap(lambda c, lap: ch.extract(c, ch.lights(c) - 150, ch.lights(c) + 4250, "lap1") if lap == 1
                     else ch.extract_lap(key, c, lap), jobs, chunksize=1)


def track(key):
    for c in CARS:
        ch.run_car(key, c, recalibrate=c not in ch.calibrations())
        ch.run_car(key, c, recalibrate=False, name=f"lap{CLEAN}")
    for c in ("NOR", "HAD"):
        ch.run_car(key, c, recalibrate=False, dense=True, tag="_dense")


def errors(key):
    *_, info = refine_map.run(key, [(c, n) for n in ("lap1", f"lap{CLEAN}") for c in CARS], rounds=0)
    refine_map.left_out(refine_map.by_place(info["res"], info["length"]))


def photomap(key):
    """Track every car again on the map moved onto the photo's paint, and compare both maps on the same pictures."""
    line, _ = ortho.photo_map(key)
    cars = [(c, n) for n in ("lap1", f"lap{CLEAN}") for c in CARS]
    for c, n in cars:
        if not (ch.WORK / f"track_{c}_{n}_photo.json").exists():
            ch.run_car(key, c, recalibrate=False, name=n, tag="_photo", line=line)
    refine_map.compare_maps(key, cars, line, "_photo")


STAGES = dict(lights=lights, extract=extract, track=track, cross=cross.report, errors=errors,
              photo=ortho.run, photomap=photomap, merge=multi_merge.run, plot=multi_plot.run)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--session", type=int, default=11315)
    a = ap.parse_args()
    for st in list(STAGES)[3:] if a.stage == "all" else [a.stage]:
        t0 = time.time()
        print(f"== {st} ==", flush=True)
        STAGES[st](a.session)
        print(f"   {time.time() - t0:.0f} s", flush=True)
