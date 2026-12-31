#!/usr/bin/env python3
"""Measure one car's sideways position from its onboard video. Stages: map track check merge render, or all; also calibrate, controls."""
import argparse
import importlib
import os
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one process per core instead
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
STAGES = dict(map=("line_map", "build"), calibrate=("onboard_check", "run_calibrate"),
              track=("onboard_track", "run_track"), check=("onboard_check", "run_check"),
              controls=("onboard_check", "run_controls"),
              merge=("onboard_merge", "run_merge"), render=("onboard_render", "run_render"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument("--session", type=int, default=11315)
    a = ap.parse_args()
    for st in ("map", "track", "check", "merge", "render") if a.stage == "all" else [a.stage]:
        t0 = time.time()
        print(f"== {st} ==", flush=True)
        module, func = STAGES[st]
        getattr(importlib.import_module(f"ghostgrid.{module}"), func)(a.session)
        print(f"   {time.time() - t0:.0f} s", flush=True)
