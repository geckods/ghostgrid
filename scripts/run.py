#!/usr/bin/env python3
"""Run one stage, or "all" (fetch centerline timeline verify render).

"lateral" and "battle" add the synthetic sideways model; see docs/log/LATERAL.md for what they need.
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

STAGES = dict(fetch=("fetch", "fetch_session"), centerline=("pipeline", "run_centerline"),
              timeline=("pipeline", "run_timeline"), verify=("verify", "run_verify"),
              render=("render", "run_render"), lateral=("lateral", "run_lateral"),
              battle=("battle", "run_battle"))


CORE = ("fetch", "centerline", "timeline", "verify", "render")  # what "all" runs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=[*STAGES, "all"])
    parser.add_argument("--session", type=int, default=11315,
                        help="OpenF1 session_key (default: 2026 Austrian GP)")
    args = parser.parse_args()
    ok = True
    for stage in (CORE if args.stage == "all" else [args.stage]):
        print(f"== {stage} ==", flush=True)
        module, func = STAGES[stage]
        result = getattr(importlib.import_module(f"ghostgrid.{module}"), func)(args.session)
        ok = ok and result is not False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
