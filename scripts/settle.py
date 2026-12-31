#!/usr/bin/env python3
"""Backward places laid on the forward map: settle.py <session> <folder of album_poses.py> <out folder> [folder of drawn.py ...]"""
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import street_settle  # noqa: E402
from ghostgrid.circuits import Circuit  # noqa: E402

if __name__ == "__main__":
    street_settle.settle(Circuit(sys.argv[1]), sys.argv[2], sys.argv[4:], sys.argv[3])
