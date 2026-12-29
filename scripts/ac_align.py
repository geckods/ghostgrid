#!/usr/bin/env python3
"""Fit our OpenF1-frame reference line onto an Assetto Corsa AI spline (read-only).

The .ai layout assumed here is the community-documented one, not an official spec:
int32 version, count, lapTime, sampleCount; then count * (float x, y, z, length; int32 id).
"""
import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost.pipeline import load_timeline, load_track  # noqa: E402
from f1ghost.session import Session, output_dir  # noqa: E402
from f1ghost.transform import fit_loops, fit_similarity  # noqa: E402

AC_TRACK = Path("/mnt/data/SteamLibrary/steamapps/common/assettocorsa/content/tracks/"
                "ks_red_bull_ring/layout_gp")


def read_spline(path):
    with open(path, "rb") as fh:
        version, count, _, _ = struct.unpack("<4i", fh.read(16))
        rec = np.frombuffer(fh.read(20 * count), dtype=[("p", "<f4", 3), ("len", "<f4"), ("id", "<i4")])
    assert np.all(np.diff(rec["len"]) >= 0), "unexpected .ai layout"
    return version, rec["p"].astype(float), float(rec["len"][-1])


def nearest(points, line):
    return np.array([np.min(np.hypot(*(line - p).T)) for p in points])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--session", type=int, default=11315)
    parser.add_argument("--track", type=Path, default=AC_TRACK)
    args = parser.parse_args()
    track = load_track(args.session)
    version, xyz, length = read_spline(args.track / "ai" / "fast_lane.ai")
    plan = xyz[:, [0, 2]]  # AC is y-up, so the ground plane is x/z
    tf, rms, reverse = fit_loops(track.xy, plan, n=2000)

    # phase-independent refinement: pair each point with its nearest spline point
    dense = np.column_stack([np.interp(np.linspace(0, 1, 20000), np.linspace(0, 1, len(plan) + 1),
                                       np.r_[plan[:, i], plan[0, i]]) for i in (0, 1)])
    for _ in range(20):
        moved = tf.apply(track.xy)
        pair = np.array([dense[np.argmin(np.sum((dense - p) ** 2, axis=1))] for p in moved])
        tf = fit_similarity(track.xy, pair, allow_mirror=tf.mirrored)
    dist = nearest(tf.apply(track.xy), dense)
    print(f"spline version {version}, {len(plan)} points, {length:.1f} m; ours {track.length:.1f} m")
    print(f"scale {tf.scale:.5f}  rotation {tf.angle_deg:.2f} deg  mirrored {tf.mirrored}  "
          f"direction reversed {reverse}  translation {np.round(tf.translation, 2).tolist()}")
    print(f"line-to-spline distance: median {np.median(dist):.2f} m, p95 {np.percentile(dist, 95):.2f} m, "
          f"max {dist.max():.2f} m (index-paired rms before refinement {rms:.2f} m)")

    start = tf.apply(track.point_at(0.0))
    i = int(np.argmin(np.hypot(*(plan - start).T)))
    print(f"our s=0 is nearest spline point {i} of {len(plan)}, "
          f"{np.hypot(*(plan[i] - start)):.1f} m away")

    _, pit_xyz, _ = read_spline(args.track / "ai" / "pit_lane.ai")
    session = Session(args.session)
    pit = []
    for drv in session.drivers:
        _, d, off = load_timeline(args.session, drv["name_acronym"])
        sel = np.nan_to_num(off) < -12
        pit.append(track.point_at(d[sel], off[sel]))
    pit = tf.apply(np.vstack(pit))[::10]
    gap = nearest(pit, pit_xyz[:, [0, 2]])
    print(f"independent check, pit-lane positions vs pit_lane.ai (not used in the fit): "
          f"n={len(pit)} median {np.median(gap):.2f} m, p95 {np.percentile(gap, 95):.2f} m")
    result = dict(scale=tf.scale, rotation=tf.rotation.tolist(), translation=tf.translation.tolist(),
                  median_m=float(np.median(dist)), max_m=float(dist.max()), source=str(args.track))
    (output_dir(args.session) / "ac_transform.json").write_text(json.dumps(result, indent=1))
    print("wrote", output_dir(args.session) / "ac_transform.json")


if __name__ == "__main__":
    main()
