"""Tests that could show the onboard measurement to be wrong, and the error model they support."""
import csv
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from . import onboard_track as ot
from .onboard import CX, CY, Camera, fit_frame, pose_axes
from .session import output_dir

HAND = Path(__file__).resolve().parents[1] / "data" / "onboard_hand_readings.csv"
SIDE = {"left": 1, "right": -1, "pit": 2}


def load_frames(key):
    return [r for r in json.loads((output_dir(key) / "onboard_frames.json").read_text())]


def flat_ground(cam, x, y):
    """Forward and left distance of a road pixel from the camera, for a flat road and level car."""
    a, b = (x - CX) / cam.f, (y - CY) / cam.f
    c, s = np.cos(cam.roll), np.sin(cam.roll)
    a, b = a * c - b * s, a * s + b * c
    up, fwd = -b * np.cos(cam.pitch) - np.sin(cam.pitch), np.cos(cam.pitch) - b * np.sin(cam.pitch)
    return np.array([fwd, -a]) * cam.h / -up


def chord(p, q):
    u = (q - p) / np.hypot(*(q - p))
    return u[0] * p[1] - u[1] * p[0]


def hand_test(clip, rows):
    """Hand-read paint, flat-road geometry only, against the tracker's pose for the same frame."""
    fitted = {r["frame"]: r for r in rows if "x" in r}
    out = []
    for h in csv.DictReader(line for line in HAND.open() if line[0] != "#"):
        i = int(h["frame"])
        p, q = (flat_ground(clip.camera, float(h["x" + k]), float(h["y" + k])) for k in "12")
        row = dict(set=h["set"], frame=i, line=h["line"], hand=chord(p, q), tracker=None)
        if i in fitted:
            x = np.array(fitted[i]["x"])
            o, fwd, left, _ = pose_axes(clip.map, clip.camera, x)
            f2 = fwd[:2] / np.hypot(*fwd[:2])
            pts = clip.map.edge_points(SIDE[h["line"]], x[0] + np.arange(0, 45, .25))[:, :2] - o[:2]
            g = np.column_stack([pts @ f2, pts @ np.array([-f2[1], f2[0]])])
            row["tracker"] = chord(*(g[np.argmin(np.abs(g[:, 0] - e[0]))] for e in (p, q)))
        out.append(row)
    return out


def _one_side(r):
    """Refit seeing one line only; error = where that puts the other line vs where the paint is."""
    clip, x = ot._clip, np.array(r["x"])
    start = x * [1, 1, 1, 0, 0]
    out = []
    for seen in (1, -1):
        y, cov, obs, _, w = fit_frame(clip.img[r["frame"]], clip.mask, clip.camera, clip.map, start,
                                      np.array([1.0, 2.0, .08, .004, .004]), (16, 9), (seen,))
        if cov is not None and obs[w > .3, 8].sum() >= ot.MIN_SIDE:
            left, right = clip.edges(y[0])
            out.append((y[1], left - y[1] if seen > 0 else y[1] - right))
        else:
            out.append(None)
    return r["frame"], out


def summary(e):
    e = np.asarray(e, float)
    return dict(n=len(e), median=round(float(np.median(e)), 3), median_abs=round(float(np.median(np.abs(e))), 3),
                p90_abs=round(float(np.percentile(np.abs(e), 90)), 3), max_abs=round(float(np.abs(e).max()), 3))


def run_check(key, log=print):
    clip, rows = ot.Clip(key), load_frames(key)
    ot._init(clip)
    fit = [r for r in rows if "x" in r]
    report = dict(frames=len(rows), fitted=len(fit),
                  gaps={g: sum(r.get("gap") == g for r in rows) for g in ("no_line_fit", "inconsistent_with_motion")})
    log(f"frames {report['frames']}, fitted {report['fitted']}, gaps {report['gaps']}")

    hand = hand_test(clip, rows)
    for name in ("tuning", "validation"):
        part = [h for h in hand if h["set"] == name]
        done = [h for h in part if h["tracker"] is not None]
        report["hand_" + name] = dict(summary([h["hand"] - h["tracker"] for h in done]), no_pose=len(part) - len(done))
        log(f"hand readings, {name}: {report['hand_' + name]}")
        for h in part:
            t = "gap" if h["tracker"] is None else f"{h['tracker']:6.2f}  diff {h['hand'] - h['tracker']:+.2f}"
            log(f"   {h['frame']:5d} {h['line']:5s} hand {h['hand']:6.2f}  tracker {t}")

    both = [r for r in fit if min(r["n_left"], r["n_right"]) >= ot.MIN_SIDE]
    with Pool(ot.WORKERS) as pool:
        ones = pool.map(_one_side, both, chunksize=8)
    gap = np.array([(a[0] - b[0], max(a[1], b[1])) for _, (a, b) in ones if a and b])
    report["one_line_vs_other"] = summary(gap[:, 0])
    log(f"left-only minus right-only position: {report['one_line_vs_other']}")
    for lo, hi in ((5, 7), (7, 9), (9, 12)):
        q = (gap[:, 1] >= lo) & (gap[:, 1] < hi)
        if q.sum() > 10:
            report[f"one_line_far_{lo}_{hi}m"] = summary(gap[q, 0])
            log(f"   farther line {lo}-{hi} m away: {summary(gap[q, 0])}")

    f = np.array([r["frame"] for r in fit])
    d, yaw = np.array([r["x"][1] for r in fit]), np.array([r["x"][2] for r in fit])
    t, v = clip.pts[f], clip.v[f]
    j = np.searchsorted(t, t + 0.5)
    k = np.flatnonzero(j < len(t))
    k = k[(t[j[k]] - t[k] < .6) & (v[k] > 15)]
    pred = [np.trapz(v[a:b + 1] * np.sin(yaw[a:b + 1] - ot.YAW0), t[a:b + 1]) for a, b in zip(k, j[k])]
    report["motion_half_second"] = summary(d[j[k]] - d[k] - pred)
    log(f"move over 0.5 s minus heading-predicted move: {report['motion_half_second']} "
        f"(typical move {np.median(np.abs(d[j[k]] - d[k])):.2f} m)")

    smooth = np.array([d[a] - np.polyval(np.polyfit(t[a - 4:a + 5] - t[a], d[a - 4:a + 5], 1), 0)
                       for a in range(4, len(t) - 4) if t[a + 4] - t[a - 4] < .35])
    report["frame_to_frame"] = summary(smooth)
    log(f"frame-to-frame scatter: {report['frame_to_frame']}")
    parked = d[t < 10.5]
    report["parked"] = dict(n=len(parked), d=round(float(np.median(parked)), 2), spread=round(float(np.ptp(parked)), 2))
    log(f"parked on the grid: {report['parked']}")
    (output_dir(key) / "onboard_check.json").write_text(json.dumps(dict(report, hand=hand), indent=1))
