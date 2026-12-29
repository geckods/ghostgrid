"""Check car A's position with car B's camera: where B sees A's rear tyres against where A's own video puts them."""
import csv
import json
from pathlib import Path

import numpy as np

from . import channels as ch
from .onboard import pose_axes, project
from .onboard_merge import CAMERA_LEFT

READINGS = Path(__file__).resolve().parents[1] / "data" / "cross_car_readings.csv"
REAR = 1.9        # m from the camera back to the rear axle (assumed, +-0.3; matters only through sin(yaw))


def on_road(clip, x, px, py):
    """(s, d) of the road point that a camera at pose ``x`` shows at pixel (px, py)."""
    axes = pose_axes(clip.map, clip.camera, x)
    f = lambda q: project(clip.camera, axes, clip.map.world(q[0], q[1]))[0][0] - [px, py]  # noqa: E731
    grid = [(np.hypot(*np.nan_to_num(f((x[0] + a, x[1] + b)), nan=1e6)), x[0] + a, x[1] + b)
            for a in np.geomspace(3, 60, 25) for b in np.arange(-12, 12.1, 1.5)]
    q = np.array(min(grid)[1:])
    for _ in range(12):
        r = f(q)
        J = np.column_stack([(f(q + e) - r) / .01 for e in np.eye(2) * .01])
        q = q - np.clip(np.linalg.solve(J, r), -5, 5)
    return q


def poses(code, name="lap1", tag=""):
    rows = json.loads((ch.WORK / f"track_{code}_{name}{tag}.json").read_text())
    return np.array([r["t"] for r in rows]), np.array([r["x"] for r in rows]), rows


def pose_at(code, t, window=0.25, tag=""):
    """Pose at time t, interpolated between fitted pictures no more than ``window`` away on each side."""
    ts, x, _ = poses(code, tag=tag)
    j = np.searchsorted(ts, t)
    if j < len(ts) and abs(ts[j] - t) < 1e-3:
        return x[j]
    if j == 0 or j == len(ts) or t - ts[j - 1] > window or ts[j] - t > window:
        return None
    u = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
    return x[j - 1] * (1 - u) + x[j] * u


def compare(key, log=print, tag="", line=None):
    clips, out = {}, []
    for h in csv.DictReader(r for r in READINGS.open() if r[0] != "#"):
        b, a = h["camera"], h["seen"].strip("?")
        if not all((ch.WORK / f"track_{c}_lap1{tag}.json").exists() for c in (a, b)):
            continue
        clip = clips.setdefault(b, None) or ch.ChannelClip(key, b, line=line)
        clips[b] = clip
        t = clip.pts[int(h["picture"])]
        xb, xa = pose_at(b, t, tag=tag), pose_at(a, t, tag=tag)
        row = dict(camera=b, seen=h["seen"], t=round(float(t), 2), basis="measured")
        out.append(row)
        if xb is None:
            row["note"] = f"no pose for camera car {b}"
            continue
        l, r = (on_road(clip, xb, float(h["x" + k]), float(h["y" + k])) for k in "lr")
        row.update(width=l[1] - r[1], ahead=(l[0] + r[0]) / 2 - xb[0], d_seen=(l[1] + r[1]) / 2)
        if xa is None:
            row["note"] = f"no own pose for {a}"
            continue
        own = xa[1] - CAMERA_LEFT - REAR * np.sin(xa[2])
        row.update(d_own=own, diff=row["d_seen"] - own, along=(l[0] + r[0]) / 2 - (xa[0] - REAR))
    for r in out:
        log(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items()))
    for pair in sorted({(r["camera"], r["seen"]) for r in out}):
        q = np.array([r["diff"] for r in out if (r["camera"], r["seen"]) == pair and "diff" in r])
        if len(q):
            log(f"{pair}: n {len(q)}, median {np.median(q):+.2f}, median |.| {np.median(np.abs(q)):.2f}, worst {np.abs(q).max():.2f} m")
    return out
