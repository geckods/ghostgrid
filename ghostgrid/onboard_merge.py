"""Join the measured sideways position to the timeline, keeping measured / inferred / synthetic apart.

``lateral_offset_m`` is the CAR CENTRE in the timeline's frame (+ left of the feed line).
"""
import csv
import json

import numpy as np

from . import onboard_track as ot
from .onboard_check import load_frames
from .pipeline import load_timeline
from .session import output_dir

CAMERA_LEFT = 0.11     # m the camera sits left of the car's centre plane (front-tyre symmetry; +-0.05)
HALF = 0.10            # s; frames this close to a 10 Hz instant are pooled
BRIDGE = 1.0           # s; longest gap between measurements that is interpolated ("inferred")
FLOOR, SLOPE = 0.20, 0.05  # sigma = hypot(FLOOR, SLOPE * distance to nearest seen line); see run_check
JUMP = 1.0             # m of unexplained sideways move in 0.5 s that marks a stretch as suspect
FIELDS = ("t_s", "lap", "s_m", "dist_m", "feed_offset_m", "lateral_offset_m", "lateral_basis", "lateral_detail",
          "sigma_m", "to_left_line_m", "to_right_line_m", "lines_seen", "n_frames", "suspect", "gap_reason",
          "previous_model_offset_m", "previous_model_basis")


def frame_table(clip, rows):
    """Per-frame arrays for the fitted frames: time, car-centre d, distances, sigma, sides, suspect."""
    fit = [r for r in rows if "x" in r]
    x = np.array([r["x"] for r in fit])
    f = np.array([r["frame"] for r in fit])
    edges = np.array([clip.edges(s) for s in x[:, 0]])
    d = x[:, 1] - CAMERA_LEFT
    left, right = edges[:, 0] - d, d - edges[:, 1]
    seen = np.array([[r["n_left"] >= ot.MIN_SIDE, r["n_right"] >= ot.MIN_SIDE] for r in fit])
    dist = np.where(seen, np.abs(np.column_stack([left, right])), np.inf).min(1)
    dist = np.where(np.isfinite(dist), dist, 10.0)     # only scattered points: treat as far
    sigma = np.hypot(FLOOR, SLOPE * dist)
    t, v, yaw = clip.pts[f], clip.v[f], x[:, 2]
    step = v * np.sin(yaw - ot.YAW0)
    travel = np.r_[0, np.cumsum(np.diff(t) * (step[1:] + step[:-1]) / 2)]
    suspect = np.zeros(len(t), bool)
    for k, j in enumerate(np.searchsorted(t, t + .5)):
        if j < len(t) and t[j] - t[k] < .6 and abs((d[j] - d[k]) - (travel[j] - travel[k])) > JUMP:
            suspect[k:j + 1] = True
    return dict(t=t - ot.SYNC, frame=f, d=d, left=left, right=right, sigma=sigma, seen=seen, suspect=suspect)


def previous_model(key):
    rows = list(csv.DictReader(open(output_dir(key) / "lateral" / f"{ot.DRIVER}.csv")))
    return {round(float(r["t_s"]), 1): (r["synthetic_offset_m"], r["offset_basis"]) for r in rows}


def merge(key):
    clip, rows = ot.Clip(key), load_frames(key)
    tab = frame_table(clip, rows)
    gaps = [(clip.pts[r["frame"]] - ot.SYNC, r["gap"]) for r in rows if "gap" in r]
    gt = np.array([g[0] for g in gaps])
    t, dist, feed = load_timeline(key, ot.DRIVER)
    old = previous_model(key)
    length = clip.map.track.length
    out = []
    for k in np.flatnonzero(t <= clip.pts[-1] - ot.SYNC):
        q = np.abs(tab["t"] - t[k]) <= HALF
        prev, basis = old.get(round(float(t[k]), 1), ("", "gap"))
        s = np.nan if np.isnan(dist[k]) else dist[k]
        row = dict(t_s=t[k], s_m=s % length, dist_m=s, feed_offset_m=feed[k], n_frames=int(q.sum()),
                   lap="" if np.isnan(s) else int(s // length) + 1 if s >= 0 else 1,
                   previous_model_offset_m=prev, previous_model_basis=basis)
        if q.sum() >= 2:
            mid = np.median(tab["d"][q])
            spread = np.median(np.abs(tab["d"][q] - mid))
            suspect = bool(tab["suspect"][q].mean() > .5)
            sigma = float(np.hypot(np.median(tab["sigma"][q]), spread))
            sides = tab["seen"][q].mean(0) > .5
            row.update(lateral_offset_m=mid, lateral_basis="measured", sigma_m=max(sigma, 1.0) if suspect else sigma,
                       lateral_detail="onboard_video", to_left_line_m=np.median(tab["left"][q]),
                       to_right_line_m=np.median(tab["right"][q]), suspect=int(suspect),
                       lines_seen={(1, 1): "both", (1, 0): "left", (0, 1): "right"}.get(tuple(sides.astype(int)), "partial"))
        else:
            near = [g[1] for g, a in zip(gaps, np.abs(gt - t[k]) <= HALF) if a]
            row["gap_reason"] = max(set(near), key=near.count) if near else "no_video"
        out.append(row)
    fill(out)
    return out, tab


def fill(out):
    """Bridge short gaps ("inferred"); give long ones the previous model's value, labelled by its own basis."""
    good = [i for i, r in enumerate(out) if r.get("lateral_basis") == "measured"]
    for i, r in enumerate(out):
        if "lateral_basis" in r:
            continue
        a = max((g for g in good if g < i), default=None)
        b = min((g for g in good if g > i), default=None)
        if a is not None and b is not None and out[b]["t_s"] - out[a]["t_s"] <= BRIDGE + 1e-6:
            u = (i - a) / (b - a)
            d0, d1 = out[a]["lateral_offset_m"], out[b]["lateral_offset_m"]
            edge = max(out[a]["sigma_m"], out[b]["sigma_m"])
            r.update(lateral_offset_m=d0 + u * (d1 - d0), lateral_basis="inferred",
                     lateral_detail="interpolated_between_measurements",
                     sigma_m=np.hypot(edge, 1.0 * min(i - a, b - i) / 5))
        elif r["previous_model_offset_m"] != "":
            r.update(lateral_offset_m=float(r["previous_model_offset_m"]), lateral_basis="synthetic",
                     lateral_detail="previous_model:" + r["previous_model_basis"])
        else:
            r.update(lateral_basis="gap", lateral_detail="no_position")


def _text(k, v):
    if v is None or v == "" or (isinstance(v, float) and np.isnan(v)):
        return ""
    if k == "t_s":
        return f"{v:.1f}"
    return f"{v:.2f}" if isinstance(v, (float, np.floating)) else str(v)


def run_merge(key, log=print):
    out, tab = merge(key)
    folder = output_dir(key) / "onboard"
    folder.mkdir(exist_ok=True)
    with open(folder / f"{ot.DRIVER}_lap1_merged.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        w.writerows([_text(k, r.get(k)) for k in FIELDS] for r in out)
    with open(folder / f"{ot.DRIVER}_lap1_frames.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("frame", "t_s", "lateral_offset_m", "sigma_m", "to_left_line_m", "to_right_line_m",
                    "left_seen", "right_seen", "suspect", "basis_or_gap"))
        got = {int(f): i for i, f in enumerate(tab["frame"])}
        clip_pts = ot.video_times()
        for r in load_frames(key):
            i = got.get(r["frame"])
            head = [r["frame"], f"{clip_pts[r['frame']] - ot.SYNC:.3f}"]
            w.writerow(head + (["", "", "", "", "", "", "", "gap:" + r["gap"]] if i is None else
                               [f"{tab[k][i]:.3f}" for k in ("d", "sigma", "left", "right")]
                               + [int(tab["seen"][i, 0]), int(tab["seen"][i, 1]), int(tab["suspect"][i]), "measured"]))
    lap = [r for r in out if r["lap"] in (1, "")and r["t_s"] < 79]
    count = lambda k, v: sum(r.get(k) == v for r in lap)  # noqa: E731
    m = [r for r in lap if r["lateral_basis"] == "measured"]
    clean = [r for r in m if not r["suspect"]]
    sig = np.array([r["sigma_m"] for r in clean])
    diff = np.array([[r["lateral_offset_m"] - r["feed_offset_m"], r["lateral_offset_m"] - float(r["previous_model_offset_m"])]
                     for r in clean if not np.isnan(r["dist_m"]) and r["previous_model_offset_m"] != ""])
    info = dict(rows=len(lap), basis={b: count("lateral_basis", b) for b in ("measured", "inferred", "synthetic", "gap")},
                suspect=len(m) - len(clean), lines_seen={b: count("lines_seen", b) for b in ("both", "left", "right", "partial")},
                gap_reasons={b: count("gap_reason", b) for b in ("no_line_fit", "inconsistent_with_motion", "no_video")},
                sigma_median=round(float(np.median(sig)), 2), sigma_p95=round(float(np.percentile(sig, 95)), 2),
                abs_diff_from_feed_line={p: round(float(np.percentile(np.abs(diff[:, 0]), p)), 2) for p in (50, 90, 100)},
                abs_diff_from_previous_model={p: round(float(np.percentile(np.abs(diff[:, 1]), p)), 2) for p in (50, 90, 100)})
    (folder / "summary.json").write_text(json.dumps(info, indent=1))
    log(json.dumps(info, indent=1))
    runs = []
    for r in lap:
        tag = "suspect" if r.get("suspect") else r["lateral_basis"]
        if runs and runs[-1][0] == tag:
            runs[-1][2] = r["t_s"]
        else:
            runs.append([tag, r["t_s"], r["t_s"], r["s_m"]])
    log("not clean: " + "; ".join(f"{a} t{b:.1f}-{c:.1f} s{s:.0f}" for a, b, c, s in runs if a != "measured"))
