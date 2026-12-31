"""Fill holes in NOR's lap 1 from other sources, each under its own label. Existing measurements are not changed.

Order: the driver's own full-quality channel, then the camera of the car behind (hand-read tyre positions).
"""
import csv

import numpy as np

from . import channels as ch
from . import cross
from .onboard_merge import CAMERA_LEFT, FLOOR, HALF, SLOPE, _text, FIELDS
from .session import output_dir

OTHER_SIGMA = 0.40       # m: 27 car-sees-car differences, median 0.27, 90 % within 0.62 (both cars' errors together)
WIDTH = (1.75, 2.05)     # m: the seen car must measure close to its true 1.90 m
JOIN = 0.45              # s: longest step between two readings that is interpolated; a lone reading is not used
READ_BY_EYE = (67.9, 69.3)   # s: the own-channel run sits on the band outside the line here, the finished result on the line
RATE = 5.0               # m/s: fastest believable sideways move between two readings
AGREE = 0.5              # m: the own channel may fill a hole only if it agrees this well with what is around it


EXTRA = ("sources", "repeat_offset_diff_m", "repeat_line_diff_m")


def own_channel(clip, rows, t):
    """Median of the driver's own channel within 0.1 s of ``t``: at least 3 pictures that agree."""
    q = [r for r in rows if abs(r["t"] - t) <= HALF]
    if len(q) < 3:
        return None
    x = np.array([r["x"] for r in q])
    d = x[:, 1] - CAMERA_LEFT
    if np.ptp(d) > 1.0:
        return None
    left, right = np.median([clip.edges(s) for s in x[:, 0]], 0) - np.median(d)
    seen = np.median([[r["n"]["1"] >= ch.ot.MIN_SIDE, r["n"]["-1"] >= ch.ot.MIN_SIDE] for r in q], 0) > .5
    near = min([abs(v) for v, s in zip((left, right), seen) if s] or [10.0])
    spread = np.median(np.abs(d - np.median(d)))
    return dict(d=float(np.median(d)), sigma=float(np.hypot(np.hypot(FLOOR, SLOPE * near), spread)),
                left=float(left), right=float(-right), n=len(q))


def other_camera(key, code, tag=""):
    """Usable readings of ``code`` by other cars' cameras: time and sideways position, in time order."""
    got = [r for r in cross.compare(key, log=lambda *_: None, tag=tag)
           if r["seen"] == code and "d_seen" in r and WIDTH[0] <= r["width"] <= WIDTH[1]]
    got = sorted((r["t"], r["d_seen"], r["camera"]) for r in got)
    return [a for a in got if any(a is not b and 0 < abs(a[0] - b[0]) <= JOIN and abs(a[1] - b[1]) < RATE * abs(a[0] - b[0]) for b in got)]


def agrees(rows, k, own, around=5):
    """True if the own channel matches the finished measurements next to row ``k`` (up to 0.5 s away, on both sides)."""
    for step in (-1, 1):
        near = [j for j in range(k + step, k + step * (around + 1), step)
                if 0 <= j < len(rows) and j in own and rows[j].get("sources") == "screencast"]
        if not near or abs(own[near[0]]["d"] - float(rows[near[0]]["lateral_offset_m"])) > AGREE:
            return False
    return True


def run(key, code="NOR", tag="_dense", log=print):
    src = output_dir(key) / "onboard" / f"{code}_lap1_merged.csv"
    rows = list(csv.DictReader(src.open()))
    clip = ch.ChannelClip(key, code)
    own = cross.poses(code, tag=tag)[2]
    seen = other_camera(key, code, tag)
    ts = np.array([s[0] for s in seen])
    count, lap = {}, [r for r in rows if float(r["t_s"]) < 79]
    native = {k: v for k, r in enumerate(lap) if (v := own_channel(clip, own, float(r["t_s"])))}
    for k, r in enumerate(lap):
        r["sources"] = "screencast" if r["lateral_basis"] == "measured" else ""
        if r["sources"] and k in native:
            v = native[k]
            side = "left" if float(r["to_left_line_m"]) < float(r["to_right_line_m"]) else "right"
            r["repeat_offset_diff_m"] = v["d"] - float(r["lateral_offset_m"])
            r["repeat_line_diff_m"] = v[side] - float(r[f"to_{side}_line_m"])
            if abs(r["repeat_line_diff_m"]) > AGREE and not READ_BY_EYE[0] < float(r["t_s"]) < READ_BY_EYE[1]:
                r["sigma_m"], r["suspect"] = max(float(r["sigma_m"]), abs(r["repeat_line_diff_m"])), "1"    # two runs, two answers
    for k, r in enumerate(lap):
        if r["lateral_basis"] == "measured":
            continue
        t, v = float(r["t_s"]), native.get(k)
        if v and agrees(lap, k, native):
            r.update(lateral_offset_m=v["d"], sigma_m=v["sigma"], lateral_basis="measured", lateral_detail="own_channel_50fps",
                     to_left_line_m=v["left"], to_right_line_m=v["right"], n_frames=v["n"], sources="own_channel")
        else:
            j = np.searchsorted(ts, t)
            if len(ts) and np.abs(ts - t).min() <= .06:
                i = int(np.argmin(np.abs(ts - t)))
                r.update(lateral_offset_m=seen[i][1], sigma_m=OTHER_SIGMA, lateral_basis="measured",
                         lateral_detail="other_car_camera", sources=f"camera_of_{seen[i][2]}")
            elif 0 < j < len(ts) and ts[j] - ts[j - 1] <= JOIN:
                u = (t - ts[j - 1]) / (ts[j] - ts[j - 1])
                r.update(lateral_offset_m=seen[j - 1][1] * (1 - u) + seen[j][1] * u, sigma_m=OTHER_SIGMA * 1.2, lateral_basis="inferred",
                         lateral_detail="between_other_car_camera_readings", sources=f"camera_of_{seen[j][2]}")
            else:
                continue
        r["gap_reason"] = ""
        count[r["sources"]] = count.get(r["sources"], 0) + 1
    out = src.with_name(f"{code}_lap1_multi.csv")
    with out.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS + EXTRA)
        w.writerows([r[k] if isinstance(r.get(k), str) else _text(k, r.get(k)) for k in FIELDS + EXTRA] for r in rows)
    basis = {b: sum(r["lateral_basis"] == b for r in lap) for b in ("measured", "inferred", "synthetic", "gap")}
    both = np.array([abs(r["repeat_line_diff_m"]) for r in lap if "repeat_line_diff_m" in r])
    log(f"own channel against finished result, distance to nearest line: {len(both)} samples, median {np.median(both):.2f}, "
        f"90 % {np.percentile(both, 90):.2f} m, over {AGREE} m: {np.sum(both > AGREE)}")
    log(f"filled {count}; lap 1 now {basis} -> {out}")
    return rows
