"""Fill holes in NOR's lap 1 from other sources, each under its own label. Existing measurements are not changed.

Order: the driver's own full-quality channel, then the camera of the car behind (hand-read tyre positions).
"""
import csv

import numpy as np

from . import channels as ch
from . import cross
from .onboard_merge import CAMERA_LEFT, FLOOR, HALF, SLOPE, _text, FIELDS
from .session import output_dir

OTHER_SIGMA = 0.35       # m: 27 car-sees-car differences, median 0.29, 90 % within 0.47, plus heading of the seen car
WIDTH = (1.75, 2.05)     # m: the seen car must measure close to its true 1.90 m
JOIN = 0.45              # s: longest step between two readings that is interpolated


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
    return sorted((r["t"], r["d_seen"], r["camera"]) for r in got)


def run(key, code="NOR", tag="_dense", log=print):
    src = output_dir(key) / "onboard" / f"{code}_lap1_merged.csv"
    rows = list(csv.DictReader(src.open()))
    clip = ch.ChannelClip(key, code)
    own = cross.poses(code, tag=tag)[2]
    seen = other_camera(key, code, tag="")
    ts = np.array([s[0] for s in seen])
    count = {}
    for r in rows:
        t = float(r["t_s"])
        if t >= 79:
            continue
        r["sources"] = "screencast" if r["lateral_basis"] == "measured" else ""
        if r["lateral_basis"] == "measured":
            continue
        v = own_channel(clip, own, t)
        if v:
            r.update(lateral_offset_m=v["d"], sigma_m=v["sigma"], lateral_basis="measured", lateral_detail="own_channel_50fps",
                     to_left_line_m=v["left"], to_right_line_m=v["right"], n_frames=v["n"], sources="own_channel")
        else:
            j = np.searchsorted(ts, t)
            if len(ts) and np.abs(ts - t).min() <= .06:
                k = int(np.argmin(np.abs(ts - t)))
                r.update(lateral_offset_m=seen[k][1], sigma_m=OTHER_SIGMA, lateral_basis="measured",
                         lateral_detail="other_car_camera", sources=f"camera_of_{seen[k][2]}")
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
        w.writerow(FIELDS + ("sources",))
        w.writerows([_text(k, r.get(k)) for k in FIELDS + ("sources",)] for r in rows)
    lap = [r for r in rows if float(r["t_s"]) < 79]
    basis = {b: sum(r["lateral_basis"] == b for r in lap) for b in ("measured", "inferred", "synthetic", "gap")}
    log(f"filled {count}; lap 1 now {basis} -> {out}")
    return rows
