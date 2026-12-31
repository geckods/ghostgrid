"""How far a car is from both white lines beside the road, read from its own pictures when its camera looks back and the map does not know them.

A line on a flat road that runs along with the car stands in the picture with a slope that depends only on (distance sideways) / (height of the camera): no lens, no map. Both lines together and the known
width of the road give the place across the road and, as a check, the height of the camera (0.99 to 1.12 m in Austria). Only where grass lies beside the line and the road is nearly straight."""
import csv
import lzma
import subprocess

import numpy as np

CARS = ("VER", "NOR", "PIA", "RUS", "ANT", "GAS")             # whose measured places and distances say where the lines run


def edges(circuit, road):
    """Rows s, left line, right line (m to the left of the map's line) from cars that looked ahead."""
    out = []
    for z in CARS:
        own = {}
        with open(circuit.work.parent / "street" / f"{z}.csv") as f:               # the map's frame; the published tables are in the feed's
            for x in csv.DictReader(f):
                if x["basis"] == "measured":
                    own[round(float(x["t_s"]), 2)] = float(x["dist_m"]), float(x["lateral_offset_m"])
        with lzma.open(f"dataset/{circuit.name}_2026_race_pointmap/{z}.csv.xz", "rt") as f:
            for x in csv.DictReader(f):
                q = own.get(round(float(x["t_s"]), 2))
                if q and x["basis"] == "measured" and x["to_left_line_m"] and x["to_right_line_m"]:
                    out.append((q[0] % road.length, q[1] + float(x["to_left_line_m"]), q[1] - float(x["to_right_line_m"])))
    return np.array(out)


def line(picture, left):
    """(slope, height at x = 0, points) of the white line between grass and road in the left or right part of a picture 1280 x 720, or None."""
    P = []
    for x in np.arange(6, 370, 14) if left else np.arange(1274, 930, -14):
        q = picture[380:575, max(x - 1, 0):x + 2].mean(1)
        L, green = q.sum(1) / 3, q[:, 1] - (q[:, 0] + q[:, 2]) / 2
        for y in range(8, len(L) - 8):
            if L[y] - max(L[y - 7:y - 3].mean(), L[y + 4:y + 8].mean()) > 14 and L[y] >= L[y - 2:y + 3].max() and green[y - 8:y - 4].mean() > 4:
                P.append((x, y + 380))
    P, best = np.array(P, float).reshape(-1, 2), None
    if len(P) < 6:
        return None
    rng = np.random.default_rng(0)
    for _ in range(600):
        i, j = rng.choice(len(P), 2, False)
        if abs(P[i, 0] - P[j, 0]) < 60:
            continue
        m = (P[j, 1] - P[i, 1]) / (P[j, 0] - P[i, 0])
        if .08 < abs(m) < .9 and (m < 0) == left:
            ok = np.abs(P[:, 1] - P[i, 1] - m * (P[:, 0] - P[i, 0])) < 2
            if best is None or ok.sum() > best.sum():
                best = ok
    if best is None or best.sum() < 7:
        return None
    return *np.polyfit(P[best, 0], P[best, 1], 1), int(best.sum())


def across(circuit, code, road, own, a, b, step=.4, high=(.95, 1.15), log=print):
    """Rows t, x, y of the camera from both white lines, every ``step`` s from ``a`` to ``b``. Along the road the place stays that of its own chain, ``own``. A reading counts if the camera comes out as high
    as it is (``high``)."""
    E, out, n = edges(circuit, road), [], len(road.arc)
    for t in np.arange(a, b + 1e-6, step):
        f = round(float(circuit.frame(code, t - circuit.late(code, t))))
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", "%.3f" % ((f + .5) / 50 - .02), "-i", str(circuit.video / f"{code}.mp4"), "-frames:v", "1", "-vf", "scale=1280:720", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True).stdout
        p = np.array([[np.interp(t, own[:, 0], own[:, k]) for k in (1, 2, 3)]])
        s, d = (float(x[0]) for x in road.project(p)[:2])
        near = E[np.abs(E[:, 0] - s % road.length) < 3]
        if len(raw) != 1280 * 720 * 3 or len(near) < 6:
            continue
        I = np.frombuffer(raw, np.uint8).reshape(720, 1280, 3).astype(float)
        l, r = line(I, True), line(I, False)
        if not l or not r:
            continue
        L, R = np.median(near[:, 1]), np.median(near[:, 2])
        to_right, to_left = 1 / abs(l[0]), 1 / abs(r[0])                          # it looks back: the picture's left is the car's right
        up = (L - R) / (to_right + to_left)
        ok = high[0] < up < high[1]
        at = R + up * to_right
        log("%.1f: %.1f m from the right and %.1f m from the left white line, camera %.2f m high%s; %+.1f m to the left of its own chain" % (t, up * to_right, up * to_left, up, "" if ok else " (not used)", at - d), flush=True)
        if ok:
            way = float(np.interp(s % road.length, road.arc, np.unwrap(road.h[:n])))
            q = [np.interp(s % road.length, road.arc, road.line[:n, k]) for k in range(2)]
            out.append((float(t), q[0] - at * np.sin(way), q[1] + at * np.cos(way)))
    return out
