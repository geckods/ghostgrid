"""The independent check, automated: find the car ahead in each car's own pictures by its two rear tyres and compare
where that puts it with where its own video puts it.

What is read is a bearing and a size: outer tyre edges 1.90 m apart. The road map is not used to read it.
"""
import ctypes as ct
import json
import subprocess
import time
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from . import race
from .fast import LIB, _U, _Cam, _p
from .onboard import H, W, Camera, car_mask

FOLDER = race.RACE / "sightings"
WIDTH = 1.90                  # m over the rear tyres (2026 rule: at most 1.90)
ROWS = (150, 470)             # picture rows kept
REAR = 1.9                    # m from a car's camera back to its rear axle (assumed, +-0.3)
TYRE = .33                    # m: how far inside the outer edge it must be dark


def wanted(key, near=3.0, far=32.0, step=.5, cars=race.CARS):
    """{camera car: [(time, car ahead, feed gap in m)]}: moments when the feed puts a car shortly ahead."""
    lmap = race.race_map(key)
    L, feeds = lmap.track.length, {c: race.Feed(key, c, lmap) for c in cars}
    t = np.arange(0, max(f.end for f in feeds.values()), step)
    s = {c: np.where(t < f.end - 3, f.at(t)[0], np.nan) for c, f in feeds.items()}
    v = {c: f.at(t)[1] for c, f in feeds.items()}
    out = {}
    for b in cars:
        g = np.array([(s[a] - s[b]) % L if a != b else np.full(len(t), np.nan) for a in cars])
        g = np.where(np.isnan(g), 1e9, g)
        k = g.argmin(0)
        gap = g[k, np.arange(len(t))]
        ok = (gap > near) & (gap < far) & (v[b] > 12)
        out[b] = [(float(t[i]), cars[k[i]], float(gap[i])) for i in np.flatnonzero(ok)]
    return out


def grab(args):
    """Rows 150-470 of the wanted pictures of one car, one race stretch (so that few frames are decoded for nothing)."""
    code, todo, part = args
    out = FOLDER / f"{code}_{part:04d}.npz"
    if out.exists() or not todo:
        return None
    f = np.round(race.frame_of(code, np.array([q[0] for q in todo]))).astype(int)
    first = int(f[0])
    pick = "+".join(f"eq(n,{i - first})" for i in f)
    h = ROWS[1] - ROWS[0]
    vf = f"select='{pick}',scale=1812:1017,crop=1812:791:0:0,pad={W}:{H}:6:9,crop={W}:{h}:0:{ROWS[0]}"
    race.preload(code, first, f[-1] + 1)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{(first + .5) / ch.FPS:.4f}", "-i", str(ch.SOURCE / f"{code}.mp4"),
                          "-frames:v", str(len(f)), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
    img = race.min_rgb(raw).reshape(-1, h, W)
    if len(img) != len(f):
        return f"FAILED {code} {part}: {len(img)} of {len(f)}"
    t = (f - ch.lights(code)) / ch.FPS + ch.LIGHTS_T
    np.savez(out, img=img, t=t, ahead=np.array([q[1] for q in todo]), gap=np.array([q[2] for q in todo]))
    return f"{code} {part}: {len(f)}"


def grab_all(key, workers=6, log=print):
    FOLDER.mkdir(parents=True, exist_ok=True)
    jobs = []
    for code, q in wanted(key).items():
        parts = {}
        for a in q:
            parts.setdefault(int(a[0] // 20) * 20, []).append(a)
        jobs += [(code, v, k) for k, v in parts.items()]
    log(f"{len(jobs)} stretches, {sum(len(j[1]) for j in jobs)} pictures", flush=True)
    jobs.sort(key=lambda j: j[2])
    with Pool(workers) as pool:
        for k, m in enumerate(pool.imap_unordered(grab, jobs)):
            if m and (m.startswith("FAILED") or k % 100 == 0):
                log(time.strftime("%H:%M:%S"), k + 1, m, flush=True)
    (FOLDER / "DONE").write_text(time.strftime("%F %T"))


_mask = np.ascontiguousarray(car_mask()[ROWS[0]:ROWS[1]].astype(np.uint8))


def detect(img, cam, gap=None, width=WIDTH, reach=None):
    """(forward distance to the rear axle, metres left of the camera, contrast, two outer tyre edges in x, row of contact), or None.

    Looks for dark tyres just inside both outer edges at 0.15-0.45 m above the road, lighter background just outside, a dark body
    between them and lighter road just this side. The distance comes from the width alone.
    """
    out = np.zeros(7)
    near, far = (3.0, 27.0) if gap is None else (max(3.0, gap - REAR - 12), min(27.0, gap - REAR + 12))
    near, far = reach or (near, far)
    c = _Cam(cam.f, cam.k1, cam.h, cam.pitch, cam.roll)
    img = np.ascontiguousarray(img)
    if near >= far or not LIB.find_car(_p(img, _U), _p(_mask, _U), ROWS[0], len(img), ct.byref(c), ct.c_double(width), ct.c_double(near), ct.c_double(far), _p(out)):
        return None
    return tuple(float(v) for v in out[:6])


def read(path):
    code = path.name.split("_")[0]
    cam = Camera(**ch.calibrations()[code]["camera"])
    out = []
    with np.load(path) as f:
        for img, t, a, g in zip(f["img"], f["t"], f["ahead"], f["gap"]):
            b = detect(img, cam, float(g))
            if b:
                out.append((code, str(a), float(t), float(g), *b))
    return out


def read_all(workers=4, log=print, name="sightings.json"):
    with Pool(workers) as pool:
        rows = [r for q in pool.imap_unordered(read, sorted(FOLDER.glob("*.npz")), chunksize=2) for r in q]
    (FOLDER / name).write_text(json.dumps(sorted(rows)))
    log(f"{len(rows)} cars found ahead")
    return rows
