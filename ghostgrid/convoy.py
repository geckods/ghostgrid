"""Cars measured from each other on a circuit without a line map (Monaco 2026).

There are no edge lines to fit there, so a car cannot be placed on the road. What still works is one car's camera measuring the cars
in front of it: a distance from the known tyre width and a sideways offset. Nothing here uses a map or the position feed, except to
name the cars. Two checks that need neither: closure over three cars, and distance from width against distance from the contact row."""
import json
import os
import subprocess
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from . import race
from . import sightings as sg
from .onboard import H, W, Camera

EVERY = 5                                        # video frames between pictures: 10 a second
SCORE = 45
RANGES = ((3, 5.5), (5, 8.5), (8, 12.5), (12, 17.5), (17, 23), (22, 30))
LINK = (1.2, .45)                                # m between pictures 0.1 s apart: along, sideways
LEAST = 8                                        # pictures in a chain


def frames(path, first, count, every=EVERY):
    h = sg.ROWS[1] - sg.ROWS[0]
    gpu = int(os.environ.get("GHOSTGRID_GPU", 0))
    scale = "scale_cuda=1812:1017:interp_algo=bicubic,hwdownload,format=nv12" if gpu else "scale=1812:1017"
    vf = f"select='not(mod(n,{every}))',{scale},crop=1812:791:0:0,pad={W}:{H}:6:9,crop={W}:{h}:0:{sg.ROWS[0]}"
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", *(("-hwaccel", "cuda", "-hwaccel_output_format", "cuda") if gpu else ()), "-ss", f"{(first + .5) / ch.FPS:.4f}",
           "-i", str(path), "-frames:v", str(count), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = h * W * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as p:
        for _ in range(count):
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield race.min_rgb(b).reshape(h, W)


def everything(img, cam):
    """All cars found ahead: [(Z, left, score, x left, x right, contact row)], nearest first, none twice."""
    found = []
    for a, b in RANGES:
        q = sg.detect(img, cam, reach=(a, b))
        if q and q[2] > SCORE:
            found.append(q)
    keep = []
    for q in sorted(found, key=lambda q: -q[2]):
        if all(min(q[4], k[4]) - max(q[3], k[3]) < .35 * min(q[4] - q[3], k[4] - k[3]) for k in keep):
            keep.append(q)
    return sorted(keep)


def chains(t, seen):
    """Detections that carry on smoothly from picture to picture; the rest are billboards and shadows. [(times, rows)]."""
    live, done = [], []
    for k, now in enumerate(seen):
        free = list(now)
        for c in sorted(live, key=lambda c: -len(c)):
            dt = t[k] - c[-1][0]
            z = c[-1][1][0] + ((c[-1][1][0] - c[-3][1][0]) / max(c[-1][0] - c[-3][0], .1) * dt if len(c) > 3 else 0)
            best = min(free, key=lambda q: abs(q[0] - z) / LINK[0] + abs(q[1] - c[-1][1][1]) / LINK[1], default=None)
            if best and abs(best[0] - z) < LINK[0] * (1 + 4 * (dt - .1)) + .04 * z and abs(best[1] - c[-1][1][1]) < LINK[1] * (1 + 4 * (dt - .1)) + .03 * z:
                c.append((t[k], best))
                free.remove(best)
        done += [c for c in live if t[k] - c[-1][0] > .45]
        live = [c for c in live if t[k] - c[-1][0] <= .45] + [[(t[k], q)] for q in free]
    return [(np.array([a for a, _ in c]), np.array([b for _, b in c])) for c in done + live if len(c) >= LEAST]


def job(args):
    path, code, lights, lights_t, a, b, out = args
    if out.exists():
        return None
    cam = Camera(**ch.calibrations()[code]["camera"])
    first = int(np.ceil((lights + (a - lights_t) * ch.FPS) / EVERY)) * EVERY
    n = int((b - a) * ch.FPS / EVERY)
    race_t = (first + EVERY * np.arange(n) - lights) / ch.FPS + lights_t
    seen = [everything(img, cam) for img in frames(path, first, n)]
    c = chains(race_t[:len(seen)], seen)
    rows = np.vstack([np.column_stack([np.full(len(t), k), t, r]) for k, (t, r) in enumerate(c)]) if c else np.zeros((0, 8))
    np.savez_compressed(out, rows=rows, t=race_t[:len(seen)], raw=np.array([len(s) for s in seen]))
    return f"{code} {a:.0f}: {len(seen)} pictures, {len(rows)} sightings in {len(c)} chains"


def run(source, lights, lights_t, windows, folder, workers=8, log=print):
    folder.mkdir(parents=True, exist_ok=True)
    jobs = [(source / f"{c}.mp4", c, f, lights_t, a, b, folder / f"{c}_{int(a):05d}.npz") for a, b in windows for c, f in lights.items()]
    with Pool(workers) as pool:
        for m in pool.imap_unordered(job, jobs):
            if m:
                log(m, flush=True)
    (folder / "windows.json").write_text(json.dumps(windows))
