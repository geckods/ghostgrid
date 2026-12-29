"""Camera height, pitch and roll of every car from its own pictures, with the lens fixed and with the lens free,
separately for several parts of the race (does the mount move?)."""
import json
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from . import channels as ch
from . import line_map, race
from .fast import PARTS, Fitter
from .onboard import Camera, car_mask
from .onboard_track import CAMERA, MIN_SIDE

WINDOWS = (90, 800, 2350, 3950)        # s: ordinary racing laps, away from both VSC periods
SPAN, STEP = 80, 20                    # s, video frames
SIGMA = np.array([2, 1.5, .08, .008, .008])
SCALE = np.array([1000, .1, 1, .1, .1])     # f, k1, height, pitch, roll in steps of similar size


def sample(key, code, t0, fit, lmap, feed):
    """Pictures with one clear answer that shows both lines, and that answer."""
    f0 = int(race.frame_of(code, t0))
    n = int(SPAN * ch.FPS / STEP)
    t = (f0 + STEP * np.arange(n) - ch.lights(code)) / ch.FPS + ch.LIGHTS_T
    s, v = feed.at(t)
    out = []
    for i, img in enumerate(race.stream(code, f0, n, STEP)):
        if v[i] < 15 or t[i] > feed.end - 5:
            continue
        rows, _ = race.candidates(fit, lmap, img, s[i], v[i], .4, np.zeros((0, 37)), 0.)
        if len(rows) and rows[0, race.SC] > 14 and rows[0, 13:15].min() >= MIN_SIDE and (len(rows) < 2 or rows[1, race.SC] < rows[0, race.SC] - 2):
            out.append((img.copy(), rows[0, PARTS["x"]]))
    return out


def cost(fit, pics, cam):
    fit.camera(cam)
    total = 0.0
    for img, x in pics:
        r = fit.fit(img, x, SIGMA, (14, 9), means=x * [1, 1, 1, 0, 0], score=False)[0]
        if not r[0]:
            total += 40
            continue
        total += 30 * r[PARTS["left"]] + (r[4] / .008) ** 2 + (r[5] / .008) ** 2 - .5 * min(r[13:16].sum(), 40)
    return total / len(pics)


def solve(fit, pics, free, start):
    p0 = np.array([start.f, start.k1, start.h, start.pitch, start.roll]) / SCALE
    step = np.array([.03, .1, .03, .06, .04])
    idx = [0, 1, 2, 3, 4] if free else [2, 3, 4]

    def f(q):
        p = p0.copy()
        p[idx] = q
        return cost(fit, pics, Camera(*(p * SCALE)))
    simplex = np.vstack([p0[idx], p0[idx] + np.diag(step[idx])])
    r = minimize(f, p0[idx], method="Nelder-Mead", options=dict(maxfev=220 if free else 80, initial_simplex=simplex, xatol=2e-3, fatol=1e-3))
    p = p0.copy()
    p[idx] = r.x
    return [float(v) for v in p * SCALE], float(r.fun)


def one(args):
    key, code = args
    lmap = line_map.load(key)
    feed = race.Feed(key, code, lmap)
    fit = Fitter(lmap, CAMERA, car_mask())
    parts = []
    for t0 in WINDOWS:
        if t0 + SPAN < feed.end:
            fit.camera(CAMERA)
            parts.append(sample(key, code, t0, fit, lmap, feed))
    pics = [p for q in parts for p in q]
    if len(pics) > 240:
        keep = np.linspace(0, len(pics) - 1, 240).astype(int)
        pics = [pics[i] for i in keep]
    out = dict(code=code, pictures=len(pics), per_window=[len(p) for p in parts])
    if len(pics) < 20:
        return out
    out["fixed"], out["cost_fixed"] = solve(fit, pics, False, CAMERA)
    start = Camera(*out["fixed"])
    out["halves"] = [solve(fit, pics[i::2], False, start)[0] for i in (0, 1)]
    out["windows"] = [solve(fit, p[:90], False, start)[0] if len(p) >= 20 else None for p in parts]
    out["free"], out["cost_free"] = solve(fit, pics, True, start)
    out["free_halves"] = [solve(fit, pics[i::2], True, start)[0] for i in (0, 1)]
    return out


def run(key, workers=14, log=print, save=True):
    with Pool(workers) as pool:
        res = []
        for r in pool.imap_unordered(one, [(key, c) for c in race.CARS]):
            log(json.dumps(r), flush=True)
            res.append(r)
    (ch.WORK / "cameras_race.json").write_text(json.dumps(res, indent=1))
    if save:
        cams = ch.calibrations()
        for r in res:
            if "fixed" in r:
                old = cams.get(r["code"], {})
                cams[r["code"]] = dict(camera=dict(zip(("f", "k1", "h", "pitch", "roll"), r["fixed"])), yaw0=old.get("yaw0", 0.0026),
                                       halves_differ=np.abs(np.subtract(*r["halves"]))[2:].round(4).tolist())
        (ch.WORK / "cameras.json").write_text(json.dumps(cams, indent=1))
    return res
