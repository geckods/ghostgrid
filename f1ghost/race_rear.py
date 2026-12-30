"""Rear-facing pictures. For minutes at a time some channels show the camera that looks back over the rear wing.
Looking back along the track is looking forward along the track driven the other way round, so everything else is reused:
s' = 100 laps - s, d' = -d, speed negative, heading unchanged. Results are turned back into ordinary track coordinates."""
import json
import os
import time
from multiprocessing import Pool

import numpy as np
from scipy.optimize import minimize

from . import channels as ch
from . import race
from . import race_solve as rs
from .centerline import Track
from .fast import OUT, PARTS, Fitter
from .onboard import BOXES, H, W, Camera, LineMap

LAPS = 100
START = Camera(f=1310.0, k1=0.0043, h=1.061, pitch=0.0095, roll=0.0)
# f: best of a profile for HAM (1250-1370) and RUS (1258), and 1250 and 1330 from the width of two cars behind at a known gap;
# h: 1.060, 1.061 and 1.063 for RUS, LEC and HAM
WING = [(465, 800), (465, 645), (560, 598), (965, 598), (965, 575), (1045, 575), (1045, 598), (1460, 598), (1570, 645), (1570, 800)]
FOLDER = "rear"
KEY = race.KEY
DENSE = 38                 # pictures: 3 s
SAVED = ch.WORK / "cameras_rear.json"


def mask():
    from PIL import Image, ImageDraw
    im = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(im)
    draw.polygon(WING, fill=1)
    for b in BOXES[:2] + BOXES[3:]:
        draw.rectangle(b, fill=1)
    return np.array(im, bool)


def reverse(lmap):
    """The same painted lines seen by somebody who drives the other way round."""
    t = lmap.track
    track = Track(t.xy[::-1], spacing=t.length / len(t.xy))
    n = int(track.length)
    k = np.arange(n, dtype=float)
    main, _ = t.project(track.point_at(k, np.zeros(n)))

    def line(side):
        a = np.column_stack([-lmap.at(side, main, 0), -lmap.at(side, main, 1), lmap.at(side, main, 2)])
        a[~lmap.ok(side, main)] = np.nan
        return a
    return LineMap(track, line(-1), line(1), extra=line(2) if 2 in lmap.valid else None)


def spans(t, lost, width=3.0, share=.7):
    """True for the pictures in stretches where the forward camera model finds next to nothing."""
    dt = np.median(np.diff(t))
    n = max(int(width / dt), 1)
    m = np.convolve(np.r_[np.repeat(lost[:1], n), lost, np.repeat(lost[-1:], n)].astype(float), np.ones(n) / n, "same")[n:-n]
    bad = m > share
    return np.convolve(bad.astype(float), np.ones(2 * n + 1), "same")[:len(t)] > 0


def camera(code):
    c = json.loads(SAVED.read_text()).get(code) if SAVED.exists() else None
    return Camera(*c["camera"]) if c and "camera" in c else START


def setup(key, cam):
    lmap = race.race_map(key)
    rev = reverse(lmap)
    return lmap, rev, Fitter(rev, cam, mask())


def pictures(code, src, keep, every=1):
    """(index, picture) for the pictures of a stored stretch where ``keep`` is set."""
    f0 = int(round(float(race.frame_of(code, src["t"][0]))))
    k = np.flatnonzero(keep)
    for a in np.split(k, np.flatnonzero(np.diff(k) > 1) + 1):
        if len(a):
            for j, img in enumerate(race.stream(code, f0 + race.EVERY * int(a[0]), int(np.ceil(len(a) / every)), race.EVERY * every)):
                yield int(a[0]) + j * every, img


def job(args):
    key, code, t0, tag = args
    src, out = race.RACE / tag / f"{code}_{int(t0):05d}.npz", race.RACE / FOLDER / f"{code}_{int(t0):05d}.npz"
    if out.exists() or not src.exists():
        return None
    began = time.time()
    with np.load(src) as z:
        c = {k: z[k] for k in ("t", "s", "v", "lost")}
    keep = spans(c["t"], c["lost"]) & (c["v"] > 3)
    n = len(c["t"])
    rows, which, lost, before, last = [np.zeros((0, OUT))], [np.zeros(0, int)], np.ones(n, bool), np.zeros((0, OUT)), -9
    cam = camera(code)
    if keep.sum() > 25:
        lmap, rev, fit = setup(key, cam)
        s, v = LAPS * lmap.track.length - c["s"], -c["v"]
        for i, img in pictures(code, c, keep):
            if i != last + 1:
                before = np.zeros((0, OUT))
            before, lost[i] = race.candidates(fit, rev, img, s[i], v[i], race.EVERY / ch.FPS, before, 0.0, s_before=s[max(i - 1, 0)], wide=False)
            last = i
            rows.append(before)
            which.append(np.full(len(before), i))
    else:
        s, v = -c["s"], -c["v"]
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, t=c["t"], s=s, v=v, lost=lost, tried=keep, bright=np.zeros(n, np.uint8), which=np.concatenate(which).astype(np.int32),
                        rows=np.vstack(rows).astype(np.float32), camera=np.array([cam.f, cam.k1, cam.h, cam.pitch, cam.roll, 0.0]))
    tmp.rename(out)
    return f"{code} {t0:.0f}: tried {keep.sum()} of {n}, {np.mean(~lost[keep]) if keep.any() else 0:.0%} found, {time.time() - began:.0f} s"


def turned(code, start=-1e9, stop=1e9, folder=FOLDER, lmap=None, **kw):
    """Smoothed track from the rear pictures in ordinary coordinates, or None."""
    c = rs.load(folder, code, start, stop)
    if c is None or len(c["which"]) < 20:
        return None
    pick = rs.chain(c)
    if len(pick):                                  # long stretches with an answer in most pictures only: chance fits to other views are neither
        dense = np.convolve(~c["lost"], np.ones(DENSE) / DENSE, "same") > .5
        pick = pick[dense[c["which"][pick]]]
    pick = pick[rs.runs(c["t"][c["which"][pick]], DENSE)] if len(pick) else pick
    if not len(pick):
        return None
    t, m, sd, w = rs.smooth(c, pick)
    pic = c["which"][pick]
    lmap = lmap or race.race_map(KEY)
    rev, L = reverse(lmap), lmap.track.length
    s, d = lmap.track.project(rev.track.point_at(m[:, 0] + c["s"][pic], m[:, 1]))
    feed = LAPS * L - c["s"][pic]
    s = feed + (s - feed + L / 2) % L - L / 2
    return dict(t=t, s=s, ds=s - feed, d=d, yaw=m[:, 2], pitch=m[:, 3], roll=m[:, 4], sd=sd[:, 1], sds=sd[:, 0], w=w, v=-c["v"][pic],
                raw=-c["rows"][pick][:, 2], score=c["rows"][pick][:, 11], n=c["rows"][pick][:, 13:16])


# ---- calibration: height, pitch, roll and focal length from the pictures themselves
SIGMA = np.array([2, 1.5, .08, .008, .008])


def stills(key, code, tag, most=160):
    """Every twelfth picture of the rear stretches found so far: [(picture, reversed place, speed)], spread over the race."""
    L, found = race.race_map(key).track.length, []
    for p in sorted((race.RACE / tag).glob(f"{code}_*.npz")):
        with np.load(p) as z:
            c = {k: z[k] for k in ("t", "s", "v", "lost")}
        keep = spans(c["t"], c["lost"]) & (c["v"] > 20)
        if keep.sum() >= 250:
            found.append((c, keep))
    out = []
    for c, keep in found[::max(1, len(found) // 4)][:4]:
        out += [(img.copy(), LAPS * L - c["s"][i], -c["v"][i]) for i, img in pictures(code, c, keep, 12)][:most // 2]
    return out[:most * 2]


def sample(pics, fit, rev):
    """Pictures with one clear answer that shows both lines, and that answer."""
    out = []
    for img, s, v in pics:
        rows, _ = race.candidates(fit, rev, img, s, v, .4, np.zeros((0, OUT)), 0., wide=False)
        if len(rows) and rows[0, race.SC] > 9 and rows[0, 13:15].min() >= 4 and (len(rows) < 2 or rows[1, race.SC] < rows[0, race.SC] - 1.5):
            out.append((img, rows[0, PARTS["x"]]))
    return out


def cost(fit, pics, cam):
    fit.camera(cam)
    total = 0.0
    for img, x in pics:
        r = fit.fit(img, x, SIGMA, (22, 9), means=x * [1, 1, 1, 0, 0], score=False)[0]
        total += 40 if not r[0] else 30 * r[PARTS["left"]] + (r[4] / .008) ** 2 + (r[5] / .008) ** 2 - .5 * min(r[13:16].sum(), 40)
    return total / len(pics)


def calibrate(args):
    """Pitch and roll of one car's rear camera (height within a narrow range); the start is the best of a scan over pitch."""
    key, code, tag = args
    _, rev, fit = setup(key, START)
    raw, res = stills(key, code, tag), {}
    if len(raw) < 20:
        return code, dict(raw=len(raw), pictures=0)
    few, tries = raw[::max(1, len(raw) // 40)], []
    for pitch in np.arange(-.02, .0451, .0065):
        fit.camera(Camera(START.f, START.k1, START.h, pitch, 0.))
        sc = [r[0, race.SC] if len(r := race.candidates(fit, rev, img, s, v, .4, np.zeros((0, OUT)), 0., wide=False)[0]) else 0 for img, s, v in few]
        tries.append((float(np.clip(sc, 0, 30).mean()), float(pitch)))
    cam = Camera(START.f, START.k1, START.h, max(tries)[1], 0.)
    for _ in range(2):
        fit.camera(cam)
        pics = sample(raw, fit, rev)[:80]
        res = dict(raw=len(raw), pictures=len(pics), scan=max(tries)[0])
        if len(pics) < 12:
            return code, res

        def solve(some, cam=cam):
            c0 = np.array([cam.h, cam.pitch, cam.roll])
            g = lambda q: cost(fit, some, Camera(START.f, START.k1, *q)) + ((q[0] - START.h) / .01) ** 2  # noqa: E731
            return minimize(g, c0, method="Nelder-Mead", options=dict(maxfev=80, initial_simplex=np.vstack([c0, c0 + np.diag([.01, .008, .006])]), xatol=3e-4, fatol=1e-3)).x
        q = solve(pics)
        res["halves_differ"] = np.abs(solve(pics[::2]) - solve(pics[1::2])).round(4).tolist()
        cam = Camera(START.f, START.k1, *map(float, q))
        res["camera"] = [cam.f, cam.k1, cam.h, cam.pitch, cam.roll]
    return code, res


def calibrate_all(key, tag="m1", workers=12, log=print, codes=race.CARS):
    with Pool(workers) as pool:
        res = {}
        for c, r in pool.imap_unordered(calibrate, [(key, c, tag) for c in codes]):
            log(c, json.dumps(r), flush=True)
            res[c] = r
    SAVED.write_text(json.dumps(res, indent=1))


def settle(key, log=print):
    """Put the median left-over pitch and roll of every car's rear pictures into its camera; old results move to ``rear_first``.
    False if that has been done before."""
    old = race.RACE / (FOLDER + "_first")
    if old.exists():
        return False
    cams = json.loads(SAVED.read_text()) if SAVED.exists() else {}
    for code in race.CARS:
        r = turned(code)
        ok = (r["w"] > .3) & (r["sd"] < .5) if r else np.zeros(0, bool)
        if ok.sum() < 300:
            continue
        c = camera(code)
        cams.setdefault(code, {})["camera"] = [c.f, c.k1, c.h, c.pitch + float(np.median(r["pitch"][ok])), c.roll + float(np.median(r["roll"][ok]))]
        log(code, int(ok.sum()), "pictures", np.round(cams[code]["camera"], 4).tolist(), flush=True)
    SAVED.write_text(json.dumps(cams, indent=1))
    (race.RACE / FOLDER).rename(old)
    return True


def run(key, tag="m1", workers=12, log=print, codes=race.CARS):
    (race.RACE / FOLDER).mkdir(parents=True, exist_ok=True)
    todo = sorted((float(p.stem.split("_")[1]), p.stem.split("_")[0]) for p in (race.RACE / tag).glob("???_*.npz") if p.name.count(".") == 1)
    with Pool(workers) as pool:
        for k, m in enumerate(pool.imap_unordered(_safe, [(key, c, t, tag) for t, c in todo if c in codes])):
            if m and "tried 0 " not in m:
                log(f"{time.strftime('%H:%M:%S')} {k + 1}/{len(todo)} {m}", flush=True)


def _safe(a):
    try:
        return job(a)
    except Exception as e:
        return f"FAILED {a[1]} {a[2]:.0f}: {e!r}"
