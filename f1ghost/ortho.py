"""Painted lines in a public aerial photo (basemap.at orthophoto, CC-BY 4.0) against the game's line map.

The photo has "2022" printed in it, so it shows the paint of 2022, not of the 2026 race.
Tiles are downloaded once to multi/ortho/tiles (zoom 19, 0.20 m per pixel here).
"""
import copy
import math
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates

from . import channels as ch
from . import line_map

PAINT = 0.15                              # m, painted line width assumed when centring on a photo ridge
FOLDER = ch.WORK / "ortho"
URL = "https://mapsneu.wien.gv.at/basemap/bmaporthofoto30cm/normal/google3857/{z}/{y}/{x}.jpeg"
Z, X0, Y0 = 19, 283624, 183912          # pixel origin of the mosaic
START = (-0.005894, -1191.64, 1054.80)      # rotation and shift of the photo from 22 points clicked along the circuit, a few metres off
RES = 40075016.686 / 2 ** Z / 256 * math.cos(math.radians(47.2215))


def download(key, workers=4):
    """Tiles within 14 m of the track, from the rough registration START. Only tile numbers are sent."""
    lm = line_map.load(key)
    s, q, want = np.arange(0, lm.track.length, 4.0), np.array(START), set()
    for d in (-14.0, 0.0, 14.0):
        for x, y in to_pixel(q, lm.track.point_at(s, np.full(len(s), d))) // 256:
            want.add((X0 + int(x), Y0 + int(y)))

    def get(j):
        path = FOLDER / "tiles" / f"{Z}_{j[0]}_{j[1]}.jpg"
        if not path.exists():
            r = urllib.request.Request(URL.format(z=Z, x=j[0], y=j[1]), headers={"User-Agent": "tile-client/1.0"})
            path.write_bytes(urllib.request.urlopen(r, timeout=25).read())
    (FOLDER / "tiles").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(get, sorted(want)))


def mosaic():
    files = [(int(p.stem.split("_")[1]), int(p.stem.split("_")[2]), p) for p in (FOLDER / "tiles").glob(f"{Z}_*.jpg")]
    out = np.zeros(((max(f[1] for f in files) - Y0 + 1) * 256, (max(f[0] for f in files) - X0 + 1) * 256), np.float32)
    for x, y, p in files:
        out[(y - Y0) * 256:(y - Y0 + 1) * 256, (x - X0) * 256:(x - X0 + 1) * 256] = np.asarray(Image.open(p).convert("RGB")).min(2)
    return out


def to_pixel(q, xy):
    """Track-frame metres to mosaic pixels; q = rotation, shift x, shift y of the photo."""
    c, s = math.cos(q[0]), math.sin(q[0])
    e = (np.asarray(xy) - q[1:]) @ np.array([[c, -s], [s, c]])
    return np.column_stack([e[:, 0] / RES, -e[:, 1] / RES]) - .5


def sample(img, p):
    return map_coordinates(img, [p[:, 1], p[:, 0]], order=1, cval=0)


def register(img, lm, start, log=print):
    """Shift and rotation that put the map's two lines on thin bright features of the photo."""
    thin = np.clip(gaussian_filter(img, .7) - gaussian_filter(img, 3), -5, 25)
    s = np.arange(0, lm.track.length, 1.5)
    pts = np.vstack([lm.track.point_at(s, lm.at(k, s, 0) + k * .07) for k in (1, -1)])
    mid = pts.mean(0)
    best = np.array(start, float)
    for span, step, turn in ((16, 1.0, .004), (1.5, .25, .001), (.4, .1, .0003)):
        tries = []
        for a in np.arange(-3, 4) * turn:
            q = best.copy()
            q[0] += a
            c0, c1 = to_pixel(best, mid[None]), to_pixel(q, mid[None])       # turn about the middle of the track
            soft = gaussian_filter(thin, step / RES / 2)
            for dx in np.arange(-span, span + 1e-6, step):
                for dy in np.arange(-span, span + 1e-6, step):
                    p = to_pixel(q, pts) - c1 + c0 + [dx / RES, dy / RES]
                    tries.append((sample(soft, p[::3 if span > 5 else 1]).mean(), a, dx, dy))
        v, a, dx, dy = max(tries)
        q = best.copy()
        q[0] += a
        d = to_pixel(best, mid[None]) - to_pixel(q, mid[None]) + [dx / RES, dy / RES]
        c, sn = math.cos(q[0]), math.sin(q[0])
        q[1:] -= np.array([[c, -sn], [sn, c]]) @ np.array([d[0, 0] * RES, -d[0, 1] * RES])
        second = max(t[0] for t in tries if np.hypot(t[2] - dx, t[3] - dy) > 3 * step)
        log(f"  +-{span} m: score {v:.2f} (next best place {second:.2f}, average {np.mean([t[0] for t in tries]):.2f}) shift {dx:.2f} {dy:.2f} turn {a:.4f}")
        best = q
    return best


def lines(img, lm, q, step=2.0, reach=1.5, along=4.0):
    """Inner edge of the paint nearest each map line in the photo: metres outward from the map, NaN if unclear."""
    s = np.arange(0, lm.track.length, step)
    o = np.arange(-reach - .8, reach + .8001, .05)
    out = {}
    for side in (1, -1):
        prof = np.zeros((len(s), len(o)))
        n = 0
        for ds in np.arange(-along / 2, along / 2 + .01, .5):            # average along the line
            base = lm.at(side, s + ds, 0)
            pts = np.vstack([lm.track.point_at(s + ds, base + side * v) for v in o])
            prof += sample(img, to_pixel(q, pts)).reshape(len(o), len(s)).T
            n += 1
        prof = gaussian_filter1d(prof / n, 2, axis=1)
        inside = np.median(prof[:, :12], 1)[:, None]
        res = np.full(len(s), np.nan)
        for k in range(len(s)):
            p = prof[k]
            j = np.flatnonzero((p[1:-1] >= p[:-2]) & (p[1:-1] > p[2:]) & (p[1:-1] > inside[k] + 25)) + 1
            j = j[(np.abs(o[j]) <= reach)]
            if len(j):
                j = j[0]                                                    # innermost bright ridge
                half = (p[j] + inside[k, 0]) / 2
                b = np.flatnonzero(p[:j] < half)
                if len(b):
                    b = b[-1]
                    res[k] = o[b] + .05 * (half - p[b]) / max(p[b + 1] - p[b], 1e-3)
        out[side] = res
    return s, out


def run(key, log=print):
    download(key)
    img, lm = mosaic(), line_map.load(key)
    start = np.array(START)
    q = register(img, lm, start, log)
    s, off = lines(img, lm, q)
    np.savez(FOLDER / "lines.npz", s=s, left=off[1], right=off[-1], q=q)
    for k, n in ((1, "left"), (-1, "right")):
        v = off[k][~np.isnan(off[k])]
        log(f"{n}: found on {len(v) / len(s):.0%}, offset median {np.median(v):+.2f}, median |.| {np.median(abs(v)):.2f}, 90 % {np.percentile(abs(v), 90):.2f} m")
    w = off[1] + off[-1]
    w = w[~np.isnan(w)]
    e = np.abs(w - np.median(w))
    log(f"road width, photo minus map: {len(w)} places, constant {np.median(w):+.2f} m (photo blur); beyond that median {np.median(e):.2f}, "
        f"90 % within {np.percentile(e, 90):.2f} m")
    return img, lm, q, s, off


def best_shift(score, stiff):
    """Smooth path through ``score[s, shift]`` (closed lap: run twice round, middle taken)."""
    n, m = score.shape
    move = np.arange(-3, 4)
    twice = np.vstack([score, score])
    total, back = twice[0].copy(), np.zeros((2 * n, m), int)
    for k in range(1, 2 * n):
        pad = np.pad(total, 3, constant_values=-1e9)
        opts = np.stack([pad[3 + j:3 + j + m] - stiff * j * j for j in move])
        c = opts.argmax(0)
        back[k] = np.arange(m) + move[c]
        total = opts[c, np.arange(m)] + twice[k]
    path = np.zeros(2 * n, int)
    path[-1] = total.argmax()
    for k in range(2 * n - 1, 0, -1):
        path[k - 1] = back[k, path[k]]
    return np.r_[path[n:n + n // 2], path[n // 2:n]]


def photo_map(key, step=2.0, log=print):
    """The game's line map moved onto the photo's paint: a shift shared by both lines, then each line on its own.

    Heights and paint widths stay the game's. Where the photo shows no clear paint the shift is carried through.
    """
    img, lm = mosaic(), line_map.load(key)
    q = np.load(FOLDER / "lines.npz")["q"]
    thin = np.clip(gaussian_filter(img, .5) - gaussian_filter(img, 3), 0, 25) / 25
    s = np.arange(0, lm.track.length, step)
    d = np.round(np.arange(-5, 5.01, .1), 2)

    def look(side, base, shifts):
        out = np.zeros((len(s), len(shifts)))
        for ds in (-1.5, -.5, .5, 1.5):
            b = lm.at(side, s + ds, 0) + side * PAINT / 2 if side != 2 else lm.at(2, s + ds, 0) - PAINT / 2
            pts = np.vstack([lm.track.point_at(s + ds, b + base + v) for v in shifts])
            out += sample(thin, to_pixel(q, pts)).reshape(len(shifts), len(s)).T / 4
        return out * lm.ok(side, s)[:, None]

    common = d[best_shift(look(1, 0, d) + look(-1, 0, d), .15)]
    common = gaussian_filter1d(common, 3, mode="wrap")
    fine = np.round(np.arange(-1.2, 1.21, .05), 2)
    new, moved = copy.deepcopy(lm), {}
    for side in lm.sides:
        v = look(side, common, fine)
        path = best_shift(v, .15)
        own = gaussian_filter1d(fine[path], 2, mode="wrap")
        seen = gaussian_filter1d(v[np.arange(len(s)), path], 4, mode="wrap")
        moved[side] = np.interp(np.arange(lm.n), s, common + own, period=lm.track.length)
        for col in (0, 1):
            new.edge[side][:, col] += moved[side]
        log(f"line {side:+d}: shift median |.| {np.median(abs(moved[side])):.2f}, 90 % {np.percentile(abs(moved[side]), 90):.2f}, "
            f"largest {abs(moved[side]).max():.2f} m; clear paint on {np.mean(seen[lm.ok(side, s)] > .3):.0%}")
    return new, moved
