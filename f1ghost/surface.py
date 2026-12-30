"""The road surface seen from above, in the map's own frame: pictures of many laps, laid flat on the road by the camera poses they were recognised with.
White lines and kerbs then lie where the cars' places say they are, and one more lap can be checked against them (``drift``)."""
import json
import subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import street, visual
from .street_export import load
from .street_map import Road

CELL, HALF = .05, 9.0                             # m: size of a cell; how far to each side of the reference line
NEAR, FAR = 6.0, 30.0                             # m ahead of the camera that are used
LEAST = 40                                        # points: only well recognised pictures


def cells(road):
    """3-D place of every cell, (along, across, 3)."""
    s = np.arange(0, road.length, CELL)
    d = np.arange(-HALF, HALF, CELL) + CELL / 2
    per = lambda v: np.interp(s, np.arange(road.n + 1) * road.length / road.n, np.r_[v, v[0]])  # noqa: E731
    p = np.column_stack([per(road.line[:, k]) for k in range(3)])
    q = np.roll(road.line, -2, 0) - np.roll(road.line, 2, 0)
    q = np.column_stack([per(q[:, 0]), per(q[:, 1])])
    q /= np.hypot(*q.T)[:, None]
    up = per(road.up)
    X = np.empty((len(s), len(d), 3), np.float32)
    X[..., 0] = p[:, None, 0] - q[:, None, 1] * d
    X[..., 1] = p[:, None, 1] + q[:, None, 0] * d
    X[..., 2] = p[:, None, 2] + up[:, None] * d
    return s, d, X


def colour(path, first, count, every):
    """Pictures as they are (1920 x 1080), in colour."""
    cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{(first + .5) / 50:.4f}", "-i", str(path), "-frames:v", str(count),
           "-vf", f"select='not(mod(n,{every}))',crop=1920:760:0:0", "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = 1920 * 760 * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as p:
        for _ in range(count):
            b = p.stdout.read(size)
            if len(b) < size:
                break
            yield np.frombuffer(b, np.uint8).reshape(760, 1920, 3)


def lap(args):
    """One lap laid flat: (along, across, 3) as bytes, 0 where nothing was seen."""
    video, work, code, frames, rows, out = args
    road = Road.load(Path(work) / "road.npz")
    s, d, X = cells(road)
    img, dist = np.zeros((len(s), len(d), 3), np.uint8), np.full((len(s), len(d)), 1e9, np.float32)
    wrong = visual.car_mask()
    left, right = (np.interp(s, *w, period=road.length) for w in limits(work, road))
    inside = (d[None] < left[:, None] + .3) & (d[None] > right[:, None] - .3)
    by = {int(r[1]): r for r in rows}
    first, last = frames
    for n, im in enumerate(colour(video, first, (last - first) // street.STEP + 1, street.STEP)):
        r = by.get(first + n * street.STEP)
        if r is None:
            continue
        R, C = r[5:14].reshape(3, 3), r[2:5]
        s0 = road.project(C[None])[0][0]
        k = (np.arange(int((s0 + 3) / CELL), int((s0 + FAR) / CELL))) % len(s)
        p = (X[k] - C.astype(np.float32)) @ R.T.astype(np.float32)
        z = p[..., 2]
        f, cx, cy, q = street.LENSES[int(r[18])]
        with np.errstate(all="ignore"):
            a, b = p[..., 0] / z, p[..., 1] / z
        w = 1 + q * (a * a + b * b)
        u, v = f * w * a + cx, f * w * b + cy                 # in the 1280 x 720 picture
        good = (z > NEAR) & (z < FAR) & (u > 2) & (u < 1277) & (v > 60) & (v < 500) & inside[k] & (z < dist[k])
        i, j = np.nonzero(good)
        if not len(i):
            continue
        u, v = u[i, j], v[i, j]
        ok = ~wrong[v.astype(int), u.astype(int)]
        i, j, u, v = i[ok], j[ok], u[ok] * 1.5 - .5, v[ok] * 1.5 - .5
        a, b = np.floor(u).astype(int), np.floor(v).astype(int)
        fu, fv = (u - a)[:, None], (v - b)[:, None]
        c = (im[b, a] * (1 - fu) + im[b, a + 1] * fu) * (1 - fv) + (im[b + 1, a] * (1 - fu) + im[b + 1, a + 1] * fu) * fv
        img[k[i], j] = np.clip(c, 1, 255)
        dist[k[i], j] = z[i, j]
    np.save(out, img)
    return code, float((img[..., 0] > 0).mean())


def limits(work, road):
    """((places, left), (places, right)): the measured walls, 7 m where none is known."""
    p = Path(work).parent / "street" / "walls.npz"
    if not p.exists():
        g = np.array([0.0])
        return (g, np.array([HALF])), (g, np.array([-HALF]))
    w = np.load(p)
    return tuple((w["s"], np.where(np.isfinite(w[k]), w[k], x)) for k, x in (("left", HALF), ("right", -HALF)))


def choose(circuit, many, codes=None):
    """[(car, first and last frame, rows)]: the best recognised laps, at most two of a car, spread over the race."""
    road, got = Road.load(circuit.work / "road.npz"), []
    for c in codes or circuit.codes:
        r = load(circuit.work.parent / "pose", c)
        if r is None:
            continue
        r = r[(r[:, 14] >= LEAST) & np.isin(r[:, 18], (0, 5, 6, 7))]
        r[:, 18] = circuit.top.get(c, 0)
        if len(r) < 1000:
            continue
        n = np.floor(r[:, 16] / road.length)
        for k in np.unique(n)[1:-1]:
            q = r[n == k]
            s = road.project(q[:, 2:5])[0]
            holes = np.diff(np.r_[0, np.sort(s), road.length])
            if q[-1, 0] - q[0, 0] < 130 and np.median(np.diff(q[:, 0])) < .5:
                got.append((holes[holes > 25].sum() + 0.0, c, (int(q[0, 1]), int(q[-1, 1])), q))
    got.sort(key=lambda x: x[0])
    out, of = [], {}
    for x in got:
        if of.get(x[1], 0) < 2 and len(out) < many:
            of[x[1]] = of.get(x[1], 0) + 1
            out.append(x[1:])
    return out, [x[0] for x in got[:many]]


def grey(img):
    g = img.astype(np.float32).mean(2)
    g[img[..., 0] == 0] = np.nan
    return g


def flat(g, w=20):
    """Brightness against its surroundings, for comparing pictures taken in different light."""
    from scipy.ndimage import uniform_filter
    k = np.isfinite(g).astype(np.float32)
    v = np.where(k > 0, g, 0)
    m = uniform_filter(v, (2 * w, w)) / np.maximum(uniform_filter(k, (2 * w, w)), 1e-3)
    return np.where(k > 0, v - m, 0), k


def drift(g, ref, piece=400, most=14, along=20):
    """How far a lap lies beside the reference surface, per ``piece`` cells: (m to the left, m along, likeness)."""
    from scipy.fft import irfft2, rfft2
    a, ka = flat(g)
    b, kb = flat(ref)
    shape, out = (512, 400), []
    for i in range(0, len(g) - piece + 1, piece):
        A, KA, best = a[i:i + piece], ka[i:i + piece], (np.nan, np.nan, 0.0)
        r = np.arange(i - along, i + piece + along) % len(g)       # the reference with a margin along
        B, KB = b[r], kb[r]
        fa, fk, f2, gb, gk, g2 = (rfft2(v, shape) for v in (A, KA, A * A, B, KB, B * B))
        at = lambda p, q: irfft2(p.conj() * q, shape)[:2 * along + 1, np.arange(-most, most + 1)]  # noqa: E731
        n = at(fk, gk)
        score = np.where(n > .1 * A.size, at(fa, gb) / np.sqrt(np.maximum(at(f2, gk) * at(fk, g2), 1e-3)), -1)
        y, x = np.unravel_index(score.argmax(), score.shape)
        if score[y, x] > 0 and 0 < x < 2 * most:
            l, m, q = score[y, x - 1:x + 2]
            best = (-(x - most + (.5 * (l - q) / (l - 2 * m + q) if l - 2 * m + q < 0 else 0)) * CELL, -(y - along) * CELL, float(m))
        out.append(best)
    return np.array(out)


def moved(img, left, along, piece=400):
    """A lap put on the reference: moved sideways and along by smoothly changing amounts."""
    n, m = img.shape[:2]
    c = (np.arange(len(left)) + .5) * piece
    x, y = (np.interp(np.arange(n), c, np.nan_to_num(v)) / CELL for v in (left, along))
    i = np.clip(np.round(np.arange(n) + y).astype(int), 0, n - 1)
    j = np.arange(m)[None] + np.round(x).astype(int)[:, None]
    out = img[i[:, None], np.clip(j, 0, m - 1)]
    out[(j < 0) | (j >= m)] = 0
    return out


def _median(a):
    a, least = a
    a = np.sort(a, axis=0)                                       # not seen = 0 comes first
    n = (a[..., 0] > 0).sum(0)
    i = np.minimum(len(a) - n + (n - 1) // 2, len(a) - 1)
    return np.where((n >= least)[..., None], np.take_along_axis(a, i[None, ..., None], 0)[0], 0)


def median(laps, least=3, chunk=1000):
    """The middle of all laps, cell by cell; 0 where fewer than ``least`` saw it."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(_median, [(np.stack([x[i:i + chunk] for x in laps]), least) for i in range(0, len(laps[0]), chunk)])))


def build(circuit, out, many=16, workers=6, codes=None, log=print):
    out = Path(out)
    (out / "laps").mkdir(parents=True, exist_ok=True)
    laps, holes = choose(circuit, many, codes)
    log(f"{len(laps)} laps: {[x[0] for x in laps]}; m not seen {np.round(holes).astype(int).tolist()}", flush=True)
    todo = [(str(circuit.video / f"{c}.mp4"), str(circuit.work), c, fr, q, str(out / "laps" / f"{i:02d}_{c}.npy")) for i, (c, fr, q) in enumerate(laps)]
    with ProcessPoolExecutor(workers) as pool:
        for c, share in pool.map(lap, [t for t in todo if not Path(t[5]).exists()]):
            log(f"{c}: {share:.0%} of the surface", flush=True)
    img = [np.load(t[5]) for t in todo]
    ref = median(img)
    with ProcessPoolExecutor(workers) as pool:
        for turn in range(2):
            off = list(pool.map(drift, [grey(x) for x in img], [grey(ref)] * len(img)))
            D = np.stack(off)                              # laps, pieces, (left, along, likeness)
            D[D[..., 2] < .25, :2] = np.nan
            D[..., :2] -= np.nanmean(D[..., :2], 0)          # the reference is the middle of all laps: nobody is given preference
            ref = median(list(pool.map(moved, img, D[..., 0], D[..., 1])))
            log(f"round {turn}: single laps lie {np.nanmedian(np.abs(D[..., 0])):.3f} m (median) beside the middle of all, 95 % {np.nanpercentile(np.abs(D[..., 0]), 95):.2f}; "
                f"along {np.nanmedian(np.abs(D[..., 1])):.2f}; compared at {np.isfinite(D[..., 0]).mean():.0%}", flush=True)
    np.savez_compressed(out / "surface.npz", image=ref, cell=CELL, half=HALF)
    np.save(out / "offsets.npy", D)
    (out / "laps.json").write_text(json.dumps([dict(car=c, frames=fr, t=[float(q[0, 0]), float(q[-1, 0])]) for c, fr, q in laps]))
    return ref
