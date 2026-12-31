"""The pit lane as a route of its own: its two painted lines from the game's model, and the cars that drive it."""
import json
import os
import time
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from . import line_map, race
from .ac_files import AC_TRACK, load_inverse
from .centerline import Track
from .fast import OUT, Fitter
from .onboard import LineMap, car_mask
from .session import Session, output_dir

FROM, TO = 3650, 320              # m on the main track: where the pit lane has both lines of its own
LEAVE, JOIN = 3560, 420           # m: the route bends from the track to the pit lane and back within these


def build(key):
    """``pit_map.npz``: the route's centre and, every metre along it, both lines (inner, outer, height)."""
    main = line_map.load(key)
    track, inverse, L = main.track, load_inverse(key), main.track.length
    n = int(L)
    meshes = line_map.read_meshes(AC_TRACK.parent / "ks_red_bull_ring.kn5", {line_map.LINE_MATERIAL})
    strips = line_map.cross_sections(meshes, lambda q: track.project(inverse(q)), n, reach=45.0)
    s, xy = [], []
    for k in list(range(FROM, n)) + list(range(0, TO - 28)):
        right = float(main.at(-1, k, 0))
        c = [a for a in strips[k] if a[0] < right - 1 and a[1] - a[0] < .295]          # the pit lane's two lines are 0.26 m wide
        if len(c) >= 2:
            s.append(k if k >= FROM else k + L)
            xy.append(track.point_at(np.array([float(k)]), np.array([(c[-1][0] + c[-2][1]) / 2]))[0])
    s, xy = np.array(s), np.array(xy)
    keep = np.r_[True, np.hypot(*np.diff(xy, axis=0).T) > .05]
    s, xy = s[keep], xy[keep]
    rest = np.arange(JOIN, LEAVE, 2.0)
    path = np.vstack([track.point_at(rest, np.zeros(len(rest))), xy[::2]])
    route = Track(path, spacing=1.0)
    m = int(route.length)
    st = line_map.cross_sections(meshes, lambda q: route.project(inverse(q)), m, reach=11.0)
    left, right, work = (np.full((m, 3), np.nan) for _ in range(3))
    for k in range(m):
        a = [q for q in st[k] if .7 < q[0] < 7]
        b = [q for q in st[k] if -7 < q[1] < -.7]
        if a:
            q = min(a, key=lambda q: q[0])
            left[k] = q[0], q[1], q[2]
        if b:
            q = max(b, key=lambda q: q[1])
            right[k] = q[1], q[0], q[3]
            c = [w for w in st[k] if w[1] < q[0] - 1 and w[1] - w[0] > .295]         # third line: edge of the working lane, 0.31 m wide
            if c:
                work[k] = c[-1][1], c[-1][0], c[-1][3]
    np.savez(output_dir(key) / "pit_map.npz", xy=route.xy, left=left, right=right, work=work)
    return route, left, right


def load(key):
    path = output_dir(key) / "pit_map.npz"
    if not path.exists():
        build(key)
    with np.load(path) as z:
        return LineMap(Track(z["xy"], spacing=1.0), z["left"], z["right"], scale=1.0014475, extra=z["work"])


def visits(key, side=-6.0):
    """[(code, first time, last time)]: stretches in which the feed has a car at least 6 m right of the racing line between
    pit entry and exit. Taken from the positions, not from the feed's list of stops, which leaves out cars that retire in the pits."""
    session, main, out = Session(key), line_map.load(key), []
    for d_ in session.drivers:
        code = d_["name_acronym"]
        end = race.Feed(key, code, main).end
        t, xyz = session.location(d_["driver_number"])
        k = (t > 10) & (t < min(end + 5, session.nominal_end(d_["driver_number"])))
        t, xyz = t[k], xyz[k]
        s, d = main.track.project(xyz[:, :2])
        i = np.flatnonzero((d < side) & ((s > LEAVE) | (s < JOIN)))
        for q in np.split(i, np.flatnonzero(np.diff(t[i]) > 5) + 1):
            if len(q) > 8:
                out.append((code, float(t[q[0]]) - 2.5, float(t[q[-1]]) + 2.5, None))
    return out


class Route:
    """The feed's place along the pit route."""

    def __init__(self, key, code, lmap, t0, t1):
        t, xyz = Session(key).location(ch.number(key, code))
        k = (t > t0 - 4) & (t < t1 + 4)
        s, d = lmap.track.project(xyz[k][:, :2])
        L = lmap.track.length
        self.t, self.s, self.d = t[k], np.unwrap(s, period=L), d
        self.s = np.maximum.accumulate(self.s)

    def at(self, t):
        t = np.asarray(t, float) + race.FEED_LATE
        s = np.interp(t, self.t, self.s)
        return s, np.maximum(np.interp(t + .15, self.t, self.s) - np.interp(t - .15, self.t, self.s), 0) / .3


def candidates(fit, lmap, img, s, v, dt, before, yaw0, s_before):
    left, right = float(lmap.at(1, s, 0)), float(lmap.at(-1, s, 0))
    starts = [[s + a, d, y, 0, 0] for a in (0,) for d in np.arange(right - 4.4, left + .3, 1.1) for y in (-.25, -.08, .08, .25)]
    rows = [race.usable(fit.fit(img, starts, race.SIGMA * [1, 1, 2, 1, 1], (36, 18, 9)), left, right, 5.5)]
    if len(before):
        b = before[:4, race.X]
        go = np.column_stack([s + .9 * (b[:, 0] - s_before), b[:, 1] + v * np.sin(b[:, 2] - yaw0) * dt, b[:, 2], .7 * b[:, 3:5]])
        rows.append(race.usable(fit.fit(img, go, race.SIGMA * [1, .7, 1, 1, 1], (16, 9), means=go * [1, 1, 1, 0, 0]), left, right, 5.5))
    return race.prune(np.vstack(rows))


def job(args):
    key, code, t0, t1, tag = args
    out = race.RACE / tag / f"{code}_{int(t0):05d}.npz"
    if out.exists():
        return None
    lmap = load(key)
    _, cam, yaw0 = race.setup(key, code)
    fit, feed = Fitter(lmap, cam, car_mask(), hidden=.1), Route(key, code, lmap, t0, t1)
    f0 = int(np.ceil(race.frame_of(code, t0) / race.EVERY)) * race.EVERY
    count = int((race.frame_of(code, t1) - f0) / race.EVERY)
    t = (f0 + race.EVERY * np.arange(count) - ch.lights(code)) / ch.FPS + ch.LIGHTS_T
    s, v = feed.at(t)
    rows, which, before = [], [], np.zeros((0, OUT))
    for n, img in enumerate(race.stream(code, f0, count)):
        before = candidates(fit, lmap, img, s[n], v[n], race.EVERY / ch.FPS, before, yaw0, s[max(n - 1, 0)])
        rows.append(before.astype(np.float32))
        which.append(np.full(len(before), n, np.int32))
    done = len(rows)
    lost = np.array([not len(r) or r[0, race.SC] < 5 for r in rows])
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, t=t[:done], s=s[:done], v=v[:done], lost=lost, bright=np.zeros(done, np.uint8), which=np.concatenate(which),
                        rows=np.vstack(rows), camera=np.array([cam.f, cam.k1, cam.h, cam.pitch, cam.roll, yaw0]))
    tmp.rename(out)
    return f"{code} {t0:.0f}-{t1:.0f}: {np.mean(~lost):.0%} found"


def run(key, tag="pit", workers=12, log=print):
    (race.RACE / tag).mkdir(parents=True, exist_ok=True)
    load(key)
    v = visits(key)
    (race.RACE / tag / "visits.json").write_text(json.dumps(v))
    log(f"{len(v)} pit visits", flush=True)
    with Pool(workers) as pool:
        for m in pool.imap_unordered(job, [(key, c, a, b, tag) for c, a, b, _ in v]):
            log(time.strftime("%H:%M:%S"), m, flush=True)
    (race.RACE / tag / "DONE").write_text(time.strftime("%F %T"))
