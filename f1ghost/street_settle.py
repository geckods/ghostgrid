"""The backward map laid on the forward one. Inside, the backward map is precise (cars agree with each other to a decimetre or two), but as a whole it lies up to a metre and
a half beside the forward map, differently from place to place: nothing but a few drawn places ties the two together. What ties them everywhere is the traffic: many
cars on many laps drive the same line on average whichever way their camera looks. The correction at a place is therefore the middle of what the *other* cars' backward
places differ from the forward cars' usual line there; a car's own places never enter its own correction, so what it did differently stays as measured.
Along the road the drawn places (street_drawn) say how far it is off."""
from pathlib import Path

import numpy as np

from . import street_map, street_unfold

STEP = 10.0          # m between the corrections' supports
CELL = 25.0          # m over which the usual line is taken
AHEAD = {"austria": 1.4}      # m the backward map lies too far on along the road where no drawn place says so: from the cars that followed LEC (391 sightings); the other
#                               cars' followers saw 1.55 m before and .15 m after it


def pieces(circuit, length):
    """Stretches (from, to) of the map without a joint in between; the correction may jump from one to the next."""
    w = street_unfold.load(circuit.work)
    if w is None:
        return [(0.0, length)]
    s = np.arange(0, length, 1.0)
    e = np.flatnonzero(np.diff(np.r_[1, w.inside(s).astype(int), 1]))
    return [(s[a], s[min(b, len(s) - 1)]) for a, b in zip(e[::2], e[1::2])]


def fit(s, e, run, parts, sigma, bend, slope, size):
    """Smooth curves through the errors ``e`` at ``s``, one value per run and place, runs that disagree count little. ``bend``: m the curve may bend within 100 m,
    ``slope``: m it may change in 100 m, ``size``: m it is large. [(places, values, how sure)]"""
    out = []
    for a, b in parts:
        k = (s >= a) & (s <= b)
        n = max(2, int(np.ceil((b - a) / STEP)) + 1)
        g = np.linspace(a, b, n)
        if not k.any():
            out.append((g, np.zeros(n), np.full(n, 9.0)))
            continue
        key = np.round((s[k] - a) / STEP).astype(int).clip(0, n - 1) * 100000 + run[k].astype(int)
        u, at = np.unique(key, return_inverse=True)
        y, i, w = np.array([np.median(e[k][at == j]) for j in range(len(u))]), u // 100000, np.ones(len(u))
        D = np.diff(np.eye(n), axis=0) * (100 / STEP) / slope * np.sqrt(STEP / 100)
        B = np.diff(np.eye(n), 2, axis=0) * (100 / STEP) ** 2 / bend * np.sqrt(STEP / 100) if n > 2 else np.zeros((0, n))
        for _ in range(8):
            H = D.T @ D + B.T @ B + np.eye(n) / size ** 2 / n
            H[np.arange(n), np.arange(n)] += np.bincount(i, w / sigma ** 2, n)
            x = np.linalg.solve(H, np.bincount(i, w * y / sigma ** 2, n))
            w = 1 / (1 + ((y - x[i]) / sigma / 2) ** 2)
        out.append((g, x, np.sqrt(np.diag(np.linalg.inv(H)))))
    return out


def at(curves, s):
    """Value, slope (per m) and uncertainty at ``s``; zero and 9 m where there is no curve (in a joint)."""
    v, d, u = np.zeros(len(s)), np.zeros(len(s)), np.full(len(s), 9.0)
    for g, x, q in curves:
        k = (s >= g[0] - 1) & (s <= g[-1] + 1)
        v[k], u[k], d[k] = np.interp(s[k], g, x), np.interp(s[k], g, q), np.interp(s[k], g, np.gradient(x, g))
    return v, d, u


def usual(circuit, road, least=60):
    """The forward cameras' usual line in the map's own frame, and the usual direction of the nose on it: two functions of the place."""
    r = [np.load(p)["rows"] for p in sorted((circuit.work.parent / "pose").glob("*.npz"))]
    r = np.vstack([np.pad(x, ((0, 0), (0, 19 - x.shape[1])), constant_values=-1) for x in r])          # older files do not say which lens
    r = r[(r[:, 14] >= least) & np.isfinite(r[:, 2]) & (r[:, 18] != 3)]
    s, d, _ = road.project(r[:, 2:5])
    n = int(road.length // CELL) + 1
    i = (s % road.length // CELL).astype(int)
    k = np.bincount(i, minlength=n) > 30

    def middle(v):
        m = np.array([np.median(v[i == j]) for j in np.flatnonzero(k)])
        return lambda x: np.interp(x % road.length, np.flatnonzero(k) * CELL + CELL / 2, m, period=road.length)
    return middle(d), middle(nose(road, r, s))


def nose(road, r, s, back=False):
    """Direction the car points to, against the road's."""
    f = r[:, 11:14] * (-1 if back else 1)
    return (np.arctan2(f[:, 1], f[:, 0]) - road.heading(s) + np.pi) % (2 * np.pi) - np.pi


def against(road, r, folders, code):
    """The backward places ``r`` against pictures of the same car that the drawing placed: rows of (place, along)."""
    out = [np.zeros((0, 2))]
    s = np.unwrap(road.project(r[:, 2:5])[0], period=road.length)
    for p in (p for f in folders for p in sorted(Path(f).glob(code + "_?????.npz"))):
        a = np.load(p)["rows"]
        a = a[(a[:, 14] >= 40) & (a[:, 0] >= r[0, 0]) & (a[:, 0] <= r[-1, 0])]
        i = np.searchsorted(r[:, 0], a[:, 0]).clip(1, len(r) - 1)
        k = r[i, 0] - r[i - 1, 0] < .9
        if k.any():
            q = road.project(a[k, 2:5])[0]
            out.append(np.column_stack([q, (np.interp(a[k, 0], r[:, 0], s) - q + road.length / 2) % road.length - road.length / 2]))
    return np.vstack(out)


def settle(circuit, source, drawn, out, log=print):
    """Rows of every file of ``source`` corrected, into ``out``. ``drawn`` folders of drawn places (none: nothing is changed along the road)."""
    source, out = Path(source), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    road, files = street_map.frame(circuit.work), sorted(source.glob("*.npz"))
    (line, way), parts, L = usual(circuit, road), pieces(circuit, road.length), road.length
    side, along, last = [], [], {}
    for j, p in enumerate(files):
        r = np.load(p)["rows"]
        r = r[r[:, 14] >= 100]
        if len(r) < 30:
            continue
        s, d, _ = road.project(r[:, 2:5])
        side.append(np.column_stack([s % L, d - line(s), np.full(len(s), j), nose(road, r, s, True) - way(s)]))
        q = against(road, r, drawn, p.stem[:3])
        along.append(np.column_stack([q[:, 0] % L, q[:, 1], np.full(len(q), j)]))
    side, along = np.vstack(side), np.vstack(along)
    who = np.array([p.stem[:3] for p in files])
    for p in files:
        z = dict(np.load(p))
        r, a, b = z["rows"].copy(), side[who[side[:, 2].astype(int)] != p.stem[:3]], along[who[along[:, 2].astype(int)] != p.stem[:3]]
        S, T = fit(*a[:, :3].T, parts, .4, 4.0, 4.0, 1.5), fit(a[:, 0], a[:, 3], a[:, 2], parts, .02, .1, .1, .05)
        k = np.flatnonzero(r[:, 14] > 0)
        s, d, _ = road.project(r[k, 2:5])
        h = road.heading(s)
        v, _, u = at(S, s % L)
        w = at(fit(*b.T, parts, 1.5, 16.0, 13.0, 3.0), s % L)[0] if len(b) else 0 * s + AHEAD.get(circuit.name, 0.0)
        r[k, 2] -= w * np.cos(h) - v * np.sin(h)
        r[k, 3] -= w * np.sin(h) + v * np.cos(h)
        turn = at(T, s % L)[0]                                   # the map is turned by this much there: the pose turns back with it
        c, n, o, e = np.cos(turn), np.sin(turn), 0 * turn, 0 * turn + 1
        r[k, 5:14] = (r[k, 5:14].reshape(-1, 3, 3) @ np.stack([c, -n, o, n, c, o, o, o, e], 1).reshape(-1, 3, 3)).reshape(-1, 9)
        z["rows"] = r
        np.savez(out / p.name, moved=np.column_stack([r[k, 0], s, w, v, turn, u]), **z)
        last[p.stem] = np.median(np.abs(d - v - line(s)))
        log(f"{p.stem}: moved sideways {np.median(np.abs(v)):.2f} m (most {np.abs(v).max():.2f}), along {np.median(np.abs(w)):.2f} m, turned {np.degrees(np.median(np.abs(turn))):.2f} deg; from the usual line {np.median(np.abs(d - line(s))):.2f} -> {last[p.stem]:.2f} m", flush=True)
    return last
