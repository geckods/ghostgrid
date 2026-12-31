"""Places along the road and the speed channel as one path. A single picture on a straight can be metres wrong along the road (little in it changes with a
few metres), and neighbouring pictures share the error, so it passes any check of one against the next. The speed channel cannot tell where a car is, but how
far it went between two pictures: to decimetres in a second. The path with the smallest weighted misfit to both is found; a picture far from it counts little.
A sample is still only "measured" where a picture was recognised."""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d

from . import fetch
from .session import Session, epoch

RATE = 10
PICTURE = 1.0                       # m: usual error of a picture along the road
LEAST = .15                         # m
ROLL = .1                           # m: usual error of the distance driven in one step of 0.1 s ...
ANCHOR = 4.0                        # m: error of a place of the feed (3.7 a second, neighbours share theirs)
LATE = .08                          # s: ... and of the speed channel's clock, which matters when braking
HELD, JUMP = .6, 2.0                # s, m/s: a speed repeated for so long that then changes by so much at once was not read, only repeated
STEP = 25.0                         # m: spacing of the places where the length of the map's line is compared with the distance driven


def frozen(t, v, throttle):
    """Readings that only repeat an old one. When telemetry drops out the feed goes on sending the last speed with new times (LEC, lap 1 in Austria: 186 km/h for 2 s of
    braking from 186 to 141, then 141 for 3 s). To be told from a car that really keeps its speed: it lasts, and ends with a jump. Flat out at the top end of a straight
    and behind the pit limiter a car does keep its speed until it brakes."""
    e = np.r_[0, np.flatnonzero(np.diff(v)) + 1, len(v)]
    out = np.zeros(len(v), bool)
    for i, j in zip(e, e[1:-1]):
        if j - i > 1 and t[j] - t[i] >= HELD and abs(v[j] - v[i]) > JUMP and v[i] > 25 and not (v[i] > 69 and np.median(throttle[i:j]) >= 95):
            out[i + 1:j] = True
    return out


def channel(key, number, dies=None):
    """(t, speed in m/s) of the feed. A car that loses its power keeps the last speed it sent for the rest of the race (SAI in Austria: 52 m/s for an hour, while
    it stands beside the pit wall). ``dies``: rows (t, speed) from then on, read from the pictures; the last is when they stand still."""
    r = fetch.get(f"car_data?session_key={key}&driver_number={number}")
    t, v = np.array([epoch(a["date"]) for a in r]) - Session(key).t0, np.array([a["speed"] for a in r], float) / 3.6
    o = np.argsort(t, kind="stable")
    k = np.r_[True, np.diff(t[o]) > .01]
    t, v, full = t[o][k], v[o][k], np.array([a.get("throttle") or 0 for a in r], float)[o][k]
    k = ~frozen(t, v, full)                             # what is left out here is a silence like any other
    t, v = t[k], v[k]
    if dies:
        q = np.array(dies, float) + [.35, 0]            # on the feed's clock, which is that much behind the pictures
        k = t < q[0, 0] - .2
        t, v = np.r_[t[k], q[:, 0], np.arange(q[-1, 0] + .3, t[-1], .3)], np.r_[v[k], q[:, 1], np.zeros(len(np.arange(q[-1, 0] + .3, t[-1], .3)))]
    return t, v


def pace(A):
    """Speeds on the map's line from pictures about a second apart: rows t, place, speed, seconds between."""
    t, s = A[:, 0], A[:, 1]
    j = np.searchsorted(t, t + .75)
    k = np.flatnonzero(j < len(t))
    j = j[k]
    dt = t[j] - t[k]
    ok = dt < 1.25
    return np.column_stack([(t[k] + t[j]) / 2, (s[k] + s[j]) / 2, (s[j] - s[k]) / dt, dt])[ok]


def delay(P, feed, grid=np.arange(-.6, .61, .02)):
    """s by which the speed channel is behind the pictures: where the two speeds fit best."""
    t, v = feed
    way = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]
    P = P[P[:, 2] > 12]
    if len(P) < 50:
        return np.nan
    e = [np.median(np.abs((np.interp(P[:, 0] + P[:, 3] / 2 + g, t, way) - np.interp(P[:, 0] - P[:, 3] / 2 + g, t, way)) / P[:, 3] / P[:, 2] - 1)) for g in grid]
    i = int(np.clip(np.argmin(e), 1, len(grid) - 2))
    a, b, c = e[i - 1:i + 2]
    return grid[i] + (grid[1] - grid[0]) * (a - c) / (2 * (a - 2 * b + c)) if a - 2 * b + c > 0 else grid[i]


def stretch(P, feed, late, length):
    """Rows place, metres on the map's line per metre driven (a car cuts a bend or takes the outside)."""
    t, v = feed
    w = np.interp(P[:, 0] + late, t, v)
    k = (w > 12) & (P[:, 2] > 8)
    return np.column_stack([P[k, 1] % length, P[k, 2] / w[k]])


def scale(rows, length):
    """The same for every place, from all cars."""
    g = np.arange(0, length, STEP)
    i = np.round(rows[:, 0] / STEP).astype(int) % len(g)
    o = np.argsort(i, kind="stable")
    cut = np.searchsorted(i[o], np.arange(len(g) + 1))
    m = np.array([np.median(rows[o[a:b], 1]) if b - a >= 20 else np.nan for a, b in zip(cut, cut[1:])])
    good = np.isfinite(m)
    m = np.interp(g, g[good], m[good], period=length) if good.any() else np.ones(len(g))
    return g, gaussian_filter1d(np.clip(m, .8, 1.25), 1.0, mode="wrap")


def detours(A, feed, late, slow=25.0, least=25.0):
    """[(from, to)]: slow stretches in which a car drove at least ``least`` m more than it got ahead: an escape road and back, a spin. The pictures of the 8 s before and the
    12 s after say so, each among themselves at one. Ordinary corners cost up to 20 m (the inside line). There the distance driven says nothing about the place."""
    T = np.arange(A[0, 0], A[-1, 0], 1 / RATE)
    v = np.interp(T + late, *feed)
    o = A[:, 1] - np.interp(A[:, 0], T, np.cumsum(v) / RATE)
    e = np.flatnonzero(np.diff(np.r_[0, v < slow, 0].astype(int)))
    out = []
    for i, j in zip(e[::2], e[1::2] - 1):
        b, f = o[(A[:, 0] > T[i] - 8) & (A[:, 0] <= T[i])], o[(A[:, 0] >= T[j]) & (A[:, 0] < T[j] + 12)]
        if len(b) < 8 or len(f) < 8 or np.median(f) - np.median(b) > -least:
            continue
        if max(np.median(np.abs(q - np.median(q))) for q in (b, f)) < 6:
            out.append((T[i], T[j]))
    return out


def path(A, feed, late, line, length, rough, rounds=6, error=None, anchors=None, tails=None, free=()):
    """(t, place) ten times a second from the first to the last picture. ``rough``: function of t, only used to look up the scale of the line.
    ``free``: stretches of time in which the distance driven does not count (``detours``). ``anchors``: places of the feed, rows like A. ``tails``: rough places before the first and after the last picture, so that the path goes on there."""
    size = np.full(len(A), PICTURE) if error is None else np.interp(A[:, 1] % length, *error, period=length)
    if anchors is not None and len(anchors):
        k = (anchors[:, 0] > A[:, 0].min()) & (anchors[:, 0] < A[:, 0].max())
        A, size = np.vstack([A[:, :2], anchors[k]]), np.r_[size, np.full(k.sum(), ANCHOR)]
    if tails is not None and len(tails):
        A, size = np.vstack([A[:, :2], tails]), np.r_[size, np.full(len(tails), ANCHOR)]
    t0, t1 = np.floor(A[:, 0].min() * RATE) / RATE, np.ceil(A[:, 0].max() * RATE) / RATE
    t = np.arange(round(t0 * RATE), round(t1 * RATE) + 1) / RATE
    n, m = len(t), (t[1:] + t[:-1]) / 2
    v = np.interp(m + late, *feed)
    a = np.gradient(np.interp(t + late, *feed), t)
    go = v / RATE * np.interp(rough(m) % length, *line, period=length)
    i = np.clip(np.searchsorted(feed[0], m + late) - 1, 0, len(feed[0]) - 2)
    wait, jump = np.diff(feed[0])[i], np.abs(np.diff(feed[1]))[i]
    known = wait < 1.5
    w = 1 / (ROLL ** 2 + (np.abs(a[1:] + a[:-1]) / 2 * LATE / RATE) ** 2)
    w = np.where(wait > HELD, 1 / (1 / w + (jump / 2 / RATE) ** 2), w)      # a short silence: the speed was somewhere between the two readings
    w = np.where(known, w, np.minimum(w, 1.0))         # a long one: 1 m a step
    for a, b in free:
        k = (m > a) & (m < b)
        w[k], go[k] = 1.0, 0.0
    u = (A[:, 0] - t[0]) * RATE
    j = np.minimum(u.astype(int), n - 2)
    u = u - j
    base = np.r_[0, np.cumsum(go)]                      # solved as a correction to the distance driven: small numbers
    y, r = A[:, 1] - (base[j] * (1 - u) + base[j + 1] * u), np.ones(len(A))
    for q in range(rounds):
        p = r / size ** 2
        d, e = np.full(n, 1e-9), np.zeros(n)
        d[:-1] += w
        d[1:] += w
        e[1:] -= w
        b = np.zeros(n)
        np.add.at(d, j, p * (1 - u) ** 2)
        np.add.at(d, j + 1, p * u ** 2)
        np.add.at(e, j + 1, p * u * (1 - u))
        np.add.at(b, j, p * (1 - u) * y)
        np.add.at(b, j + 1, p * u * y)
        x = solveh_banded(np.vstack([e, d]), b)
        r = 1 / (1 + ((y - x[j] * (1 - u) - x[j + 1] * u) / (1.5 * size)) ** 2)
    return t, base + x


def errors(rows, length, step=50.0):
    """How far pictures usually are from such paths, by place: rows (place, difference) of all cars. Corners show the place well, straights do not."""
    g = np.arange(0, length, step)
    i = np.round(rows[:, 0] / step).astype(int) % len(g)
    o = np.argsort(i, kind="stable")
    cut = np.searchsorted(i[o], np.arange(len(g) + 1))
    m = np.array([1.48 * np.median(np.abs(rows[o[a:b], 1])) if b - a >= 20 else PICTURE for a, b in zip(cut, cut[1:])])
    return g, np.clip(gaussian_filter1d(m, .7, mode="wrap"), LEAST, 4)


def places(circuit, tabs, number, length, feeds, step=10.0):
    """{car: rows t, place on the map's line} from the feed's positions, where the session has them. What lies between the two lines is learned from all
    cars by place, and one delay for each car."""
    from .pipeline import load_track
    session = Session(circuit.key)
    try:
        track = load_track(circuit.key)
    except FileNotFoundError:
        return {}
    R, names = [], list(tabs)
    for i, c in enumerate(names):
        t, xyz = session.location(number[c])
        if len(t) < 50:
            continue
        v = tabs[c]
        k = (t > v["t"][0]) & (t < v["t"][-1]) & np.r_[False, np.abs(np.diff(xyz[:, :2], axis=0)).sum(1) > 0]
        if k.sum() < 50:
            continue
        t, s = t[k], track.project(xyz[k][:, :2])[0] * length / track.length
        x, w = np.interp(t, v["t"], v["s"]), np.interp(t, *feeds[c])
        e = (x - s + length / 2) % length - length / 2
        j = np.clip(np.round((t - v["t"][0]) * RATE).astype(int), 0, len(v["t"]) - 1)
        R.append(np.column_stack([t, x - e, e, w, v["basis"][j] == "measured", np.full(len(t), i)])[np.abs(e) < 60])
    if not R:
        return {}
    R = np.vstack(R)
    grid, own, car = np.arange(0, length, step), np.zeros(len(names)), R[:, 5].astype(int)
    good = (R[:, 4] > 0) & (R[:, 3] > 5)
    cell = np.round(R[:, 1] / step).astype(int) % len(grid)
    o = np.flatnonzero(good)
    o = o[np.argsort(cell[o], kind="stable")]
    cut = np.searchsorted(cell[o], np.arange(len(grid) + 1))
    for _ in range(4):
        y = R[:, 2] - R[:, 3] * own[car]
        base = np.array([np.median(y[o[a:b]]) if b - a > 5 else np.nan for a, b in zip(cut, cut[1:])])
        ok = np.isfinite(base)
        if ok.sum() < 10:
            return {}
        left = R[:, 2] - np.interp(R[:, 1] % length, grid[ok], base[ok], period=length)
        own = np.array([np.median((left / np.maximum(R[:, 3], 1))[(car == i) & good & (R[:, 3] > 12)]) if ((car == i) & good & (R[:, 3] > 12)).sum() > 20 else np.nan for i in range(len(names))])
        own = np.where(np.isfinite(own), own, np.nanmedian(own))
    x = R[:, 1] + np.interp(R[:, 1] % length, grid[ok], base[ok], period=length) + R[:, 3] * own[car]
    return {c: np.column_stack([R[car == i, 0], x[car == i]]) for i, c in enumerate(names) if (car == i).any()}


def _first(a):
    t, s, ok, key, number, length, dies = a
    A, feed = np.column_stack([t, s])[ok], channel(key, number, dies)
    P = pace(A) if len(A) > 50 else np.zeros((0, 4))
    late = delay(P, feed) if len(feed[0]) > 100 else np.nan
    return A, feed, late, stretch(P, feed, late, length) if np.isfinite(late) else np.zeros((0, 2))


def _second(a):
    t, A, feed, late, line, length, error, anchors, lights, s, slot, dies = a
    if len(A) < 50 or len(feed[0]) < 100:
        return None
    m = A[:, 0] < lights + .1                           # standing on the grid, where that was measured: the start goes from there
    B = np.vstack([A[m]] * 20 + [A[~m]]) if m.sum() >= 5 else A
    out = np.isfinite(s) & ((t > A[-1, 0] + .05) | ((t < A[0, 0] - .05) & (t > lights + (1 if slot is None else 60))))        # its places there are the feed's, corrected (street_export.carried)
    tails = np.column_stack([t[out], s[out]])[::3]
    if dies:                                            # the feed's places die with its speeds: nothing but the way it rolled on
        tails = np.zeros((0, 2))
    if slot is not None and A[0, 0] > lights:           # not seen on the grid: it stood in its slot
        w = np.arange(min(t[0], lights - 5), lights + .2, .1)
        tails = np.vstack([np.column_stack([w, np.full(len(w), slot)])] * 5 + [tails])
    q, x = path(B, feed, late, line, length, lambda m: np.interp(m, t, s), error=error, anchors=anchors, tails=tails, free=detours(A, feed, late))
    if dies:
        m = np.arange(q[-1], t[-1], 1 / RATE) + .5 / RATE
        q, x = np.r_[q, m + .5 / RATE], np.r_[x, x[-1] + np.cumsum(np.interp(m + late, *feed)) / RATE]
    return np.where((t >= q[0]) & (t <= q[-1]), np.interp(t, q, x), np.nan)


def steady(circuit, tabs, length, pool, slots=None):
    """Moves the places of all cars' tables (columns t, s, d, yaw, basis) onto such paths, sideways along the car's own heading; in gaps the path is only the
    speed channel between the pictures around, and the sample stays a gap. Returns what was done, for the manifest."""
    number = {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}
    names, line, error, dies = list(tabs), None, None, circuit.facts.get("speed_dies", {})
    G = pool.map(_first, [(v["t"], v["s"], (v["basis"] == "measured"), circuit.key, number[c], length, dies.get(c)) for c, v in tabs.items()])
    late = np.array([g[2] for g in G])
    if not np.isfinite(late).any():
        return None
    late = np.where(np.isfinite(late), late, np.nanmedian(late))
    line = scale(np.vstack([g[3] for g in G]), length)
    held = places(circuit, tabs, number, length, {c: g[1] for c, g in zip(names, G)}) if ANCHOR < 100 else {}
    for _ in range(2):                                  # the second time with what the first says about the pictures at every place
        X = pool.map(_second, [(tabs[c]["t"], g[0], g[1], q, line, length, error, held.get(c), circuit.lights_t, tabs[c]["s"], (slots or {}).get(c), c in dies) for c, g, q in zip(names, G, late)])
        rows = [np.column_stack([v["s"] % length, v["s"] - x])[(v["basis"] == "measured") & np.isfinite(x)] for v, x in zip(tabs.values(), X) if x is not None]
        error = errors(np.vstack(rows), length)
    move = []
    for c, v, x in zip(names, tabs.values(), X):
        if x is None:
            continue
        k = np.isfinite(x) & ((v["t"] > circuit.lights_t - .3) | (c in (slots or {})))     # before that the cars stand: where the pictures say, or in their slot
        e = np.where(k, x - v["s"], 0)
        v["d"] = v["d"] + e * np.tan(np.clip(np.nan_to_num(v["yaw"]), -.6, .6))
        v["s"] = v["s"] + e
        move.append(np.abs(e[k & (v["basis"] != "gap")]))
    move = np.concatenate(move)
    return dict(feed_late_s={c: round(float(q), 3) for c, q in zip(names, late)}, moved_median_m=round(float(np.median(move)), 2), moved_95_m=round(float(np.percentile(move, 95)), 2),
                places_of_the_feed=int(sum(map(len, held.values()))), picture_error_m=[round(float(q), 2) for q in np.percentile(error[1], [10, 50, 90])])


__all__ = ["steady", "channel", "pace", "delay", "stretch", "scale", "path"]
