"""The clock of every video over the race. All files of a session have the same length and an even frame rate, but the picture reaches the file with a
delay that is not the same all race long (it wanders by a few hundredths of a second, sometimes a tenth: metres at racing speed). Five witnesses,
none of which is a place in the result, are weighed together by least squares, each with a constant of its own per car:
  sightings  a car seen by another one ahead of or behind its own place, in proportion to its speed;
  speed      the feed's speed channel against the car's own path through the map;
  position   the feed's positions against the map (only while the feed has them);
  laps       the official lap times against the crossings of the line in the map;
  contacts   cars are solid: one that follows another on the same line cannot be nearer than a car's length.
Between them the clock may only walk slowly. What all cars show together is taken out of both feeds: it is the feed's own delay."""
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

from . import fetch, overlap, street_check, street_map
from .overlap import apart
from .session import Session, epoch

KNOT = 10.0                             # s between the points of the clock's line
WALK = .004                             # s per knot
STEADY = 3.0                            # walk steps: a clock drifts, it does not jump; at .5 it took steps of .2 s where little was seen (safety car, just before a crash)
SPEED, POSITION, LAPS, SEEN = .08, .08, .04, 1.2        # s, s, s, m: scatter of one reading
ALIKE = .15                             # weight of one sighting: those of one pass are not independent
FREE, BESIDE = 5.5, 1.4                 # m: middle to middle of two cars in line; nearer than this sideways they are in line
TURNED, CRASH = .2, 20.0                # rad, s
HALF, STEP = 10.0, 2.5                  # s: window and step of the readings from the feeds


def bump(x, k):
    """Bounded-influence weight."""
    return 1 / (1 + (x / 2 / k) ** 2)


def speed(args):
    """[t, place, deviation]: how much later (s) the car's own path runs than its speed channel, up to a constant."""
    key, num, v = args
    r = fetch.get(f"car_data?session_key={key}&driver_number={num}")
    s = Session(key)
    t, w = np.array([epoch(a["date"]) for a in r]) - s.t0, np.array([a["speed"] for a in r], float) / 3.6
    o = np.argsort(t, kind="stable")
    t, w = t[o], w[o]
    k = np.r_[True, np.diff(t) > .01]
    t, w = t[k], w[k]
    if len(t) < 100:
        return np.zeros((0, 3))
    way = np.r_[0, np.cumsum((w[1:] + w[:-1]) / 2 * np.diff(t))]
    T, x, ok, out = v["t_s"], v["dist_m"], v["basis"] == "measured", []
    fx, fv = np.interp(T, t, way), np.interp(T, t, w)
    for m in np.arange(HALF, T[-1] - HALF, STEP):
        i = np.arange(int((m - HALF) * 10), min(int((m + HALF) * 10), len(T)))
        i = i[ok[i]]
        if len(i) < 12 * HALF or np.std(fv[i]) < 6:
            continue
        A, y, W = np.column_stack([np.ones(len(i)), fx[i] - fx[i].mean(), fv[i]]), x[i] - x[i].mean(), np.ones(len(i))
        for _ in range(8):
            p = np.linalg.lstsq(A * W[:, None], y * W, rcond=None)[0]
            e = y - A @ p
            W = np.sqrt(bump(e, max(np.median(np.abs(e)), .05)))
        out.append((m, np.interp(m, T, x), p[2]))
    return np.array(out).reshape(-1, 3)


def positions(tabs, number, circuit, length):
    """{car: [t, deviation]}, same sign as ``speed``."""
    from .pipeline import load_track
    session, rows = Session(circuit.key), []
    try:
        track = load_track(circuit.key)
    except FileNotFoundError:
        return {}
    names = list(tabs)
    for i, c in enumerate(names):
        v = tabs[c]
        t, xyz = session.location(number[c])
        k = (t > 0) & (t < v["t_s"][-1]) & np.r_[False, np.abs(np.diff(xyz[:, :2], axis=0)).sum(1) > 0] if len(t) else np.zeros(0, bool)
        if k.sum() < 50:
            continue
        t, s, ok = t[k], track.project(xyz[k][:, :2])[0], v["basis"] == "measured"
        j = np.clip((t * 10).astype(int), 1, len(ok) - 3)
        m = ok[j - 1] & ok[j] & ok[j + 1] & ok[j + 2]
        t, s, j = t[m], s[m], j[m]
        u, x = t * 10 - j, v["dist_m"]
        x, w = x[j] * (1 - u) + x[j + 1] * u, (x[j + 2] - x[j - 1]) / .3
        e = (x - s * length / track.length + length / 2) % length - length / 2
        g = (np.abs(e) < 40) & (w > 5) & (w < 105)
        rows.append(np.column_stack([t, x % length, w, e, np.full(len(t), i)])[g])
    if not rows:
        return {}
    A = np.vstack(rows)
    grid, own = np.arange(0, length, 10.0), np.zeros(len(names))
    cell, car = np.round(A[:, 1] / 10).astype(int) % len(grid), A[:, 4].astype(int)
    o = np.argsort(cell, kind="stable")
    cut = np.searchsorted(cell[o], np.arange(len(grid) + 1))
    for _ in range(4):                                  # what belongs to the place (two centre lines), what to the car
        y = A[:, 3] - A[:, 2] * own[car]
        base = np.array([np.median(y[o[a:b]]) if b - a > 5 else np.nan for a, b in zip(cut, cut[1:])])
        good = np.isfinite(base)
        r = (A[:, 3] - np.interp(A[:, 1], grid[good], base[good], period=length)) / A[:, 2]
        own = np.array([np.median(r[(car == i) & (A[:, 2] > 12)]) if (car == i).any() else 0 for i in range(len(names))])
    out = {}
    for i, c in enumerate(names):
        t, q, w = A[car == i, 0], r[car == i], A[car == i, 2]
        z = []
        for m in np.arange(HALF / 2, t[-1] if len(t) else 0, STEP):
            a, b = np.searchsorted(t, [m - HALF / 2, m + HALF / 2])
            if b - a >= 8 and np.sum(w[a:b] ** 2) > 3200:
                k = np.argsort(q[a:b])
                f = np.cumsum(w[a:b][k])
                z.append((m, q[a:b][k][np.searchsorted(f, f[-1] / 2)]))
        out[c] = np.array(z).reshape(-1, 2)
    return out


def laps(tabs, number, circuit, length):
    """{car: [t, deviation]} at every crossing of the line with an official time."""
    session, out = Session(circuit.key), {}
    for c, v in tabs.items():
        x, t, ok = v["dist_m"], v["t_s"], v["basis"] != "gap"
        lap, r, run = session.laps.get(number[c], {}), [], 0.0
        for k in range(2, 100):
            first, took = session.lap_start(number[c], k), lap.get(k, {}).get("lap_duration")
            if first is not None and run is not None:
                i = np.flatnonzero((x[:-1] < (k - 1) * length) & (x[1:] >= (k - 1) * length) & ok[:-1] & ok[1:])
                if len(i):
                    r.append((run, first, t[i[0]] + .1 * ((k - 1) * length - x[i[0]]) / (x[i[0] + 1] - x[i[0]])))
            run = None if took is None or run is None else run + took
        if len(r) < 4:
            continue
        r = np.array(r)
        e = r[:, 2] - r[:, 0] - np.median(r[:, 1] - r[:, 0])        # the single start times are only rounded, the durations are exact
        g = np.abs(e - np.median(e)) < .35
        if g.sum() >= 4:
            out[c] = np.column_stack([r[g, 2], e[g]])
    return out


def contacts(tabs, length, every=2, reach=80):
    """Moments of two cars in line: [t, car a, car b, how far the one ahead is ahead (m), +1: b is ahead / -1: a, speed of a, speed of b]. Who is ahead comes
    from the nearest moments when they are clearly apart, at most 8 s away; if those contradict each other (an overtake) the moment is left out. So is a car that is turned
    against the road and the last seconds of one that retires: cars that crash do touch, and pushing them apart put a step of 0.25 s into a clock."""
    names, n = list(tabs), max(len(v["t_s"]) for v in tabs.values())
    S, D = np.full((2, len(names), n), np.nan)
    end = max(v["t_s"][-1] for v in tabs.values())
    for i, v in enumerate(tabs.values()):
        ok = (v["basis"] != "gap") & (np.abs(np.nan_to_num(v["heading_rad"])) < TURNED)
        if ok.any() and v["t_s"][ok][-1] < end - 60:
            ok &= v["t_s"] < v["t_s"][ok][-1] - CRASH
        S[i, :len(ok)][ok], D[i, :len(ok)][ok] = v["dist_m"][ok], v["lateral_offset_m"][ok]
    V, out = np.full_like(S, np.nan), [np.zeros((0, 7))]
    V[:, 2:-2] = (S[:, 4:] - S[:, :-4]) / .4
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            g = apart(S[j] - S[i], length)
            k = np.flatnonzero((np.abs(g) < 12) & (np.abs(D[j] - D[i]) < BESIDE) & (V[i] > 8) & (V[j] > 8) & (np.arange(n) % every == 0))
            far = np.flatnonzero((np.abs(g) > 4) & (np.abs(g) < 40))
            if not len(k) or not len(far):
                continue
            q = np.searchsorted(far, k)
            a, b = far[np.maximum(q - 1, 0)], far[np.minimum(q, len(far) - 1)]
            a, b = np.where((q > 0) & (k - a <= reach), np.sign(g[a]), 0), np.where((q < len(far)) & (b - k <= reach), np.sign(g[b]), 0)
            side = np.where((a == b) | (b == 0), a, np.where(a == 0, b, 0))
            out.append(np.column_stack([k / 10, 0 * k + i, 0 * k + j, g[k] * side, side, V[i, k], V[j, k]])[side != 0])
    return np.vstack(out)


def room(C, d):
    """How far the car ahead is ahead (m) after the clocks ``d``."""
    t, out = np.arange(d.shape[1]) * KNOT, C[:, 3].copy()
    for col, v, sign in ((1, 5, 1), (2, 6, -1)):
        for i in np.unique(C[:, col]).astype(int):
            q = C[:, col] == i
            out[q] += sign * C[q, 4] * C[q, v] * np.interp(C[q, 0], t, d[i])
    return out


def solve(W, use=None, rounds=3):
    """(car, knot) seconds to add to each car's times: all witnesses, and then again with every pair that would still be in each other pushed apart."""
    d, C = fit(W, use), W.get("contacts")
    for _ in range(rounds if C is not None else 0):
        near = room(C, d) < FREE
        if not near.any():
            break
        d = fit(W, use, hard=C[near])
    return d


def alone(R):
    """Without what all cars show at the same time."""
    B = {}
    for q in R.values():
        for t, x in q:
            B.setdefault(round(t / STEP), []).append(x - np.median(q[:, 1]))
    t = np.array(sorted(k for k in B if len(B[k]) >= 6))
    if not len(t):
        return {}
    x = np.array([np.median(B[k]) for k in t])
    return {c: np.column_stack([q[:, 0], q[:, 1] - np.interp(q[:, 0], t * STEP, x)]) for c, q in R.items() if len(q)}


def witnesses(circuit, folder, net, workers=6):
    """Everything ``solve`` needs, from finished tables."""
    e, names = street_check.checks(circuit, folder, net)
    tabs = {c: street_check.read(Path(folder) / f"{c}.csv") for c in names}
    length = street_map.Road.load(circuit.work / "road.npz").length
    number = {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}
    v = np.zeros(len(e))
    for i, r in enumerate(e):
        x, j = tabs[names[int(r[7])]]["dist_m"], int(r[0] * 10)
        a, b = max(j - 3, 0), min(j + 3, len(x) - 1)
        v[i] = (x[b] - x[a]) / (b - a) * 10 if b > a else np.nan
    k = (v > 5) & (v < 100) & (e[:, 4] > 5) & (e[:, 4] < 35)
    with ProcessPoolExecutor(workers) as pool:
        S = dict(zip(names, pool.map(speed, [(circuit.key, number[c], tabs[c]) for c in names])))
    A = np.vstack([q for q in S.values() if len(q)] or [np.zeros((0, 3))])
    if len(A):
        grid = np.arange(0, length, 25.0)
        base = np.array([np.median(A[np.abs((A[:, 1] - g + length / 2) % length - length / 2) < 25, 2]) for g in grid])
        good = np.isfinite(base)
        S = {c: np.column_stack([q[:, 0], q[:, 2] - np.interp(q[:, 1] % length, grid[good], base[good], period=length)]) for c, q in S.items() if len(q)}
    return dict(names=names, seen=e[k], v=v[k], speed=alone(S), position=alone(positions(tabs, number, circuit, length)), laps=laps(tabs, number, circuit, length), contacts=contacts(tabs, length))


def fit(W, use=None, walk=WALK, rounds=8, hard=()):
    """(car, knot) seconds to add to each car's times. ``use``: which sightings to learn from (all); ``hard``: contacts to push apart."""
    names, e, v = W["names"], W["seen"], W["v"]
    e, v = (e, v) if use is None else (e[use], v[use])
    N = len(names)
    end = max([e[:, 0].max() if len(e) else 0] + [q[-1, 0] for k in ("speed", "position", "laps") for q in W[k].values() if len(q)])
    K = int(end / KNOT) + 2
    n = N * K
    cols, vals, y, w, kind = [], [], [], [], []

    def add(c, x, value, weight, what):
        cols.append(np.column_stack(c + [np.zeros(len(value), int)] * (6 - len(c))).astype(int))
        vals.append(np.column_stack(x + [np.zeros(len(value))] * (6 - len(x))))
        y.append(value), w.append(np.full(len(value), weight)), kind.append(np.full(len(value), what))

    def at(i, t):
        u = np.clip(t / KNOT, 0, K - 1.001)
        return i * K + np.floor(u), u - np.floor(u)
    a = (np.arange(N)[:, None] * K + np.arange(K - 1)).ravel()
    one = np.ones(len(a))
    add([a, a + 1], [-one, one], 0 * one, 1 / walk, 0)
    add([np.arange(n)], [np.ones(n)], np.zeros(n), 20 / np.sqrt(K), 3)                    # nothing known: no correction
    add([np.arange(n, n + 3 * N)], [np.ones(3 * N)], np.zeros(3 * N), 3.3, 3)
    for j, (k, sd) in enumerate((("speed", SPEED), ("position", POSITION), ("laps", LAPS))):
        for i, c in enumerate(names):
            q = W[k].get(c)
            if q is not None and len(q):
                a, u = at(i, q[:, 0])
                add([a, a + 1, np.full(len(a), n + j * N + i)], [1 - u, u, np.ones(len(a))], (-1 if k == "laps" else 1) * q[:, 1], 1 / sd, 1)
    if len(e):
        (a, u), (b, x), one = at(e[:, 6], e[:, 0]), at(e[:, 7], e[:, 0]), np.ones(len(e))
        add([b, b + 1, a, a + 1, one * (n + 3 * N), one * (n + 3 * N + 1)], [(1 - x) * v, x * v, -(1 - u) * v, -u * v, -one, 15 - e[:, 4]], -e[:, 2], 1 / SEEN, 2)
    if len(hard):
        (a, u), (b, x) = at(hard[:, 1], hard[:, 0]), at(hard[:, 2], hard[:, 0])
        va, vb = hard[:, 4] * hard[:, 5], hard[:, 4] * hard[:, 6]
        add([a, a + 1, b, b + 1], [(1 - u) * va, u * va, -(1 - x) * vb, -x * vb], FREE - hard[:, 3], 1 / SEEN, 2)
    y, w, kind = map(np.concatenate, (y, w, kind))
    A = sp.csr_matrix((np.vstack(vals).ravel(), (np.repeat(np.arange(len(y)), 6), np.vstack(cols).ravel())), (len(y), n + 3 * N + 2))
    r = np.where(kind == 2, ALIKE, 1.0)
    for _ in range(rounds):
        z = spsolve((A.T @ sp.diags(w * w * r) @ A + 1e-6 * sp.identity(A.shape[1])).tocsc(), A.T @ (w * w * r * y))
        s = (y - A @ z) * w
        r = np.where(kind == 3, 1, np.where(kind == 0, bump(s, STEADY), bump(s, 1.5))) * np.where(kind == 2, ALIKE, 1)
    return z[:n].reshape(N, K)


def moved(W, d, k=None):
    """What is left along the road of the sightings (m) after the clocks ``d``."""
    e, v = (W["seen"], W["v"]) if k is None else (W["seen"][k], W["v"][k])
    t, out = np.arange(d.shape[1]) * KNOT, e[:, 2].copy()
    for col, sign in ((7, 1), (6, -1)):
        for i in np.unique(e[:, col]).astype(int):
            q = e[:, col] == i
            out[q] += sign * v[q] * np.interp(e[q, 0], t, d[i])
    return out


def mad(x):
    return float(np.median(np.abs(x - np.median(x)))) if len(x) else float("nan")


def learn(circuit, folder, net, log=print):
    """Adds the slow part to ``clock.json`` (tables in ``folder`` must have been written with the constants only). Tried on sightings it did not learn from,
    whole blocks of 20 s left out in turn, against constants learned the same way; not written unless better there."""
    W = witnesses(circuit, folder, net)
    part = (W["seen"][:, 0] // 20).astype(int) % 4
    left, still = np.zeros(len(part)), np.zeros(len(part))
    for k in range(4):
        out = part == k
        left[out] = moved(W, solve(W, ~out), out)
        still[out] = moved(W, fit(dict(W, speed={}, position={}, laps={}), ~out, walk=1e-5), out)
    d = solve(W)
    note = dict(sightings=len(part), along_mad_m=round(mad(W["seen"][:, 2]), 3), constant_held_out_m=round(mad(still), 3), held_out_m=round(mad(left), 3),
                readings={k: int(sum(map(len, W[k].values()))) for k in ("speed", "position", "laps")}, wander_s=round(float(np.median(np.std(d, 1))), 4),
                in_line=len(W["contacts"]), nearer_than_a_car=[int((x < overlap.LONG).sum()) for x in (W["contacts"][:, 3], room(W["contacts"], fit(W)), room(W["contacts"], d))])
    p = circuit.work / "clock.json"
    known = json.loads(p.read_text())
    if note["held_out_m"] < note["constant_held_out_m"]:
        known["knot_s"], known["slow_s"] = KNOT, {c: [round(float(x), 4) for x in q] for c, q in zip(W["names"], d)}
    known["slow"] = note
    p.write_text(json.dumps(known))
    log("slow clocks", json.dumps(note), flush=True)


__all__ = ["learn", "witnesses", "solve", "fit"]
