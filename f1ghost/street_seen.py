"""A car without a usable picture of its own can still be in the picture of the car behind. Where that car's place is known, the seen car's is too:
sideways to about 0.2 m, along the road to a few per cent of the distance. Such places are ``inferred``, camera ``other_car``, and are never used
to judge anything: the judge looks at measured places only."""
import csv
import lzma
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import linear_sum_assignment

from . import street_check
from .onboard_merge import CAMERA_LEFT
from .sightings import REAR

NEAREST, FARTHEST = 4.0, 34.0             # m ahead of the watching car
OWN = (7.0, 4.0)                          # m along, m sideways: a sighting this near to a placed car is that car
WRONG, SECOND = 25.0, 12.0                # m: how far the speed channel's place may be off; how much farther the next car without a place must be
JUMP, REACH = 4.0, .55                    # m along against the running middle (2.5 finds 2.5 % fewer places, no better ones); s from the nearest sighting
APART = 1.5                              # m sideways between two sightings in one picture that are two cars
LEAST = 5                                 # sightings within +-1 s
SIGMA = .35                               # m sideways, see ``trial``
CAM = 4                                   # its number in street_export.CAMERAS


def jobs(folder, length, step=5, grow=1.0):
    """[(from, to, watching car)]: when a placed car has one without a place 4 to 34 m ahead, from the finished tables."""
    S, B, names = [], [], []
    for p in sorted(Path(folder).glob("???.csv.xz")):
        with lzma.open(p, "rt") as f:
            r = [(float(x["dist_m"] or "nan"), x["basis"] != "gap", x["situation"] in ("stopped_race", "pit_lane"), x["camera"] == "top") for x in csv.DictReader(f)]
        names.append(p.name[:3])
        S.append(r)
    n = max(map(len, S))
    A = np.array([r + [(np.nan, False, True, False)] * (n - len(r)) for r in S], float)[:, ::step]
    s, known, idle, front, out = A[..., 0], A[..., 1] > 0, A[..., 2] > 0, A[..., 3] > 0, []
    lost = np.isfinite(s) & ~known & ~idle
    dt = step / 10
    for i, c in enumerate(names):
        g = (s - s[i] + length / 2) % length - length / 2
        t = np.flatnonzero((lost & (g > NEAREST - 8) & (g < FARTHEST + 8)).any(0) & known[i] & front[i]) * dt
        if not len(t):
            continue
        cut = np.flatnonzero(np.diff(t) > 4 + 2 * grow)
        for a, b in zip(np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]]):
            for x in np.arange(max(0, a - grow), b + grow, 60):
                y = min(x + 60, b + grow)
                if y - x >= 2:
                    out.append((float(np.floor(x)), float(np.ceil(y)), c))
    return sorted(set(out))


def readings(circuit, tabs, road, folders, avoid=(0, 0)):
    """Where sightings put cars: (t, place along, sideways, watcher, metres ahead) for every sighting by a placed car. ``tabs`` as made by ``street_export.table``."""
    names, out = list(tabs), []
    files = [p for f in map(Path, folders) if f.is_dir() for p in sorted(f.glob("???_?????.npz"))]
    got = {}
    for p in files:
        if p.stem[:3] in tabs:
            with np.load(p) as z:
                got.setdefault(p.stem[:3], []).append(z["rows"][:, 1:4])
    L = road.length
    for c, parts in got.items():
        r, q = tabs[c], np.vstack(parts)
        q = q[np.unique(np.round(q[:, :2], 2), axis=0, return_index=True)[1]]
        q[:, 0] += circuit.late(c, q[:, 0])
        q = q[(q[:, 1] > NEAREST) & (q[:, 1] < FARTHEST)]
        u = (q[:, 0] - r["t"][0]) * 10
        i = np.floor(u).astype(int)
        ok = (i >= 0) & (i + 1 < len(r["t"]))
        q, u, i = q[ok], u[ok] - i[ok], i[ok]
        fine = (r["basis"][i] != "gap") & (r["basis"][i + 1] != "gap") & (r["cam"][i] != CAM)
        q, u, i = q[fine], u[fine], i[fine]
        s, d, y = (r[k][i] * (1 - u) + r[k][i + 1] * u for k in ("s", "d", "yaw"))
        ok = np.isfinite(d) & np.isfinite(y) & ~((s % L > avoid[0] - 40) & (s % L < avoid[1]))
        q, s, d, y = q[ok], s[ok], d[ok], y[ok]
        if not len(q):
            continue
        h = road.heading(s)
        p = np.column_stack([np.interp(s % L, np.append(road.arc, L), np.append(road.line[:, k], road.line[0, k])) for k in range(2)]) + d[:, None] * np.column_stack([-np.sin(h), np.cos(h)])
        h = h + y
        f = np.column_stack([np.cos(h), np.sin(h)])
        at = p + (q[:, 1] * street_check.FAR + street_check.ALONG)[:, None] * f + (q[:, 2] * street_check.LEFT + CAMERA_LEFT)[:, None] * np.column_stack([-f[:, 1], f[:, 0]])
        a, b, _ = road.project(np.column_stack([at, np.zeros(len(at))]), hint=s + q[:, 1])
        b = b - street_check.FLANK * np.sin(road.heading(a) - h)      # a turned car shows its side
        a = s + (a - s + L / 2) % L - L / 2 + REAR                  # the tyres seen are the rear ones: to where the seen car's camera is
        out.append(np.column_stack([q[:, 0], a, b, np.full(len(q), names.index(c)), q[:, 1]]))
    return np.vstack(out) if out else np.zeros((0, 5)), names


def shared(near, cost, R):
    """Which sightings are placed cars. In one picture a car is seen once: of two cars side by side next to one placed car only one is that car, and the
    other may be a car without a place (Austria, 2699 s: LEC beside PIA). ``near``, ``cost``: car x sighting."""
    taken = near.any(0)
    o = np.lexsort((R[:, 0], R[:, 3]))
    cut = np.flatnonzero(np.r_[True, (np.diff(R[o, 0]) != 0) | (np.diff(R[o, 3]) != 0), True])
    for a, b in zip(cut, cut[1:]):
        w = o[a:b]
        if b - a < 2 or taken[w].sum() < 2:
            continue
        k = np.flatnonzero(near[:, w].any(1))
        i, j = linear_sum_assignment(np.where(near[np.ix_(k, w)], cost[np.ix_(k, w)], 1e3))
        j = j[near[k[i], w[j]]]
        for q in np.setdiff1d(np.arange(len(w)), j):
            if taken[w[q]] and np.abs(R[w[j], 2] - R[w[q], 2]).min() > APART:
                taken[w[q]] = False
    return taken


def paths(R, tabs, names, length, lost):
    """{car: (t, metres to add to its rough place, sideways, distance seen from)}: which sightings are which car without a place. ``lost`` {car: samples}."""
    t0 = min(r["t"][0] for r in tabs.values())
    n = max(int(round((r["t"][-1] - t0) * 10)) + 1 for r in tabs.values())
    s, d, known, gone = np.full((len(names), n), np.nan), np.full((len(names), n), np.nan), np.zeros((len(names), n), bool), np.zeros((len(names), n), bool)
    for k, c in enumerate(names):
        i = np.round((tabs[c]["t"] - t0) * 10).astype(int)
        s[k, i], d[k, i], gone[k, i] = tabs[c]["s"], tabs[c]["d"], lost[c]
        known[k, i] = (tabs[c]["basis"] != "gap") & ~lost[c]
    u = (R[:, 0] - t0) * 10
    i = np.clip(np.floor(u).astype(int), 0, n - 2)
    u = u - i
    near = lambda x: (x + length / 2) % length - length / 2  # noqa: E731
    sg, me = s[:, i] * (1 - u) + s[:, i + 1] * u, R[:, 3].astype(int)
    a, b = near(R[:, 1] - sg), R[:, 2] - (d[:, i] * (1 - u) + d[:, i + 1] * u)
    is_known = known[:, i] & known[:, i + 1]
    taken = shared(is_known & (np.abs(a) < OWN[0]) & (np.abs(b) < OWN[1]), np.hypot(a / OWN[0], b / OWN[1]), R)
    far = np.where(gone[:, i] & np.isfinite(a), np.abs(a), 1e9)
    far[me, np.arange(len(R))] = 1e9
    o = np.sort(far, axis=0)
    who = far.argmin(0)
    # cars do not swap order unseen: no placed car may stand between the sighting and where the car is expected
    ok = ~taken & (o[0] < WRONG) & (o[1] > o[0] + SECOND)
    out = {}
    for k in np.unique(who[ok]):
        w = np.flatnonzero(ok & (who == k))
        w = w[np.argsort(R[w, 0])]
        t, x, y = R[w, 0], a[k, w], R[w, 2]
        good = np.ones(len(t), bool)
        for _ in range(2):                                   # one car, one path: against the middle of the other sightings within a second
            keep = np.zeros(len(t), bool)
            for q in range(len(t)):
                e = slice(*np.searchsorted(t, [t[q] - 1, t[q] + 1]))
                m = good[e]
                if m.sum() >= LEAST:
                    keep[q] = abs(x[q] - np.median(x[e][m])) < JUMP and abs(y[q] - np.median(y[e][m])) < 1.0 + .5 * abs(t[q] - np.median(t[e][m]))
            good = keep
        if good.any():
            out[names[k]] = tuple(v[good] for v in (t, x, y, R[w, 4]))
    return out


def smooth(T, t, v, w, wide):
    """Straight lines fitted to the sightings around each moment."""
    out, n = np.full(len(T), np.nan), np.zeros(len(T), int)
    for i, q in enumerate(T):
        a, b = np.searchsorted(t, [q - 2.5 * wide, q + 2.5 * wide])
        if b - a < LEAST:
            continue
        e, g = t[a:b] - q, w[a:b] * np.exp(-.5 * ((t[a:b] - q) / wide) ** 2)
        m0, m1, m2 = g.sum(), (g * e).sum(), (g * e * e).sum() + 1e-6
        r0, r1 = (g * v[a:b]).sum(), (g * e * v[a:b]).sum()
        out[i], n[i] = (m2 * r0 - m1 * r1) / (m0 * m2 - m1 * m1 + 1e-9), b - a
    return out, n


def places(found, r, where):
    """For the samples ``where`` of a car: which of them the sightings give, with place, sideways and heading."""
    t, x, y, far = found
    T = r["t"]
    e = np.searchsorted(t, T)
    before, after = np.where(e > 0, T - t[np.clip(e - 1, 0, len(t) - 1)], 9), np.where(e < len(t), t[np.clip(e, 0, len(t) - 1)] - T, 9)
    ok = where & (((before <= REACH) & (after <= REACH)) | (np.minimum(before, after) <= .06))
    i = np.flatnonzero(ok)
    w = 1 / np.maximum(far, 6)
    dx, n = smooth(T[i], t, x, w ** 2, .6)
    d, _ = smooth(T[i], t, y, w, .25)
    good = np.isfinite(dx) & np.isfinite(d) & (n >= LEAST)
    i, dx, d = i[good], dx[good], d[good]
    return i, r["s"][i] + dx, d


def fill(circuit, tabs, road, folders, avoid=(0, 0)):
    """Fills gaps in ``tabs``; returns {car: seconds filled}."""
    R, names = readings(circuit, tabs, road, folders, avoid)
    if not len(R):
        return {}
    lost = {c: (tabs[c]["basis"] == "gap") & np.isfinite(tabs[c]["s"]) & (tabs[c]["reason"] != "") for c in names}
    done = {}
    for c, f in paths(R, tabs, names, road.length, lost).items():
        r = tabs[c]
        i, s, d = places(f, r, lost[c])
        if len(i) < 5:
            continue
        # between two such stretches the speed channel leads on from one to the other, and back to the car's own pictures
        fixed = np.flatnonzero(r["basis"] != "gap")
        k, dx = np.r_[fixed, i], np.r_[np.zeros(len(fixed)), s - r["s"][i]]
        o = np.argsort(k)
        r["s"] = r["s"] + np.interp(np.arange(len(r["s"])), k[o], dx[o])
        s = r["s"][i]
        v = np.gradient(r["s"], r["t"])[i]
        slope = np.gradient(median_filter(d, 5), r["t"][i]) if len(i) > 1 else 0 * d
        slope = np.where(np.r_[True, np.diff(i) > 1] | np.r_[np.diff(i) > 1, True], 0, slope)
        r["s"][i], r["d"][i], r["basis"][i], r["sigma"][i], r["cam"][i], r["reason"][i] = s, d, "inferred", SIGMA, CAM, ""
        r["yaw"][i] = np.where(v > 5, np.arctan2(slope, np.maximum(v, 5)), 0)
        done[c] = round(len(i) / 10, 1)
    return done


def trial(circuit, tabs, road, folders, avoid=(0, 0)):
    """The same for cars whose place is known, each taken away in turn: (metres along, metres sideways, car) of what the sightings would have given."""
    R, names = readings(circuit, tabs, road, folders, avoid)
    out = []
    for k, c in enumerate(names):
        lost = {q: (tabs[q]["basis"] == "gap") & np.isfinite(tabs[q]["s"]) for q in names}
        lost[c] = (tabs[c]["basis"] == "measured") | lost[c]
        r = dict(tabs[c])
        wave = 8 * np.sin(r["t"] / 7)                          # the rough place is off by some metres, too
        away = {**tabs, c: dict(r, s=r["s"] + wave)}
        f = paths(R[R[:, 3] != k], away, names, road.length, lost)
        if c in f:
            i, s, d = places(f[c], away[c], tabs[c]["basis"] == "measured")
            out.append(np.column_stack([s - r["s"][i], d - r["d"][i], np.full(len(i), k), r["t"][i]]))
    return np.vstack(out) if out else np.zeros((0, 4))
