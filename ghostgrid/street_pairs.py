"""Distances between cars, seen by the car behind. A picture tells the distance to a car 10 m ahead to a few decimetres; the places of the two cars, each from
its own pictures and its own clock, are only good to a metre or so along the road. Both cars are moved a little, along the road only, so that the
distances fit. Nothing is moved where nobody was seen, and never sideways."""
import csv
import lzma
from pathlib import Path

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from . import street_seen

KNOT = .5                                 # s
FREE, STIFF = 3.0, 1.                    # m: how far a car may typically be moved; how much that changes from knot to knot
NEAR, SHARE = .3, .04                     # m, and share of the distance: how well a distance is read

GATE, CLEAR = 7.0, 0.0                    # m along: a sighting this near to a placed car is that car, unless another one is nearly as near
MAYBE = 15.0                              # m along: a car without a place expected this near to a sighting may be the one seen ...
FITS = 2.0                                # m along: ... unless the placed car fits this well
LOSS = 3.0                                # times the expected error: from there on a distance counts less and less


def jobs(folder, grow=2.0):
    """[(from, to, car)]: moments when the finished tables have two cars in one place, to look at through both cars' cameras."""
    out = []
    for p in sorted(Path(folder).glob("???.csv.xz")):
        with lzma.open(p, "rt") as f:
            t = np.array([float(r["t_s"]) for r in csv.DictReader(f) if r["conflict"]])
        if len(t):
            cut = np.flatnonzero(np.diff(t) > 2 * grow + 1)
            out += [(float(np.floor(max(0, a - grow))), float(np.ceil(b + grow)), p.name[:3]) for a, b in zip(np.r_[t[0], t[cut + 1]], np.r_[t[cut], t[-1]])]
    return sorted(out)


def pairs(R, names, tabs, length):
    """(t, watching car, seen car, metres the seen car is further ahead than the tables have it, distance) for sightings of placed cars."""
    out, maybe = [], np.zeros(len(R), bool)
    for k, c in enumerate(names):
        r = tabs[c]
        u = (R[:, 0] - r["t"][0]) * 10
        i = np.clip(np.floor(u).astype(int), 0, len(r["t"]) - 2)
        ok = (u >= 0) & (u < len(r["t"]) - 1) & (r["basis"][i] != "gap") & (r["basis"][i + 1] != "gap") & (r["cam"][i] != street_seen.CAM) & (R[:, 3] != k)
        s, d = (r[q][i] * (1 - u + i) + r[q][i + 1] * (u - i) for q in ("s", "d"))
        a, b = (R[:, 1] - s + length / 2) % length - length / 2, R[:, 2] - d
        maybe |= (u >= 0) & (u < len(r["t"]) - 1) & (R[:, 3] != k) & (r["basis"][i] == "gap") & (r["reason"][i] != "") & (np.abs(a) < MAYBE)
        ok &= (np.abs(a) < GATE) & (np.abs(b) < 1.5)
        out.append(np.column_stack([np.where(ok, np.hypot(a, 2 * b), 1e9), a]))
    out = np.stack(out)
    who = out[:, :, 0].argmin(0)
    n = np.arange(len(R))
    best = np.sort(out[:, :, 0], 0)
    ok = (best[0] < 1e8) & (best[1] > best[0] + CLEAR) & ~(maybe & (best[0] > FITS))       # which car it is must be beyond doubt
    return np.column_stack([R[:, 0], R[:, 3], who, out[who, n, 1], R[:, 4]])[ok]


def solve(P, count):
    """{car number: (knots, m to add along the road)} that fit the distances best; every car stays near its own place."""
    t0 = P[:, 0].min() - 3
    u = (P[:, 0] - t0) / KNOT
    i = np.floor(u).astype(int)
    u = u - i
    bias = np.median(P[:, 3])                                   # the detector's own, the same for all
    y, w0 = P[:, 3] - bias, 1 / (NEAR + SHARE * P[:, 4])
    n = i.max() + 8
    # unknown: only knots within 3 s of a sighting of that car
    need = np.zeros((count, n + 1), bool)
    for c in (P[:, 1].astype(int), P[:, 2].astype(int)):
        for q in range(-6, 8):
            need[c, np.clip(i + q, 0, n)] = True
    num = np.full(need.shape, -1)
    num[need] = np.arange(need.sum())
    m = int(need.sum())
    a, b = P[:, 1].astype(int), P[:, 2].astype(int)
    row = np.repeat(np.arange(len(P)), 4)
    col = np.column_stack([num[b, i], num[b, i + 1], num[a, i], num[a, i + 1]]).ravel()
    val = np.column_stack([1 - u, u, u - 1, -u]).ravel()
    A = sparse.csr_matrix((val, (row, col)), (len(P), m))
    c, k = np.nonzero(need[:, :-1] & need[:, 1:])
    D = sparse.csr_matrix((np.r_[np.ones(len(c)), -np.ones(len(c))], (np.r_[np.arange(len(c)), np.arange(len(c))], np.r_[num[c, k + 1], num[c, k]])), (len(c), m))
    edge = np.zeros(m)                                          # back to the car's own place where the sightings end
    lone = need & ~(np.roll(need, 1, 1) & np.roll(need, -1, 1))
    edge[num[lone]] = 1e3
    fixed = D.T @ D / STIFF ** 2 + sparse.diags(1 / FREE ** 2 * KNOT + edge)
    x, w = np.zeros(m), np.ones(len(P))
    per = .1 / KNOT                                             # ten sightings a second are not ten witnesses
    for _ in range(12):
        W = sparse.diags(w * w0 ** 2 * per)
        x = spsolve((A.T @ W @ A + fixed).tocsc(), A.T @ (W @ y))
        w = 1 / (1 + ((y - A @ x) * w0 / LOSS) ** 2)
    return {j: (t0 + KNOT * np.flatnonzero(need[j]), x[num[j][need[j]]]) for j in range(count) if need[j].any()}, bias


def add(found, c, t):
    k, x = found[c]
    out = np.interp(t, k, x, left=0, right=0)
    e = np.clip(np.searchsorted(k, t), 1, len(k) - 1)
    return np.where(k[e] - k[e - 1] > KNOT * 1.5, 0, out)


def settle(circuit, tabs, road, folders, avoid=(0, 0)):
    """Moves the cars in ``tabs``; returns what was done and how well it fits distances it had not seen (every other 4 s)."""
    R, names = street_seen.readings(circuit, tabs, road, folders, avoid)
    if len(R) < 100:
        return None
    P = pairs(R, names, tabs, road.length)
    odd = np.floor(P[:, 0] / 4) % 2 == 1
    err = []
    for one in (odd, ~odd):
        f, bias = solve(P[one], len(names))
        q = P[~one]
        move = np.zeros(len(q))
        for col, sign in ((2, 1), (1, -1)):
            for c in np.unique(q[:, col]).astype(int):
                if c in f:
                    w = q[:, col] == c
                    move[w] += sign * add(f, c, q[w, 0])
        err.append(np.column_stack([q[:, 3] - bias, q[:, 3] - bias - move]))
    err = np.median(np.abs(np.vstack(err)), 0)
    note = dict(distances=len(P), scatter_m=round(float(err[0]), 3), scatter_held_out_m=round(float(err[1]), 3))
    if err[1] < err[0]:
        f, _ = solve(P, len(names))
        size = []
        for c in f:
            r = tabs[names[c]]
            m = add(f, c, r["t"])
            r["s"] = r["s"] + m
            size.append(m[np.abs(m) > 1e-3])
        note["moved_m"] = [round(float(v), 2) for v in np.percentile(np.abs(np.concatenate(size)), [50, 95])]
    return note
