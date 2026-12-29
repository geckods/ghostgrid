"""From candidate poses to one track per car: the best chain, then a smoother that carries roll, pitch, heading and
sideways motion from picture to picture and uses only what the paint says in each picture (not its stand-alone answer)."""
import ctypes as ct
import json

import numpy as np

from . import channels as ch
from . import race
from .fast import LIB, PARTS, _p

# chain: sideways noise (m), sideways speed noise (m/s), extra yaw rate (rad/s), pitch/roll noise and its growth, along-track noise (m, m/s)
LINK = np.array([.25, 1.5, .0, .006, .012, .5, 2.0])
WINDOW, BREAK = 2.0, 60.0
OUTSIDE = 8.0                     # chain score lost per metre that the whole car is outside the lines (at most 5 m counted): one line alone
                                  # fits equally well as the left line seen from the grass and as the right line seen from the road
PAINT = .03                       # weight of the paint's information: neighbouring edge points are not independent
OU = dict(pitch=(.005, .4), roll=(.011, .4), slip=(.015, .6))        # spread (rad) and memory (s)
YAW_RATE, FEED = .30, (6.0, 1.0)  # rad/sqrt(s);  m: spread and m/sqrt(s): drift of the feed's place along the track
_I = ct.POINTER(ct.c_int)


def load(tag, code, start=-1e9, stop=1e9):
    parts = []
    for p in sorted((race.RACE / tag).glob(f"{code}_*.npz")):
        if p.name.count(".") > 1:
            continue
        with np.load(p) as z:
            if z["t"][-1] >= start and z["t"][0] <= stop:
                parts.append({k: z[k] for k in z.files})
    if not parts:
        return None
    base = np.r_[0, np.cumsum([len(p["t"]) for p in parts])]
    out = {k: np.concatenate([p[k] for p in parts]) for k in ("t", "s", "v", "lost", "bright")}
    out["which"] = np.concatenate([p["which"] + b for p, b in zip(parts, base)])
    out["rows"] = np.vstack([p["rows"] for p in parts]).astype(float)
    out["camera"] = parts[0]["camera"]
    return out


def outside(rows, lmap):
    """How far (m) the whole car is beyond a line, for every row."""
    s, d = rows[:, 1], rows[:, 2]
    return np.clip(np.maximum(d - lmap.at(1, s, 0), lmap.at(-1, s, 0) - d) - 1.2, 0, 5)


def chain(c, link=LINK, window=WINDOW, brk=BREAK, lmap=None, out=None):
    """Indices into ``c['rows']`` of the chosen candidate of each picture that gets one."""
    n = len(c["which"])
    if not n:
        return np.zeros(0, int)
    pic = np.ascontiguousarray(c["which"], np.int32)
    t, v = np.ascontiguousarray(c["t"][pic]), np.ascontiguousarray(c["v"][pic])
    x = np.ascontiguousarray(c["rows"][:, PARTS["x"]].copy())
    x[:, 0] -= c["s"][pic]
    sc = np.ascontiguousarray(c["rows"][:, PARTS["score"]].copy())
    if lmap is not None:
        sc -= (OUTSIDE if out is None else out) * outside(c["rows"], lmap)
    sds = np.ascontiguousarray(c["rows"][:, 6].copy())
    back, total = np.empty(n, np.int32), np.empty(n)
    LIB.best_chain(n, pic.ctypes.data_as(_I), _p(t), _p(v), _p(x), _p(sc), _p(sds), ct.c_double(c["camera"][5]), ct.c_double(window),
                   ct.c_double(brk), _p(np.ascontiguousarray(link, float)), back.ctypes.data_as(_I), _p(total))
    k, out = int(np.argmax(total)), []
    while k >= 0:
        out.append(k)
        k = back[k]
    return np.array(out[::-1])


def smooth(c, pick, paint=PAINT, rounds=3, use=None):
    """Kalman smoother over (s - feed, d, yaw, pitch, roll, slip). Returns ``(times, mean, sd, weight)`` at the picked pictures.

    ``use`` (bool per pick) leaves pictures out of the fit; they still get a prediction.
    """
    pic, rows = c["which"][pick], c["rows"][pick]
    t, v, yaw0 = c["t"][pic], c["v"][pic], c["camera"][5]
    n = len(pick)
    ref = rows[:, PARTS["x"]].copy()
    ref[:, 0] -= c["s"][pic]
    ref[:, 2] = np.unwrap(ref[:, 2])
    iu = np.triu_indices(5)
    info = np.zeros((n, 6, 6))
    for a, b, col in zip(*iu, range(15)):
        info[:, a, b] = info[:, b, a] = rows[:, 16 + col] * paint
    vec = np.einsum("nij,nj->ni", info[:, :5, :5], ref) + rows[:, PARTS["pull"]] * paint
    vec = np.column_stack([vec, np.zeros(n)])
    w = np.ones(n) if use is None else use.astype(float)
    prior = np.array([FEED[0] ** 2, 25., .2 ** 2, OU["pitch"][0] ** 2, OU["roll"][0] ** 2, OU["slip"][0] ** 2])
    eye = np.eye(6)
    for _ in range(rounds):
        mf, Pf, mp, Pp, Fs = (np.zeros((n, 6)), np.zeros((n, 6, 6)), np.zeros((n, 6)), np.zeros((n, 6, 6)), np.zeros((n, 6, 6)))
        for k in range(n):
            dt = t[k] - t[k - 1] if k else 1e9
            if dt > WINDOW:
                m, P, F = np.r_[0, ref[k, 1:3], 0, 0, 0], np.diag(prior), np.zeros((6, 6))
            else:
                F = eye.copy()
                h = np.array([np.exp(-dt / OU[q][1]) for q in ("pitch", "roll", "slip")])
                F[3, 3], F[4, 4], F[5, 5] = h
                y = mf[k - 1, 2] - yaw0
                go = (v[k] + v[k - 1]) / 2 * dt
                F[1, 2], F[1, 5] = go * np.cos(y), -go * np.cos(y)
                m = F @ mf[k - 1]
                m[1] = mf[k - 1, 1] + go * (np.sin(y) - np.cos(y) * mf[k - 1, 5])
                Q = np.zeros(6)
                Q[0], Q[1], Q[2] = FEED[1] ** 2 * dt, (.02 + .3 * dt) ** 2, YAW_RATE ** 2 * dt
                Q[3:] = [OU[q][0] ** 2 * (1 - e * e) for q, e in zip(("pitch", "roll", "slip"), h)]
                P = F @ Pf[k - 1] @ F.T + np.diag(Q)
                P[1, 2] += Q[2] * go / 2
                P[2, 1] += Q[2] * go / 2
                P[1, 1] += Q[2] * go * go / 3
            mp[k], Pp[k], Fs[k] = m, P, F
            if w[k] > 0:
                S = np.linalg.solve(eye + P @ info[k] * w[k], eye)
                Pf[k] = S @ P
                mf[k] = m + Pf[k] @ ((vec[k] - info[k] @ m) * w[k])
            else:
                mf[k], Pf[k] = m, P
        ms, Ps = mf.copy(), Pf.copy()
        for k in range(n - 2, -1, -1):
            if t[k + 1] - t[k] > WINDOW:
                continue
            G = np.linalg.solve(Pp[k + 1], Fs[k + 1] @ Pf[k]).T
            ms[k] = mf[k] + G @ (ms[k + 1] - mp[k + 1])
            Ps[k] = Pf[k] + G @ (Ps[k + 1] - Pp[k + 1]) @ G.T
        r = ms[:, :5] - ref                        # pictures the rest of the track disagrees with count for less
        chi = np.einsum("ni,nij,nj->n", r, info[:, :5, :5], r) - 2 * np.einsum("ni,ni->n", r, rows[:, PARTS["pull"]] * paint)
        new = 1 / (1 + np.maximum(chi, 0) / 8) ** 2
        w = new if use is None else new * use
    return t, ms, np.sqrt(np.maximum(np.einsum("nii->ni", Ps), 0)), w


def runs(t, least=8):
    """Drop stretches with too few pictures to trust; True where kept."""
    cut = np.flatnonzero(np.diff(t) > WINDOW) + 1
    keep = np.zeros(len(t), bool)
    for a in np.split(np.arange(len(t)), cut):
        keep[a] = len(a) >= least
    return keep


def solve(tag, code, **kw):
    c = load(tag, code, **kw)
    pick = chain(c)
    pick = pick[runs(c["t"][c["which"][pick]])]
    t, m, sd, w = smooth(c, pick)
    return c, pick, t, m, sd, w
