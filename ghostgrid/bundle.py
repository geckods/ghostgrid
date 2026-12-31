"""Correct the painted-line map from many cars' pictures: sideways position and height of every line, every 4 m,
solved together with the pose of every picture (a bundle adjustment)."""
import json
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from . import race, race_score
from .fast import Fitter
from .onboard import Camera, car_mask

CELL = 4.0                                        # m between map unknowns
POSE = np.array([3.0, 1.0, .05, .008, .012])      # how far a pose may move from the tracked one
PRIOR = (.6, .35)                                 # m: how far a line may be from the game's, sideways and in height
BEND = (.05, .025)                                # m: change of slope from cell to cell (smoothness)


def collect(args):
    """Edge rows of every ``every``-th placed or bridged picture of one car in one stretch of time."""
    key, code, tag, t0, t1, every, search = args
    tr = race_score.track((tag, code, t0 - 5, t1 + 5, {}))[1]
    if tr is None:
        return None
    lmap, cam, _ = race.setup(key, code)
    fit = Fitter(lmap, cam, car_mask())
    f0 = int(np.ceil(race.frame_of(code, t0) / race.EVERY)) * race.EVERY
    step = race.EVERY * every
    n = int((race.frame_of(code, min(t1, tr["all_t"][-1])) - f0) / step)
    if n < 2:
        return None
    t = (f0 + step * np.arange(n) - ch.lights(code)) / ch.FPS + ch.LIGHTS_T
    ok = (tr["w"] > .2) & (tr["sd"] < .6)
    ts, P = tr["t"][ok], np.column_stack([tr[k][ok] for k in ("s", "d", "yaw", "pitch", "roll")])
    if len(ts) < 20:
        return None
    P[:, 2] = np.unwrap(P[:, 2])
    out, poses = [], []
    for i, img in enumerate(race.stream(code, f0, n, step)):
        j = np.searchsorted(ts, t[i])
        if j == 0 or j == len(ts) or ts[j] - ts[j - 1] > 1.2:
            continue
        x = np.array([np.interp(t[i], ts, P[:, k]) for k in range(5)])
        r = fit.rows(img, x, search)
        if len(r) >= 12:
            out.append(np.column_stack([np.full(len(r), len(poses)), r]).astype(np.float32))
            poses.append(np.r_[t[i], x])
    return (code, np.vstack(out), np.array(poses)) if out else None


def solve(data, length, rounds=6, scale=2.0, start=None):
    """Corrections ``{side: (cells, 2)}`` (sideways, height) from collected rows; poses are eliminated one by one."""
    nc = int(np.ceil(length / CELL))
    sides = (1, -1, 2)
    N = nc * 3 * 2
    theta = np.zeros(N) if start is None else start
    col = {s: k * nc for k, s in enumerate(sides)}
    blocks = []
    base = 0
    R = []
    for _, r, p in data:
        r = r.astype(float)
        r[:, 0] += base
        base += len(p)
        R.append(r)
    R = np.vstack(R)
    R = R[np.argsort(R[:, 0], kind="stable")]
    pic = R[:, 0].astype(int)
    u = (R[:, 2] % length) / CELL
    i0 = u.astype(int) % nc
    fr = u - np.floor(u)
    c0 = np.vectorize(col.get)(R[:, 1].astype(int))
    idx = np.column_stack([c0 + i0, c0 + (i0 + 1) % nc])
    J = np.column_stack([R[:, 7] * (1 - fr), R[:, 7] * fr, R[:, 8] * (1 - fr), R[:, 8] * fr]) / R[:, 4:5]
    idx = np.column_stack([idx, idx + 3 * nc])
    Jp, y, share = R[:, 9:14] / R[:, 4:5], R[:, 3] / R[:, 4], R[:, 5] * np.clip(R[:, 6] / 60, .3, 1)
    cuts = np.r_[0, np.flatnonzero(np.diff(pic)) + 1, len(pic)]
    q = np.zeros((len(cuts) - 1, 5))
    owner = np.repeat(np.arange(len(cuts) - 1), np.diff(cuts))
    reg = np.zeros((N, N))
    for part, (pr, be) in enumerate(zip(PRIOR, BEND)):
        for k in range(3):
            o = part * 3 * nc + k * nc
            D = np.roll(np.eye(nc), 1, 1) - 2 * np.eye(nc) + np.roll(np.eye(nc), -1, 1)
            reg[o:o + nc, o:o + nc] = np.eye(nc) / pr ** 2 + D.T @ D / be ** 2
    for _ in range(rounds):
        res = y - np.sum(J * theta[idx], 1) - np.sum(Jp * q[owner], 1)
        w = share * .15 / (1 + (res / scale) ** 2) ** 2
        A, g = reg.copy(), np.zeros(N)
        for a, b in zip(cuts[:-1], cuts[1:]):
            wj = J[a:b] * w[a:b, None]
            cols, inv = np.unique(idx[a:b], return_inverse=True)
            inv = inv.reshape(-1, 4)
            Jm = np.zeros((b - a, len(cols)))
            np.add.at(Jm, (np.arange(b - a)[:, None], inv), J[a:b])
            W = w[a:b, None]
            P = (Jp[a:b] * W).T @ Jp[a:b] + np.diag(1 / POSE ** 2)
            C = (Jm * W).T @ Jp[a:b]
            K = np.linalg.solve(P, np.column_stack([C.T, (Jp[a:b] * W).T @ y[a:b]]))
            A[np.ix_(cols, cols)] += (Jm * W).T @ Jm - C @ K[:, :-1]
            g[cols] += (Jm * W).T @ y[a:b] - C @ K[:, -1]
            blocks = blocks
        theta = np.linalg.solve(A, g)
        part = y - np.sum(J * theta[idx], 1)
        for n, (a, b) in enumerate(zip(cuts[:-1], cuts[1:])):
            W = w[a:b, None]
            q[n] = np.linalg.solve((Jp[a:b] * W).T @ Jp[a:b] + np.diag(1 / POSE ** 2), (Jp[a:b] * W).T @ part[a:b])
    before = y
    after = y - np.sum(J * theta[idx], 1) - np.sum(Jp * q[owner], 1)
    sd = np.sqrt(np.diag(np.linalg.inv(A)))
    shape = lambda v: {s: np.column_stack([v[col[s]:col[s] + nc], v[3 * nc + col[s]:3 * nc + col[s] + nc]]) for s in sides}  # noqa: E731
    seen = {s: np.bincount(i0[R[:, 1] == s], minlength=nc) for s in sides}
    return dict(shift=shape(theta), sd=shape(sd), seen=seen, pictures=len(cuts) - 1, before=float(np.median(np.abs(before))), after=float(np.median(np.abs(after))))


def corrected(lmap, shift):
    """The map with the corrections added (inner and outer edge together)."""
    from .onboard import LineMap
    s = np.arange(lmap.n)
    ed = {}
    for side in lmap.sides:
        c = shift[side]
        d, z = (np.interp(s, CELL * np.arange(len(c) + 1), np.r_[c[:, k], c[0, k]]) for k in (0, 1))
        a = lmap.edge[side].copy()
        a[~lmap.valid[side]] = np.nan
        ed[side] = a + np.column_stack([d, d, z])
    return LineMap(lmap.track, ed[1], ed[-1], extra=ed.get(2))


def gather(key, tag, spans, every=2, search=26, workers=12, cars=race.CARS):
    jobs = [(key, c, tag, a, b, every, search) for a, b in spans for c in cars]
    with Pool(workers) as pool:
        return [r for r in pool.imap_unordered(collect, jobs, chunksize=1) if r]


def save(fit, name, least=12):
    """Write the corrections as ``name``; places seen in few pictures keep the smooth value the priors give them."""
    np.savez(race.RACE / f"{name}.npz", left=fit["shift"][1], right=fit["shift"][-1], pit=fit["shift"][2] * (fit["seen"][2] >= least)[:, None],
             seen=np.column_stack([fit["seen"][k] for k in (1, -1, 2)]))
