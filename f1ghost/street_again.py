"""A second look at pictures the first run did not recognise although the camera looks forward and the car was placed shortly before and after. Their place is then
known to a few metres, so instead of searching along the road every picture is compared with nine map pictures around that place. Along fast stretches between plain
walls two map pictures give 15 to 20 common points, nine give the 25 that are asked for. Same rows as ``street.run``, in a folder of their own."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import street, street_map, visual

REFS = np.array([-16., -12., -8., -4., -1., 3., 7., 11., 15.])       # m, relative to where the car should be
REACH = 12.0                                    # s: placed pictures at most so far before and after
LEAST = 25


def missing(r, road):
    """Rows (t, frame, expected place, rough place) of pictures worth a second look."""
    ok = r[:, 14] >= LEAST
    if ok.sum() < 5:
        return np.zeros((0, 4))
    s, _, _ = road.project(r[ok, 2:5])
    t, L = r[ok, 0], road.length
    off = (s - r[ok, 16] + L / 2) % L - L / 2
    k = (r[:, 14] < LEAST) & np.isin(r[:, 17], (0, 3))
    j = np.searchsorted(t, r[:, 0])
    k &= (j > 0) & (j < len(t))
    j = np.clip(j, 1, len(t) - 1)
    k &= (r[:, 0] - t[j - 1] < REACH) & (t[j] - r[:, 0] < REACH) & (np.abs(off[j] - off[j - 1]) < 40)
    return np.column_stack([r[:, 0], r[:, 1], r[:, 16] + np.interp(r[:, 0], t, off), r[:, 16]])[k]


def run(circuit, folder, out, windows, codes=None, step=street.STEP, until=None, log=print):
    """For every finished stretch in ``folder`` that begins inside ``windows``. Stops at the time of day ``until`` (seconds since 1970)."""
    import torch
    road, pm = street_map.Road.load(circuit.work / "road.npz"), street.PictureMap(circuit.work / "points.npz")
    net, match, pool = visual.Points(street.N), visual.Matcher(6), ThreadPoolExecutor(6)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [p for p in sorted(folder.glob("???_?????.npz"), key=lambda p: (p.stem[4:], p.stem)) if any(a <= int(p.stem[4:]) < b for a, b in windows)
            and (codes is None or p.stem[:3] in codes) and not (out / p.name).exists()]

    def read(p):
        """Pictures of all runs of missing ones (runs closer than 4 s are read as one)."""
        m = missing(np.load(p)["rows"], road)
        if not len(m):
            return p, m, None
        g = []
        for q in np.split(np.arange(len(m)), np.flatnonzero(np.diff(m[:, 1]) > 20 * step) + 1):
            f = m[q, 1].astype(int)
            want = set(((f - f[0]) // step).tolist())
            g += [x.copy() for i, x in enumerate(visual.pictures(circuit.video / f"{p.stem[:3]}.mp4", f[0], (f[-1] - f[0]) // step + 1, step)) if i in want]
        return p, m[:len(g)] if len(g) < len(m) else m, g
    start, done, won = time.time(), 0, 0
    with ThreadPoolExecutor(5) as readers:
        ahead = [readers.submit(read, p) for p in jobs[:8]]
        for n in range(len(jobs)):
            if until and time.time() > until:
                log("time is up", flush=True)
                break
            p, m, g = ahead.pop(0).result()
            if n + 8 < len(jobs):
                ahead.append(readers.submit(read, jobs[n + 8]))
            rows, own = [], circuit.top.get(p.stem[:3], 0)
            for a in range(0, len(m), 6):
                q = m[a:a + 6]
                x, d, v = net(np.stack(g[a:a + 6]))
                ref = np.stack([pm.near(q[:, 2] + r) for r in REFS], 1)
                i, r = np.repeat(np.arange(len(q)), len(REFS)), ref.ravel()
                h = [match(*(z[torch.from_numpy(i[b:b + 18]).cuda()] for z in (x, d, v)), *(z[torch.from_numpy(r[b:b + 18]).cuda()] for z in (pm.kp, pm.de, pm.sc)))[0].cpu().numpy() for b in range(0, len(i), 18)]
                h, xy = np.concatenate(h).reshape(len(q), len(REFS), -1), x.cpu().numpy()

                def one(k):
                    P, Q = [], []
                    for w in range(len(REFS)):
                        o = np.flatnonzero(h[k, w] >= 0)
                        X = pm.xyz[ref[k, w]][h[k, w][o]]
                        good = np.isfinite(X[:, 0])
                        P.append(xy[k][o[good]] + .5)
                        Q.append(X[good])
                    P, Q = np.vstack(P), np.vstack(Q)
                    z = street.solve(P, Q, own) if len(P) >= LEAST else None
                    return None if z is None else (*z[:2], len(np.unique(P[z[2]], axis=0)), len(P))
                for k, z in enumerate(pool.map(one, range(len(q)))):
                    z = z if z and z[2] >= LEAST else None
                    rows.append((*q[k, :2], *(z[1] if z else [np.nan] * 3), *(z[0].ravel() if z else [np.nan] * 9), z[2] if z else 0, z[3] if z else 0, q[k, 3], -1 if z else 0, own if z else -1))
            A = np.array(rows, float).reshape(-1, 19)
            np.savez_compressed(out / p.name, rows=A)
            done, won = done + len(A), won + int((A[:, 14] > 0).sum())
            log(f"{time.strftime('%H:%M:%S')} {p.stem}: {(A[:, 14] > 0).sum()} of {len(A)} recognised now; {won} of {done}, {done / (time.time() - start):.0f} pictures/s", flush=True)


__all__ = ["run", "missing"]
