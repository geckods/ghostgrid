"""Where is each car on a street circuit? Every picture is recognised in a 3-D map of the walls, signs, houses and paint that was
built from five cars' own laps (``street_map.py``). Known points seen in the picture give the full camera pose. No painted line needed."""
import json
import queue
import threading
import time
from pathlib import Path

import numpy as np

from . import monaco, visual

STEP = 10                         # frames between pictures: 5 a second
N = 1024                          # points per picture
BATCH = 16
REFS = (-6.0, 0.0, 7.0)           # m: map pictures compared with, relative to where the car should be


class PictureMap:
    """Points of the map pictures with their 3-D places. All on the card."""

    def __init__(self, path):
        import torch
        z = np.load(path)
        self.s, self.xyz = z["s"], z["xyz"]
        self.length = float(z["length"])
        self.kp, self.de, self.sc = (torch.from_numpy(z[k]).cuda() for k in ("kp", "de", "sc"))
        self.kp = self.kp.float()

    def near(self, s):
        g = (self.s[None] - np.atleast_1d(s)[:, None] + self.length / 2) % self.length - self.length / 2
        return np.abs(g).argmin(1)


def solve(xy, xyz, guess=None):
    """(R 3x3 world to camera, centre, inliers, rms px, spread) of one picture, or None."""
    import poselib
    cam = {"model": "SIMPLE_RADIAL", "width": visual.W, "height": visual.H, "params": CAMERA}
    if len(xy) < 12:
        return None
    pose, info = poselib.estimate_absolute_pose(xy.astype(float), xyz.astype(float), cam,
                                                {"max_reproj_error": 3.0, "max_iterations": 1000, "min_iterations": 50}, {"loss_type": "CAUCHY", "loss_scale": 1.0})
    k = np.array(info["inliers"], bool)
    if k.sum() < 12:
        return None
    return pose.R, -pose.R.T @ pose.t, k


CAMERA = [visual.F, visual.CX + .5, visual.CY + .5, .0043]


def run(folder, windows, codes=monaco.CARS, step=STEP, readers=5, log=print, cameras=None, map_path=None, views=True):
    """Pictures of ``codes`` in ``windows`` [(from, to)] s. One file per car and window: t, frame, centre, R, number of points, view."""
    import torch
    from . import view
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    places, _ = monaco.places()
    pm, net, match = PictureMap(map_path or monaco.WORK / "map" / "points.npz"), visual.Points(N), visual.Matcher()
    todo = [(c, a, b) for a, b in windows for c in codes if a < places[c].end + 3 and not (folder / f"{c}_{int(a):05d}.npz").exists()]
    kinds, lights, jobs, out, lock = view.default(), monaco.lights(), iter(todo), queue.Queue(maxsize=24), threading.Lock()

    def read():
        while True:
            with lock:
                j = next(jobs, None)
            if j is None:
                out.put(None)
                return
            c, a, b = j
            first = int(np.ceil(monaco.frame_at(c, a) / step)) * step
            n = int((b - a) * monaco.FPS / step)
            buf = []
            for k, g in enumerate(visual.pictures(monaco.VIDEO / f"{c}.mp4", first, n, step)):
                buf.append((k, g.copy()))
                if len(buf) == BATCH:
                    out.put((j, first, n, buf, False))
                    buf = []
            out.put((j, first, n, buf, True))

    for _ in range(readers):
        threading.Thread(target=read, daemon=True).start()
    from concurrent.futures import ThreadPoolExecutor
    pool, ended, res, shift, start, done = ThreadPoolExecutor(6), 0, {}, {}, time.time(), 0
    while ended < readers:
        q = out.get()
        if q is None:
            ended += 1
            continue
        j, first, n, buf, last = q
        c, a, b = j
        if buf:
            t = (first + step * np.array([k for k, _ in buf]) - lights[c]) / monaco.FPS + monaco.LIGHTS_T
            grey = np.stack([g for _, g in buf])
            small = [g[2:716, 7:1273].astype(np.float32) for g in grey] if False else None
            s0 = places[c].at(t)[0]
            x, d, v = net(grey)
            found = [None] * len(buf)
            tries = [shift.get(j, 0.0)] if j in shift else [0.0, -25.0, 25.0, -55.0, 55.0]
            for g0 in tries:
                miss = [i for i in range(len(buf)) if found[i] is None]
                if not miss:
                    break
                ref = np.stack([pm.near(s0[miss] + g0 + r) for r in REFS], 1)
                i = torch.tensor(np.repeat(miss, len(REFS))).cuda()
                r = torch.from_numpy(ref.ravel()).cuda()
                m, _ = match(x[i], d[i], v[i], pm.kp[r], pm.de[r], pm.sc[r])
                m, xy = m.cpu().numpy().reshape(len(miss), len(REFS), -1), x.cpu().numpy()

                def one(k):
                    P, Q, seen = [], [], set()
                    for w in range(len(REFS)):
                        o = np.flatnonzero(m[k, w] >= 0)
                        X = pm.xyz[ref[k, w]][m[k, w][o]]
                        good = np.isfinite(X[:, 0])
                        P.append(xy[miss[k]][o[good]] + .5)
                        Q.append(X[good])
                    P, Q = np.vstack(P), np.vstack(Q)
                    got = solve(P, Q)
                    return None if got is None else (*got[:2], int(got[2].sum()), len(P), ref[k, 1], len(np.unique(P[got[2]], axis=0)))
                for k, got in zip(miss, pool.map(one, range(len(miss)))):
                    if got is not None and got[5] >= 25:
                        found[k] = got
                good = [i for i in miss if found[i] is not None]
                if len(good) >= max(3, len(buf) // 3) and j not in shift:
                    break
            store = res.setdefault(j, [])
            off = []
            for i in range(len(buf)):
                g = found[i]
                store.append((t[i], first + step * buf[i][0], *(g[1] if g else [np.nan] * 3), *(g[0].ravel() if g else [np.nan] * 9), g[5] if g else 0, g[3] if g else 0, s0[i]))
                if g:
                    k = int(np.argmin(np.sum((pm.centre - g[1]) ** 2, 1))) if hasattr(pm, "centre") else g[4]
                    off.append((pm.s[k] - s0[i] + pm.length / 2) % pm.length - pm.length / 2)
            if len(off) >= 3:
                shift[j] = float(np.median(off))
            elif j in shift and not off:
                del shift[j]
            done += len(buf)
        if last:
            A = np.array(res.pop(j, []), float).reshape(-1, 17)
            np.savez_compressed(folder / f"{c}_{int(a):05d}.npz", rows=A)
            log(f"{time.strftime('%H:%M:%S')} {c} {a:.0f}: {np.mean(A[:, 14] > 0) if len(A) else 0:.0%} of {len(A)} placed, median points {np.median(A[A[:, 14] > 0, 14]) if (A[:, 14] > 0).any() else 0:.0f}; {done / (time.time() - start):.0f} pictures/s", flush=True)
    (folder / "DONE").write_text(json.dumps([len(todo)]))
