"""Where is each car on a street circuit? Every picture is recognised in a 3-D map of the walls, signs, houses and paint that was
built from five cars' own laps (``street_map.py``). Known points seen in the picture give the full camera pose. No painted line needed."""
import json
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np

from . import visual

VIEWS = ("front", "rear", "helmet", "unknown")
STEP = 10                         # frames between pictures: 5 a second
N = 1024                          # points per picture
BATCH = 16
NEARBY = (0.0, -8.0, 9.0, -20.0, 21.0, -34.0, 35.0)              # m: where else to look when the car was recognised just before ...
ANYWHERE = (0.0, -25.0, 25.0, -12.0, 12.0, -40.0, 40.0, -55.0, 55.0)     # ... and when not
REFS = tuple(json.loads(os.environ.get("GHOSTGRID_REFS", "[-3.0, 4.0]")))            # m: map pictures compared with, relative to where the car should be


class PictureMap:
    """Points of the map pictures with their 3-D places. All on the card."""

    def __init__(self, path):
        import torch
        z = np.load(path)
        self.s, self.xyz = z["s"], z["xyz"]
        self.length, self.centre = float(z["length"]), z["centre"]
        self.kp, self.de, self.sc = (torch.from_numpy(z[k]).cuda() for k in ("kp", "de", "sc"))
        self.kp = self.kp.float()

    def near(self, s):
        g = (self.s[None] - np.atleast_1d(s)[:, None] + self.length / 2) % self.length - self.length / 2
        return np.abs(g).argmin(1)


def solve(xy, xyz, camera=None):
    """(R 3x3 world to camera, centre, inliers) of one picture, or None. ``camera`` = number in LENSES."""
    import poselib
    cam = {"model": "SIMPLE_RADIAL", "width": visual.W, "height": visual.H, "params": LENSES[camera or 0]}
    if len(xy) < 12:
        return None
    pose, info = poselib.estimate_absolute_pose(xy.astype(float), xyz.astype(float), cam,
                                                {"max_reproj_error": 3.0, "max_iterations": 1000, "min_iterations": 50}, {"loss_type": "CAUCHY", "loss_scale": 1.0})
    k = np.array(info["inliers"], bool)
    if k.sum() < 12:
        return None
    return pose.R, -pose.R.T @ pose.t, k


CAMERA = [718.0, 640.5, 359.7, -.005]          # px at 1280 x 720, solved with the map from five cars (716.7 to 720.0)


# the forward view above the driver; the camera on the side pod; the camera in the visor. The map gives the place of the camera itself,
# so a camera that turns with the head is no problem
LENSES = [CAMERA, [520.0, 640.5, 359.7, 0.0], [850.0, 640.5, 359.7, -.15],
          [905.0, 640.5, 359.7, -.249], [1090.0, 640.5, 359.7, -.083],                 # looking back: Alpine; the others
          [640.0, 640.5, 359.7, -.009],                                                      # GAS in Monaco: a wider lens above the driver
          [737.0, 640.5, 359.7, .006],                                                       # six cars in Austria: a slightly longer one
          [731.0, 640.5, 359.7, .004],
          [820.0, 640.5, 359.7, -.2], [1050.0, 640.5, 359.7, -.083]]                                                       # five cars in Monaco, the same way; ALB's in Azerbaijan looking back, from how much the picture turns in a corner of 90 degrees; the Ferraris' in Austria, the same way in one of 138
FRONT, BACK = (0, 1, 2), (3, 4)


def solve_any(xy, xyz, first=0, among=FRONT):
    """Like ``solve``, trying the other forward-looking cameras when the first one does not fit: (..., number of the lens)."""
    best = None
    for k in (first, *(j for j in among if j != first)):
        got = solve(xy, xyz, k)
        if got is not None and (best is None or got[2].sum() > best[2].sum()):
            best = (*got, k)
        if best is not None and best[2].sum() >= .5 * len(xy):
            break
    return best


def empty(folder, share=.12):
    """[(car, from, to)] of finished stretches where at least ``share`` of the pictures were not placed: another camera may help."""
    out = []
    for p in sorted(Path(folder).glob("???_?????.npz")):
        r = np.load(p)["rows"]
        if len(r) and np.mean(r[:, 14] == 0) >= share and np.sum((r[:, 14] == 0) & (r[:, 17] != 0)) >= 25:
            out.append((p.stem[:3], float(int(p.stem[4:])), float(np.ceil(r[-1, 0]))))
    return out


def run(circuit, folder, windows, codes=None, step=STEP, readers=6, log=print, map_path=None, back=False, jobs=None):
    """Rows: t, frame, centre (3), rotation (9), recognised points, tried points, rough place, view (-1 = placed, else index in VIEWS), number of the lens.
    Pictures of ``codes`` in ``windows`` [(from, to)] s. One file per car and window: t, frame, centre, R, number of points, view."""
    import torch
    from . import view
    kinds = view.default()
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    codes = codes or circuit.codes
    lenses = lambda c: BACK if back else (circuit.top.get(c, 0), *FRONT[1:])  # noqa: E731
    pm, net, match = PictureMap(map_path or circuit.work / "points.npz"), visual.Points(N, visual.rear_mask() if back else None), visual.Matcher(6)      # 6 of 9 layers: 2 mm different (median), same share placed
    todo = jobs if jobs is not None else [(c, a, b) for a, b in windows for c in codes if a < circuit.end(c) + 3]
    todo = [j for j in todo if not (folder / f"{j[0]}_{int(j[1]):05d}.npz").exists()]
    jobs, out, lock = iter(todo), queue.Queue(maxsize=24), threading.Lock()

    def read(card):
        while True:
            with lock:
                j = next(jobs, None)
            if j is None:
                out.put(None)
                return
            c, a, b = j
            first = int(np.ceil(circuit.frame(c, a) / step)) * step
            n = int((b - a) * circuit.fps / step)
            buf = []
            for k, g in enumerate(visual.pictures(circuit.video / f"{c}.mp4", first, n, step, card)):
                buf.append((k, g.copy()))
                if len(buf) == BATCH:
                    out.put((j, first, n, buf, False))
                    buf = []
            out.put((j, first, n, buf, True))

    for k in range(readers):                            # the card decodes about 550 frames a second in all; the processor adds to that
        threading.Thread(target=read, args=(k < 2,), daemon=True).start()
    from concurrent.futures import ThreadPoolExecutor
    pool, ended, res, shift, start, done = ThreadPoolExecutor(6), 0, {}, {}, time.time(), 0
    lens, lost, points = {}, {}, {}
    while ended < readers:
        q = out.get()
        if q is None:
            ended += 1
            continue
        j, first, n, buf, last = q
        c, a, b = j
        if buf:
            t = circuit.time(c, first + step * np.array([k for k, _ in buf]))
            grey = np.stack([g for _, g in buf])
            s0 = circuit.place(c, t) * pm.length / circuit.length
            x, d, v = net(grey)
            found = [None] * len(buf)
            tries = [shift[j] + x for x in NEARBY] if j in shift else list(ANYWHERE)
            # nothing recognised for a while (another camera, a logo): a few pictures are searched for; all of them once one is found
            probe = lost.get(j, 0) >= 2
            for g0 in tries + ([0.0] if probe else []):
                miss = [i for i in range(len(buf)) if found[i] is None]
                if probe:
                    hit = [i for i in range(len(buf)) if found[i] is not None]
                    if hit:                             # found again: the whole batch at the place just learned
                        k = int(np.argmin(np.sum((pm.centre - found[hit[0]][1]) ** 2, 1)))
                        g0, probe = (pm.s[k] - s0[hit[0]] + pm.length / 2) % pm.length - pm.length / 2, False
                    else:
                        miss = miss[1::7]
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
                    got = solve_any(P, Q, lens.get(j, lenses(c)[0]), lenses(c)) if len(P) >= 25 else None
                    return None if got is None else (*got[:2], int(got[2].sum()), len(P), ref[k, len(REFS) // 2], len(np.unique(P[got[2]], axis=0)), got[3], P, Q)
                for k, got in zip(miss, pool.map(one, range(len(miss)))):
                    if got is not None and got[5] >= 25:
                        found[k] = got
                good = [i for i in miss if found[i] is not None]
                if len(good) >= max(3, len(buf) // 3) and j not in shift:
                    break
            def kind(i):                                  # why not placed: another camera, or a forward view that was not recognised?
                return -1 if found[i] is not None else VIEWS.index(kinds.kind(grey[i].reshape(36, 20, 64, 20).mean((1, 3)))[0])
            seen_by = list(pool.map(kind, range(len(buf))))
            store, kept = res.setdefault(j, []), points.setdefault(j, [])
            off = []
            for i in range(len(buf)):
                g = found[i]
                store.append((t[i], first + step * buf[i][0], *(g[1] if g else [np.nan] * 3), *(g[0].ravel() if g else [np.nan] * 9), g[5] if g else 0, g[3] if g else 0, s0[i], seen_by[i], g[6] if g else -1))
                if g:                                             # all matches are kept: they can be solved again with a better lens
                    kept.append((first + step * buf[i][0], g[7], g[8]))
                if g:
                    k = int(np.argmin(np.sum((pm.centre - g[1]) ** 2, 1)))
                    off.append((pm.s[k] - s0[i] + pm.length / 2) % pm.length - pm.length / 2)
            lost[j] = 0 if off else lost.get(j, 0) + 1
            if off:
                lens[j] = int(np.bincount([g[6] for g in found if g is not None]).argmax())
            if len(off) >= 3:
                shift[j] = float(np.median(off))
            elif j in shift and not off:
                del shift[j]
            done += len(buf)
        if last:
            A = np.array(res.pop(j, []), float).reshape(-1, 19)
            K = points.pop(j, [])
            more = dict(of=np.repeat([k[0] for k in K], [len(k[1]) for k in K]), xy=np.vstack([k[1] for k in K]).astype(np.float32), xyz=np.vstack([k[2] for k in K]).astype(np.float32)) if K else {}
            np.savez_compressed(folder / f"{c}_{int(a):05d}.npz", rows=A, **more)
            log(f"{time.strftime('%H:%M:%S')} {c} {a:.0f}: {np.mean(A[:, 14] > 0) if len(A) else 0:.0%} of {len(A)} placed, median points {np.median(A[A[:, 14] > 0, 14]) if (A[:, 14] > 0).any() else 0:.0f}; {done / (time.time() - start):.0f} pictures/s", flush=True)
    (folder / "DONE").write_text(json.dumps([len(todo)]))
