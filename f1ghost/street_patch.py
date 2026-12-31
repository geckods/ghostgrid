"""A denser map of one stretch where the first map is weak (Monaco's tunnel: dark, blurred, few points). More cars, pictures with evened-out
contrast. Its entry is held where the first map is good. The exit is not: the first map's own closing error sits in this stretch (the tunnel is
3-4 % longer there than the cars drove). The patch therefore gets its own reference line, the path of the same car, so that sideways positions
run on without a step; places are mapped to the first map's between the two ends."""
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from types import SimpleNamespace

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import street, street_map, street_sfm, visual

POINTS = 1400


def even(grey, k=65, eps=1.0):
    """Local contrast evened out: every neighbourhood of ``k`` pixels gets the same mean and spread."""
    import torch
    import torch.nn.functional as F
    x, p = torch.from_numpy(np.asarray(grey)).cuda().float()[:, None], k // 2
    b = lambda v: F.avg_pool2d(F.pad(v, (p, p, p, p), mode="replicate"), k, 1)  # noqa: E731
    m = b(x)
    s = (b(x * x) - m * m).clamp(min=0).sqrt()
    return (128 + 45 * (x - m) / (s + eps)).clamp(0, 255).byte()[:, 0].cpu().numpy()


class Patch(street_sfm.Laps):
    def __init__(self, circuit, laps, work, span, weak, times=None):
        """``span`` = (from, to) m of the map lap covered; ``weak`` = the part inside it where the first map is not trusted.
        ``times`` = {lap: (from, to)} s when the stretch is not simply part of the lap (pit lane)."""
        super().__init__(circuit, laps, work)
        self.circuit, self.span, self.weak, self.first = circuit, span, weak, circuit.work
        self.road = street_map.Road.load(self.first / "road.npz")
        self.L, self.camera = self.road.length, tuple(street.CAMERA)
        self.c, self.times = SimpleNamespace(line=self.road.line), times or {}


def extract(q, log=print):
    todo = [n for n in q.names if not (q.work / f"{n}.anchor.npz").exists()]
    pm = net = None
    for n in todo:
        if net is None:
            net, near, match, pm = visual.Points(POINTS), visual.Points(street.N), visual.Matcher(), street.PictureMap(q.first / "points.npz")
        c, k = n[:3], int(n[3:])
        a, b = q.times.get(n) or q.circuit.lap(c, k)
        t = np.arange(a, b, .02)
        s = q.circuit.place(c, t) * q.L / q.circuit.length
        u = s - (k - 1) * q.L
        w = np.flatnonzero((u > q.span[0]) & (u < q.span[1]))
        first, count = int(q.circuit.frame(c, t[w[0]])), len(w)
        s, keep, last = s[w], [], -1e9
        for i in range(count):
            if s[i] - last >= (2.4 if n == q.names[0] else 4.0):
                keep.append(i)
                last = s[i]
        want = set(keep)
        g = np.array([x.copy() for i, x in enumerate(visual.pictures(q.circuit.video / f"{c}.mp4", first, count, 1)) if i in want])
        keep = np.array(keep[:len(g)])
        o = [net(even(g[i:i + 8])) for i in range(0, len(g), 8)]
        kp, de, sc = (np.concatenate([x[j].cpu().numpy() for x in o]) for j in range(3))
        # pictures outside the weak part: placed in the first map
        v, names, Rs, Cs = s[keep] - (k - 1) * q.L, [], [], []
        got, shift, last_hit = {}, 0.0, -99
        for i in np.flatnonzero((v < q.weak[0]) | (v > q.weak[1])):
            x, d, m_ = near(g[i:i + 1])
            wide = i - last_hit > 12                    # nothing found lately: look further along the road
            r = pm.near(v[i] + (shift if not wide else 0) + np.array([-36., -24., -12., 0., 12., 24., 36.] if wide else [-4., 0., 4.]))
            m = match(*(z.expand(len(r), *z.shape[1:]) for z in (x, d, m_)), pm.kp[r], pm.de[r], pm.sc[r])[0].cpu().numpy()
            xy, P, Q = x.cpu().numpy()[0], [], []
            for e in range(len(r)):
                h = np.flatnonzero(m[e] >= 0)
                X = pm.xyz[r[e]][m[e][h]]
                good = np.isfinite(X[:, 0])
                P.append(xy[h[good]] + .5)
                Q.append(X[good])
            z = street.solve(np.vstack(P), np.vstack(Q))
            if z is not None and z[2].sum() >= 60:
                got[i], last_hit = z, i
                shift = float((pm.s[np.argmin(np.sum((pm.centre - z[1]) ** 2, 1))] - v[i] + q.L / 2) % q.L - q.L / 2)
        for i, z in got.items():
            names.append(i)
            Rs.append(z[0])
            Cs.append(z[1])
        # the rough place is corrected by what the ends say
        sm = q.road.project(np.array(Cs))[0] if got else np.zeros(0)
        x = v[names] if got else v[:0]
        y = sm + np.round((x - sm) / q.L) * q.L
        fr = first + keep
        np.savez(q.work / f"{n}.npz", kp=kp.astype(np.float32), de=de, sc=sc, s=s[keep], frame=fr)
        np.save(q.work / f"{n}.s.npy", s[keep])
        np.save(q.work / f"{n}.f.npy", fr)
        np.savez(q.work / f"{n}.anchor.npz", i=np.array(names, int), R=np.array(Rs), C=np.array(Cs), x=x, y=y)
        lo, hi = (x < q.weak[0]).sum(), (x > q.weak[1]).sum()
        log(f"{n}: {len(keep)} pictures, held before {lo} and after {hi}, rough place off by {np.median(y[x < q.weak[0]] - x[x < q.weak[0]]) if lo else np.nan:.1f} and "
            f"{np.median(y[x > q.weak[1]] - x[x > q.weak[1]]) if hi else np.nan:.1f} m", flush=True)
    good = []
    for n in q.names:
        z = np.load(q.work / f"{n}.anchor.npz")
        lo, hi = z["x"] < q.weak[0], z["x"] > q.weak[1]
        if lo.sum() < 8 or hi.sum() < 1:
            continue                                    # another camera, or not recognised at one end
        good.append(n)
        f = np.load(q.work / f"{n}.f.npy")
        a, b = np.median((z["y"] - z["x"])[lo]), np.median((z["y"] - z["x"])[hi])
        q.offset[n] = ([z["x"][lo].max(), z["x"][hi].min()], [a, b])
        for i, R, C in zip(z["i"][lo], z["R"][lo], z["C"][lo]):
            q.anchor[f"{n}/{i:05d}_{f[i]}"] = (R, C)
    q.names = good
    log(f"laps used: {good}, {len(q.anchor)} pictures held", flush=True)


def _refine(a):
    """Turning and direction of travel of one pair, started from what the road says; free search falls for the long parallel lines."""
    import poselib
    i, j, x, y, R, t, m, fa, fb = a                     # points without lens distortion, focal lengths
    f, cx, cy = (fa + fb) / 2, visual.W / 2, visual.H / 2
    ca, cb = ({"model": "SIMPLE_PINHOLE", "width": visual.W, "height": visual.H, "params": [v, cx, cy]} for v in (fa, fb))
    h = lambda p, v: np.column_stack([(p[:, 0] - cx) / v, (p[:, 1] - cy) / v, np.ones(len(p))])  # noqa: E731
    X, Y, z = h(x, fa), h(y, fb), poselib.CameraPose()
    z.R, z.t = R, t
    keep = np.ones(len(x), bool)

    def error(z):
        T = np.array([[0, -z.t[2], z.t[1]], [z.t[2], 0, -z.t[0]], [-z.t[1], z.t[0], 0]])
        E = T @ z.R
        u, w = X @ E.T, Y @ E
        return f * np.abs(np.sum(Y * u, 1)) / np.sqrt(np.sum(u[:, :2] ** 2, 1) + np.sum(w[:, :2] ** 2, 1) + 1e-18)
    for limit, scale in ((25., 4.), (8., 2.), (3., 1.)):
        keep = error(z) < limit
        if keep.sum() < 15:
            return i, j, None, None
        z, _ = poselib.refine_relative_pose(x[keep], y[keep], z, ca, cb, {"loss_type": "CAUCHY", "loss_scale": scale, "max_iterations": 40})
    keep = error(z) < 2.0
    off = np.degrees(np.arccos(np.clip((np.trace(z.R @ R.T) - 1) / 2, -1, 1)))
    way = np.degrees(np.arccos(np.clip(z.t @ t / np.linalg.norm(z.t) / np.linalg.norm(t), -1, 1)))
    return i, j, np.r_[z.R.ravel(), z.t / np.linalg.norm(z.t), keep.sum(), off, way], m[keep]


def straight(x, lens):
    """Pixels with the lens distortion taken out, about the middle of the picture."""
    f, cx, cy, k = lens
    d = (np.asarray(x, float) - [cx, cy]) / f
    u = d.copy()
    for _ in range(12):
        u = d / (1 + k * np.sum(u * u, 1))[:, None]
    return u * f + [visual.W / 2, visual.H / 2]


def guide(q, log=print, workers=9, off=4.0):
    """All pairs refined from the road's direction; the pairs' confirmed matches in ``clean.db`` are replaced by those that agree."""
    if (q.work / "guide.npz").exists():
        return
    c = sqlite3.connect(q.work / "clean.db")
    names, S, road = dict(c.execute("select image_id,name from images")), q.rough(), q.road
    lens = {i: tuple(q.lens.get(n.split("/")[0], q.camera)) for i, n in names.items()}
    K = {i: straight(np.frombuffer(b, np.float32).reshape(-1, 2), lens[i]) for i, b in c.execute("select image_id,data from keypoints")}
    P = lambda v: np.array([np.interp(v % road.length, road.arc, road.line[:, k], period=road.length) for k in range(3)])  # noqa: E731

    def pose(n):
        if n in q.anchor or n in q.start:
            return q.anchor.get(n) or q.start[n]
        f = P(S[n] + 4) - P(S[n] - 4)
        f /= np.linalg.norm(f)
        lf = np.array([-f[1], f[0], 0]) / np.hypot(f[0], f[1])
        u, a, e, g = np.cross(f, lf), q.pitch, lf if q.back else -lf, -f if q.back else f
        return np.stack([e, -(np.sin(a) * g + np.cos(a) * u), np.cos(a) * g - np.sin(a) * u]), P(S[n]) + [0, 0, street_sfm.HEIGHT]
    at, J = {k: pose(n) for k, n in names.items()}, []
    for p, b in c.execute("select pair_id,data from matches where rows>=15"):
        j = p % street_sfm.MAX_ID
        i, m = (p - j) // street_sfm.MAX_ID, np.frombuffer(b, np.uint32).reshape(-1, 2)
        (Ra, Ca), (Rb, Cb) = at[i], at[j]
        t = -Rb @ (Cb - Ca)
        J.append((i, j, K[i][m[:, 0]], K[j][m[:, 1]], Rb @ Ra.T, t / np.linalg.norm(t), m, lens[i][0], lens[j][0]))
    with Pool(workers) as pool:
        r = pool.map(_refine, J, chunksize=32)
    apart = {(a[0], a[1]): abs(S[names[a[0]]] - S[names[a[1]]]) for a in J}
    ok = [x for x in r if x[2] is not None and x[2][12] >= 20 and x[2][13] < off and (apart[x[0], x[1]] < 7 or x[2][14] < 25)]
    c.execute("delete from two_view_geometries")
    cols = [x[1] for x in c.execute("pragma table_info(two_view_geometries)")]
    for i, j, _, m in ok:
        row = dict(pair_id=int(i) * street_sfm.MAX_ID + int(j), rows=len(m), cols=2, data=m.astype(np.uint32).tobytes(), config=2)
        c.execute(f"insert into two_view_geometries ({','.join(k for k in row if k in cols)}) values ({','.join('?' * len(row))})", list(row.values()))
    c.commit()
    np.savez(q.work / "guide.npz", i=[x[0] for x in ok], j=[x[1] for x in ok], v=np.array([x[2][:13] for x in ok]))
    log(f"{len(ok)} of {len(J)} pairs agree with the road's direction; median matches {np.median([x[2][12] for x in ok]):.0f}, median turn off the road's {np.median([x[2][13] for x in ok]):.2f} deg", flush=True)


def build(q, log=print):
    """``points.npz`` like the first map's, and the reference line's road replaced inside the weak part."""
    import pycolmap
    rec = pycolmap.Reconstruction(str(q.work / "ba"))
    z = np.load(q.work / "init.npz")
    org = z["C"].mean(0)
    F = {n: dict(np.load(q.work / f"{n}.npz")) for n in q.names}
    P3 = {i: p.xyz + org for i, p in rec.points3D.items()}
    out = {k: [] for k in ("lap", "centre", "R", "xyz", "kp", "de", "sc")}
    number = []
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        n, i = im.name.split("/")[0], int(im.name.split("/")[1].split("_")[0])
        number.append(i)
        g = im.cam_from_world()
        R, x = g.rotation.matrix(), np.full((1024, 3), np.nan)
        for k, p in enumerate(im.points2D):
            if k < 1024 and p.has_point3D():
                x[k] = P3[p.point3D_id]
        for k, v in zip(out, (n, -R.T @ g.translation + org, R, x, *(F[n][j][i][:1024] for j in ("kp", "de", "sc")))):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    C, lap = out["centre"], out["lap"]
    # reference line: the main car's path, 1 m steps, on the road; places: the first map's where the main car was recognised in it
    p = C[lap == q.names[0]]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    z = np.load(q.work / f"{q.names[0]}.anchor.npz")
    z = {k: z[k] for k in z}
    own_i = {k: e for e, k in enumerate(np.array(number)[lap == q.names[0]])}
    have = np.array([k in own_i for k in z["i"]])
    z = {k: v[have] for k, v in z.items()}
    at, own = d[[own_i[k] for k in z["i"]]], z["y"]
    lo, hi = z["x"] < q.weak[0], z["x"] > q.weak[1]
    log(f"length between the ends: {np.median(at[hi]) - np.median(at[lo]):.1f} m here, {np.median(own[hi]) - np.median(own[lo]):.1f} m in the first map, "
        f"{np.median(z['x'][hi]) - np.median(z['x'][lo]):.1f} m driven (speed channel, stretched to the lap)", flush=True)
    m = int(d[-1])
    g = np.arange(m + 1.)
    k = np.r_[np.flatnonzero(lo), np.flatnonzero(hi)]
    axis = np.interp(g, at[k], own[k])
    axis = np.where(g < at[k[0]], own[k[0]] + g - at[k[0]], np.where(g > at[k[-1]], own[k[-1]] + g - at[k[-1]], axis))
    line = np.column_stack([gaussian_filter1d(np.interp(g, d, p[:, j]), 2.0, mode="nearest") for j in range(3)]) - [0, 0, street_map.GROUND_CAMERA]
    np.savez(q.work / "road.npz", line=line, axis=axis, up=np.interp(axis, q.road.arc, q.road.up), length=q.L, weak=q.weak)
    road = Piece(q.work / "road.npz")
    s, d, h = road.project(C)
    np.savez(q.work / "points.npz", s=s, d=d, length=q.L, **out)
    np.savez(q.work / "cloud.npz", xyz=np.array([x.xyz + org for x in rec.points3D.values() if x.track.length() >= 4]))
    k = (s > q.weak[0]) & (s < q.weak[1])
    log(f"{len(C)} pictures, with 3-D points {np.median(np.isfinite(out['xyz'][:, :, 0]).sum(1)):.0f}; height spread inside {np.percentile(np.abs(h[k] - np.median(h[k])), 68):.3f} m", flush=True)
    for n in q.names:
        w = k & (lap == n)
        log(f"{n}: height {np.median(h[w]):.3f}, spread {np.percentile(np.abs(h[w] - np.median(h[w])), 68):.3f}, sideways {np.round(np.percentile(d[w], [1, 50, 99]), 2)}", flush=True)


class Piece(street_map.Road):
    """The patch's own reference line: open, places given by the first map's."""

    def __init__(self, path):
        z = np.load(path)
        line = z["line"]
        super().__init__(line, float(len(line)), z["up"], None, None)
        self.h[:2], self.h[-2:] = self.h[2], self.h[-3]
        self.axis, self.weak, self.total = z["axis"], z["weak"], float(z["length"])

    def project(self, p, hint=None, reach=60):
        s, d, h = super().project(p, hint, reach)
        return np.interp(s, np.arange(self.n), self.axis), d, h

    def heading(self, s):
        return np.interp(s, self.axis, self.h)


def tunnel(circuit):
    """The map of a badly lit stretch, from the session file's ``tunnel``: which laps, which metres to look at and which of them to solve."""
    f = circuit.facts["tunnel"]
    return Patch(circuit, f["laps"], circuit.work / "tunnel", tuple(map(float, f["pictures_m"])), tuple(map(float, f["solved_m"])))


def visits(circuit):
    """{car: [(in, out)]} of the pit lane, without the stays of a stopped race."""
    from .street_regimes import pits
    longest = circuit.facts.get("pit", {}).get("longest_s", 120)
    return {k: [x for x in p if x[1] - x[0] < longest] for k, p in pits(circuit.key).items()}


def pit(circuit, visits):
    """The pit lane's own map from the stops named in the session file (the lap is the one the car came in on), entry and exit placed in the first
    map. The metres there: from before the entry to so much after the line."""
    f, L, times = circuit.facts["pit"], street_map.Road.load(circuit.work / "road.npz").length, {}
    for n in f["laps"]:
        c, k = n[:3], int(n[3:])
        near = min(visits[c], key=lambda v: abs(circuit.place(c, v[0]) / circuit.length - k + .1))
        times[n] = (near[0] - 8, near[1] + 6)
    (a, b), (u, v) = f["pictures_m"], f["solved_m"]
    return Patch(circuit, f["laps"], circuit.work / "pit", (float(a), L + b), (float(u), L + v), times)


def run(q, log=print):
    extract(q, log)
    street_sfm.match(q, log)
    guide(q, log)
    street_sfm.solve(q, log)
    street_sfm.adjust(q, log, rounds=((20, 6, .6, 3., False), (10, 3, 1.0, 2., False), (5, 2, 1.5, 1., False), (4, 1.5, 2.0, 1., False)))
    build(q, log)


def track(circuit, patch, folder, windows, codes=None, step=10, log=print, visits=None):
    """Like ``street.run``, only for the pictures inside the patch, with evened-out contrast. Rows as there.
    ``visits`` = {car: [(from, to)]}: these times instead of a stretch of the lap."""
    import torch
    from . import view
    kinds, road = view.default(), Piece(patch / "road.npz")
    folder.mkdir(parents=True, exist_ok=True)
    pm, net, match = street.PictureMap(patch / "points.npz"), visual.Points(street.N), visual.Matcher(6)
    refs, pool = np.array([-6., -1., 4.]), ThreadPoolExecutor(6)
    jobs = [(c, a, b) for a, b in windows for c in codes or circuit.codes if a < circuit.end(c) and not (folder / f"{c}_{int(a):05d}.npz").exists()]

    def read(job):
        """All passes of one car through the patch: [(first frame, pictures, times, rough places)]."""
        c, a, b = job
        t = np.arange(a, min(b, circuit.end(c)), .02)
        if len(t) < 10:
            return job, []
        s = circuit.place(c, t) * road.total / circuit.length
        u, out = s % road.total, []
        k = (u > road.weak[0] - 60) & (u < road.weak[1] + 60)
        if visits is not None:
            k = np.zeros(len(t), bool)
            for x, y in visits.get(c, []):
                k |= (t > x - 6) & (t < y + 6)
        edge = np.flatnonzero(np.diff(np.r_[0, k.astype(int), 0]))
        for x, y in zip(edge[::2], edge[1::2]):
            y = min(y, x + 3000)                        # a car standing in the tunnel: one minute is enough
            first = int(np.ceil(circuit.frame(c, t[x]) / step)) * step
            g = np.array([p.copy() for p in visual.pictures(circuit.video / f"{c}.mp4", first, (y - x) // step, step)])
            if len(g):
                at = circuit.time(c, first + step * np.arange(len(g)))
                out.append((first, g, at, circuit.place(c, at) * road.total / circuit.length))
        return job, out
    start, done = time.time(), 0
    with ThreadPoolExecutor(4) as readers:
        ahead = [readers.submit(read, j) for j in jobs[:5]]             # few at a time: the pictures of a stretch need half a gigabyte
        for n in range(len(jobs)):
            job, passes = ahead.pop(0).result()
            if n + 5 < len(jobs):
                ahead.append(readers.submit(read, jobs[n + 5]))
            rows = []
            for first, g, at, s in passes:
                shift, lens = None, circuit.top.get(job[0], 0)
                for q in range(0, len(g), 12):
                    e = min(len(g), q + 12)
                    x, d, v = net(even(g[q:e]))
                    found = [None] * (e - q)
                    for add in ((shift, shift - 9, shift + 9) if shift is not None else (0., 12., -12., 24., -24., 36., -36., -46.)):
                        miss = [i for i in range(e - q) if found[i] is None]
                        if not miss:
                            break
                        ref = np.stack([pm.near(s[q:e][miss] + add + r) for r in refs], 1)
                        i, r = torch.tensor(np.repeat(miss, len(refs))).cuda(), torch.from_numpy(ref.ravel()).cuda()
                        m = match(x[i], d[i], v[i], pm.kp[r], pm.de[r], pm.sc[r])[0].cpu().numpy().reshape(len(miss), len(refs), -1)
                        xy = x.cpu().numpy()

                        def one(k):
                            A, B = [], []
                            for w in range(len(refs)):
                                o = np.flatnonzero(m[k, w] >= 0)
                                X = pm.xyz[ref[k, w]][m[k, w][o]]
                                good = np.isfinite(X[:, 0])
                                A.append(xy[miss[k]][o[good]] + .5)
                                B.append(X[good])
                            A, B = np.vstack(A), np.vstack(B)
                            z = street.solve_any(A, B, lens, (circuit.top.get(job[0], 0), 1, 2)) if len(A) >= 25 else None
                            return None if z is None else (*z[:2], len(np.unique(A[z[2]], axis=0)), len(A), z[3])
                        for k, z in zip(miss, pool.map(one, range(len(miss)))):
                            if z is not None and z[2] >= 25:
                                found[k] = z
                    off = []
                    for k, z in enumerate(found):
                        kind = -1 if z else street.VIEWS.index(kinds.kind(g[q + k].reshape(36, 20, 64, 20).mean((1, 3)))[0])
                        rows.append((at[q + k], first + step * (q + k), *(z[1] if z else [np.nan] * 3), *(z[0].ravel() if z else [np.nan] * 9), z[2] if z else 0, z[3] if z else 0, s[q + k], kind, z[4] if z else -1))
                        if z:
                            off.append((road.project(z[1][None])[0][0] - s[q + k] + road.total / 2) % road.total - road.total / 2)
                    if off:
                        lens = int(np.bincount([z[4] for z in found if z]).argmax())
                    if len(off) >= 3:
                        shift = float(np.median(off))
            A = np.array(rows, float).reshape(-1, 19)
            np.savez_compressed(folder / f"{job[0]}_{int(job[1]):05d}.npz", rows=A)
            done += len(A)
            log(f"{time.strftime('%H:%M:%S')} {job[0]} {job[1]:.0f}: {np.mean(A[:, 14] > 0) if len(A) else 0:.0%} of {len(A)} placed; {done / (time.time() - start):.0f} pictures/s", flush=True)
    (folder / "DONE").write_text(str(len(jobs)))


__all__ = ["Patch", "track", "pit", "tunnel", "visits", "Piece", "run", "even"]
