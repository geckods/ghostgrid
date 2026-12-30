"""The same map for the camera that looks back over the rear wing. Signs and houses look different from behind, so it needs laps of its own.
It is built in the first map's frame as far as speed and the road's line allow, then moved onto it by the walls both maps contain."""
from types import SimpleNamespace

import numpy as np

from . import street_map, street_patch, street_sfm, visual

LAPS = ("GAS12", "SAI36", "HAD20", "COL28", "GAS30", "ANT3")


class Rear(street_sfm.Laps):
    def __init__(self, circuit, laps, work, drift=None):
        """``drift`` = (places, metres): how far the first map's places run ahead of the driven distance."""
        super().__init__(circuit, laps, work)
        self.circuit, self.road = circuit, street_map.Road.load(circuit.work / "road.npz")
        self.L, self.back, self.horizon, self.pitch = self.road.length, True, 373.0, -.01
        self.c, self.thin, self.trust = SimpleNamespace(line=self.road.line), True, (4., 1.2, .3, 1.2)
        self.lens = {n: (905.0, 640.5, 359.7, -.25) if n[:3] in ("GAS", "COL") else (1090.0, 640.5, 359.7, -.12) for n in self.names}
        if drift is not None:
            self.offset = {n: drift for n in self.names}


def extract(q, log=print):
    todo = [n for n in q.names if not (q.work / f"{n}.f.npy").exists()]
    if not todo:
        return
    net = visual.Points(street_sfm.N, visual.rear_mask())
    for n in todo:
        c, k = n[:3], int(n[3:])
        a, b = q.circuit.lap(c, k)
        first, count = int(q.circuit.frame(c, a - 1.0)), int((b - a + 2.0) * 50)
        s = q.circuit.place(c, q.circuit.time(c, first + np.arange(count))) * q.L / q.circuit.length
        keep, last, gap = [], -1e9, 2.5 if n == q.names[0] else 5.0
        for i in range(count):
            if s[i] - last >= gap:
                keep.append(i)
                last = s[i]
        want, out, buf, got = set(keep), [], [], 0
        for i, g in enumerate(visual.pictures(q.circuit.video / f"{c}.mp4", first, count, 1, card=False)):
            if i in want:
                buf.append(g.copy())
                got += 1
            if len(buf) == 16 or (i == count - 1 and buf):
                out.append([v.cpu().numpy() for v in net(np.array(buf))])
                buf = []
        kp, de, sc = (np.concatenate([o[j] for o in out]) for j in range(3))
        keep = np.array(keep[:len(kp)])
        np.savez(q.work / f"{n}.npz", kp=kp.astype(np.float32), de=de, sc=sc, s=s[keep], frame=first + keep)
        np.save(q.work / f"{n}.s.npy", s[keep])
        np.save(q.work / f"{n}.f.npy", first + keep)
        log(f"{n}: {len(kp)} pictures", flush=True)


def shift(road, front, rear, step=10.0):
    """How far left the rear map must move at each place, from the walls of both maps (points 0.2 to 1.6 m above the road). Left and right
    wall are asked separately: (places, shift by the left wall, how clear, by the right wall, how clear)."""
    from scipy.ndimage import gaussian_filter1d
    L, edges = road.length, np.arange(-15, 15.01, .05)
    mid, grid, tries = (edges[1:] + edges[:-1]) / 2, np.arange(0, road.length, step), np.arange(-60, 61)

    def walls(P):
        P = P[road.tree.query(P[:, :2])[0] < 16]
        s, d, h = road.project(P)
        k = (h > .2) & (h < 1.6)
        s, d = s[k], d[k]
        return np.array([gaussian_filter1d(np.minimum(np.histogram(d[np.abs((s - a + L / 2) % L - L / 2) < .6 * step], edges)[0], 15).astype(float), 2) for a in grid])
    F, R, out = walls(front), walls(rear), []
    for i in range(len(grid)):
        j, row = np.arange(i - 2, i + 3) % len(grid), []
        for side in (1, -1):
            k = mid * side > .5
            f = F[j][:, k]
            c = [np.sum((r := np.roll(R[j], q, 1)[:, k]) * f) / np.sqrt(np.sum(r * r) * np.sum(f * f) + 1e-9) for q in tries]
            row += [tries[int(np.argmax(c))] * .05, max(c)]
        out.append(row)
    return np.column_stack([grid, np.array(out)])


def build(q, log=print):
    """``points.npz`` of the rear map in the first map's frame."""
    import pycolmap
    from scipy.ndimage import gaussian_filter1d
    rec, z = pycolmap.Reconstruction(str(q.work / "ba")), np.load(q.work / "init.npz")
    org, road, L = z["C"].mean(0), q.road, q.L
    P3 = {i: p.xyz + org for i, p in rec.points3D.items()}
    T = shift(road, np.load(q.circuit.work / "cloud.npz")["xyz"], np.array([p.xyz + org for p in rec.points3D.values() if p.track.length() >= 3]))
    w = np.column_stack([np.where(T[:, 2] > .55, T[:, 2], 0), np.where(T[:, 4] > .55, T[:, 4], 0)]) ** 2
    both = (w > 0).all(1)
    log(f"walls clear on both sides at {both.mean():.0%} of the lap; there left and right disagree by {np.median(np.abs(T[both, 1] - T[both, 3])):.2f} m (median)", flush=True)
    v, n = np.sum(w * T[:, [1, 3]], 1), w.sum(1)
    move = gaussian_filter1d(v, 1.5, mode="wrap") / np.maximum(gaussian_filter1d(n, 1.5, mode="wrap"), 1e-6)
    # a camera's height over the road is fixed: what all laps show too high or too low at a place is drift of the map
    C, name = zip(*((-(g := im.cam_from_world()).rotation.matrix().T @ g.translation + org, im.name.split("/")[0]) for im in rec.images.values() if im.has_pose))
    sc, _, hc = road.project(np.array(C))
    name = np.array(name)
    for n in q.names:
        hc[name == n] -= np.median(hc[name == n])
    lift, apart = np.zeros(len(T)), np.full(len(T), np.nan)
    for i, a in enumerate(T[:, 0]):
        near = np.abs((sc - a + L / 2) % L - L / 2) < 8
        m = [np.median(hc[near & (name == n)]) for n in q.names if (near & (name == n)).any()]
        lift[i] = -np.median(m) if m else np.nan
        apart[i] = np.median(np.abs(np.array(m) + lift[i])) if len(m) > 2 else np.nan
    good = np.isfinite(lift)
    lift = gaussian_filter1d(np.interp(T[:, 0], T[good, 0], lift[good], period=L), .7, mode="wrap")
    log(f"height drift removed: {np.median(np.abs(lift)):.2f} m (median), the laps agree on it to {np.nanmedian(apart):.3f} m", flush=True)
    np.savez(q.work / "shift.npz", raw=T, move=move, lift=lift)

    def moved(X):
        s, d, _ = road.project(X)
        h = road.heading(s)
        at = lambda v: np.interp(s, T[:, 0], v, period=L)  # noqa: E731
        return X + np.column_stack([-np.sin(h) * at(move), np.cos(h) * at(move), at(lift)])
    ids = sorted(P3)
    X = dict(zip(ids, moved(np.array([P3[i] for i in ids]))))
    F = {n: dict(np.load(q.work / f"{n}.npz")) for n in q.names}
    out = {k: [] for k in ("lap", "centre", "R", "xyz", "kp", "de", "sc")}
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        n, i = im.name.split("/")[0], int(im.name.split("/")[1].split("_")[0])
        g = im.cam_from_world()
        R, x = g.rotation.matrix(), np.full((1024, 3), np.nan)
        for k, p in enumerate(im.points2D):
            if k < 1024 and p.has_point3D():
                x[k] = X[p.point3D_id]
        for k, v in zip(out, (n, -R.T @ g.translation + org, R, x, *(F[n][j][i][:1024] for j in ("kp", "de", "sc")))):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    out["centre"] = moved(out["centre"])
    s, d, h = road.project(out["centre"])
    np.savez(q.work / "points.npz", s=s, d=d, length=L, **out)
    for n in q.names:
        k = out["lap"] == n
        log(f"{n}: height {np.median(h[k]):.3f}, spread {np.percentile(np.abs(h[k] - np.median(h[k])), 68):.3f}, sideways {np.round(np.percentile(d[k], [1, 50, 99]), 2)}", flush=True)
    log("lenses " + str([[round(float(v), 3) for v in c.params] for c in rec.cameras.values()]), flush=True)


def run(q, log=print):
    extract(q, log)
    street_sfm.match(q, log)
    street_patch.guide(q, log, off=8.0)
    street_sfm.solve(q, log)
    # a longer lens in a narrower street gives the same pictures when the camera looks along its own path, so the focal length stays fixed here
    # and is corrected afterwards by the distance between the walls, which the first map knows
    street_sfm.adjust(q, log, threads=9, rounds=((12, 4, 1.0, 3., False), (6, 3, 1.0, 1.5, "k"), (3, 2, 1.0, 1., "k")))


__all__ = ["Rear", "LAPS", "run", "shift", "build"]
