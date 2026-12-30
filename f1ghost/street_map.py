"""The 3-D picture map: put into metres and into the feed's frame, with a reference line, the road surface and the walls."""
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from .session import Session

STEP = 1.0                         # m between rows of the reference line
GROUND_CAMERA = 1.035              # m: height of the cameras over the road (Austria, 22 cars: 1.035 +- 0.01)


def sim3(a, b, w=None):
    """Scale, rotation, shift with b = s R a + t (least squares)."""
    w = np.ones(len(a)) if w is None else w
    w = w / w.sum()
    ma, mb = w @ a, w @ b
    A, B = a - ma, b - mb
    U, S, Vt = np.linalg.svd((B * w[:, None]).T @ A)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    s = np.trace(np.diag(S) @ D) / (w @ np.sum(A ** 2, 1))
    return s, R, mb - s * R @ ma


def feed_line(key, window=(40, 390)):
    """Centre line of the live laps with height: closed (n, 3) array every metre; ``window``: s of the race used (four or five laps are enough)."""
    ses = Session(key)
    from .pipeline import load_track
    tr = load_track(key)
    s, z = [], []
    for d in ses.drivers:
        t, x = ses.location(d["driver_number"])
        k = (t > window[0]) & (t < window[1]) & (np.abs(x).sum(1) > 1)
        if k.sum() > 50:
            q, off = tr.project(x[k][:, :2])
            ok = np.abs(off) < 12
            s.append(q[ok])
            z.append(x[k][ok, 2])
    s, z = np.concatenate(s), np.concatenate(z)
    grid = np.arange(0, tr.length, 1.0)
    b = np.array([np.median(z[np.abs((s - g + tr.length / 2) % tr.length - tr.length / 2) < 8]) for g in grid[::5]])
    zz = gaussian_filter1d(np.interp(grid, grid[::5], b, period=tr.length), 6, mode="wrap")
    return np.column_stack([tr.point_at(grid, np.zeros(len(grid))), zz]), tr


def align(centres, rough_s, line, length):
    """Similarity from the reconstruction to the feed frame: first by rough place, then to the nearest point of the line."""
    from scipy.spatial import cKDTree
    P = np.column_stack([np.interp(rough_s, np.arange(len(line)), line[:, k], period=length) for k in range(3)])
    w = np.ones(len(P))
    for _ in range(10):
        s, R, t = sim3(centres, P, w)
        e = np.linalg.norm(s * centres @ R.T + t - P, axis=1)
        w = 1 / (1 + (e / np.median(e)) ** 2)
    tree = cKDTree(line)
    for _ in range(40):
        Q = s * centres @ R.T + t
        j = tree.query(Q)[1]
        n = np.roll(line, -1, 0) - np.roll(line, 1, 0)
        n /= np.linalg.norm(n, axis=1)[:, None]
        T = Q - np.sum((Q - line[j]) * 1.0, 1)[:, None] * 0            # full nearest point
        T = line[j] + np.sum((Q - line[j]) * n[j], 1)[:, None] * n[j]
        e = np.linalg.norm(Q - T, axis=1)
        s, R, t = sim3(centres, T, 1 / (1 + (e / 1.5) ** 2))
    return s, R, t, e


class Road:
    """Reference line (path of the main map car), the road under it and the walls, all in metres."""

    def __init__(self, line, length, up, left, right):
        self.line, self.length, self.up = line, length, up             # line at 1 m steps, z on the road
        self.left, self.right = left, right
        d = np.roll(line, -2, 0) - np.roll(line, 2, 0)
        self.h = np.unwrap(np.arctan2(d[:, 1], d[:, 0]))
        self.n = len(line)
        self.arc = np.arange(self.n) * length / self.n
        from scipy.spatial import cKDTree
        self.tree = cKDTree(line[:, :2])

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(z["line"], float(z["length"]), z["up"], z["left"], z["right"])

    def project(self, p, hint=None, reach=60):
        """(s, d, height over the road) of points; ``hint`` = rough s keeps to the right piece where the track passes itself."""
        p = np.atleast_2d(p)
        if hint is None:
            i = self.tree.query(p[:, :2])[1]
        else:
            o = np.arange(-reach, reach + 1)
            c = (np.round(np.asarray(hint) / self.length * self.n).astype(int)[:, None] + o) % self.n
            i = c[np.arange(len(p)), np.argmin(np.sum((self.line[c][:, :, :2] - p[:, None, :2]) ** 2, 2), 1)]
        a, b = self.line[(i - 1) % self.n], self.line[(i + 1) % self.n]
        v = b[:, :2] - a[:, :2]
        ln = np.hypot(*v.T)
        u = np.sum((p[:, :2] - a[:, :2]) * v, 1) / ln ** 2
        d = (v[:, 0] * (p[:, 1] - a[:, 1]) - v[:, 1] * (p[:, 0] - a[:, 0])) / ln
        z = a[:, 2] + u * (b[:, 2] - a[:, 2])
        camber = self.up[i]
        return ((i - 1 + 2 * u) % self.n) * self.length / self.n, d, p[:, 2] - z - camber * d

    def heading(self, s):
        return np.interp(np.asarray(s) % self.length, self.arc, self.h, period=None)

    def wall(self, side, s):
        return np.interp(np.asarray(s) % self.length, self.arc, self.left if side > 0 else self.right, period=self.length)


def frame(work):
    """The line the pictures were solved against. ``road.npz`` is the same, unless the map was broken and its line has been made whole (``street_unfold``)."""
    broken = Path(work) / "road_broken.npz"
    return Road.load(broken if broken.exists() else Path(work) / "road.npz")


def write(path, **k):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **k)


__all__ = ["align", "feed_line", "Road", "sim3", "median_filter"]


def build(rec, features, length, out, main="HAM31", points=1024, feed=None):
    """From a pycolmap reconstruction and the feature files {lap: npz path} to ``points.npz`` (for ``street.py``) and ``road.npz``."""
    if feed is None:
        feed, tr = feed_line()
    line = feed
    names, C, Rw, S, lap, X, kp, de, sc = [], [], [], [], [], [], [], [], []
    feats = {n: np.load(p) for n, p in features.items()}
    feats = {n: {k: z[k] for k in z} for n, z in feats.items()}
    P3 = {i: p.xyz for i, p in rec.points3D.items()}
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        n, i = im.name.split("/")[0], int(im.name.split("/")[1].split("_")[0])
        if not 0 <= feats[n]["s"][i] - (int(n[3:]) - 1) * length <= length + (12 if n == main else 0):
            continue                                    # the second of lap before and after belongs to the other end of the map
        g = im.cam_from_world()
        R = g.rotation.matrix()
        C.append(-R.T @ g.translation)
        Rw.append(R)
        f = feats[n]
        S.append(f["s"][i] - (int(n[3:]) - 1) * length)
        lap.append(n)
        x = np.full((points, 3), np.nan)
        for k, p in enumerate(im.points2D):
            if k < points and p.has_point3D():
                x[k] = P3[p.point3D_id]
        X.append(x)
        kp.append(f["kp"][i][:points])
        de.append(f["de"][i][:points])
        sc.append(f["sc"][i][:points])
    C, Rw, S, lap, X = np.array(C), np.array(Rw), np.array(S), np.array(lap), np.array(X)
    s, R, t, e = align(C, S, line, length)
    C, X = s * C @ R.T + t, s * X @ R.T + t
    Rw = Rw @ R.T                                       # world to camera in the new frame
    # reference line: the path of the main car, closed, every metre, on the road
    k = np.flatnonzero(lap == main)
    k = k[np.argsort(S[k])]
    k = k[(S[k] > -5) & (S[k] < length + 5)]
    p = C[k]
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    start = np.interp(0, S[k], d)
    # close it: the point one lap later is the one nearest to the start
    a = np.array([np.interp(start, d, p[:, q]) for q in range(3)])
    late = np.flatnonzero(d > d[-1] - 80)
    end = d[late[np.argmin(np.linalg.norm(p[late] - a, axis=1))]]
    fine = np.linspace(start, end, 40 * int(end - start))
    q = np.column_stack([np.interp(fine, d, p[:, j]) for j in range(3)])
    end = fine[-800:][np.argmin(np.linalg.norm(q[-800:] - a, axis=1))]
    lapm = end - start
    n = int(round(lapm))
    g = start + np.arange(n) * lapm / n
    L3 = np.column_stack([gaussian_filter1d(np.interp(g, d, p[:, j]), 2.0, mode="wrap") for j in range(3)])
    up = np.zeros(n)
    road = Road(L3 - [0, 0, GROUND_CAMERA], lapm, up, np.full(n, 9.), np.full(n, -9.))
    # camber from the cameras' own sideways axis against the horizontal (cars stand square on the road): slope to the left
    sm, dm, _ = road.project(C)
    lf = -Rw[:, 0]                                      # left of the picture in the world
    slope = lf[:, 2] / np.hypot(lf[:, 0], lf[:, 1])
    o = np.argsort(sm)
    b = np.array([np.median(slope[o][np.abs((sm[o] - x + lapm / 2) % lapm - lapm / 2) < 6]) if (np.abs((sm[o] - x + lapm / 2) % lapm - lapm / 2) < 6).any() else np.nan for x in road.arc])
    b = np.interp(np.arange(n), np.flatnonzero(np.isfinite(b)), b[np.isfinite(b)])
    road.up = gaussian_filter1d(b - np.median(b) * 0, 4, mode="wrap")
    write(out / "points.npz", s=sm, d=dm, lap=lap, centre=C, R=Rw, xyz=X, kp=np.array(kp), de=np.array(de), sc=np.array(sc), length=lapm)
    write(out / "road.npz", line=road.line, length=lapm, up=road.up, left=road.left, right=road.right)
    al = np.array([p.xyz for p in rec.points3D.values() if p.track.length() >= 4])
    np.savez(out / "cloud.npz", xyz=s * al @ R.T + t)
    return dict(scale=s, lap_m=lapm, feed_lap_m=length, misfit_median=float(np.median(e)), misfit_95=float(np.percentile(e, 95)), pictures=len(C), with_3d=float(np.median(np.isfinite(X[:, :, 0]).sum(1))))
