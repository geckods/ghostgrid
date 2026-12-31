"""A picture map for the cameras that look back, held in the first map's frame. An earlier one (``street_rear.py``) was made from backward pictures alone and bent: 3 to 8 m
along the road. Here every picture begins with the height and attitude its car has at that place (from the forward cameras), and those pictures that the drawing of road
and walls placed (``street_drawn.py``, ``street_album.py``) hold the map where it belongs. Where the first map is broken (Baku) no two pictures from different pieces
are compared: each piece is a map of its own."""
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from . import street_flat, street_map, street_patch, street_sfm, street_unfold, visual

USUAL_MOUNT = (.005, .005, 1.10)                  # tilt, roll, height of the camera where nothing is known about it
ROWS = 624                                        # of a 1280 x 720 picture; below is the car itself
N = 1400


class BackMap(street_sfm.Laps):
    def __init__(self, circuit, laps, work):
        super().__init__(circuit, laps, work)
        self.circuit, self.road = circuit, street_map.frame(circuit.work)
        self.L, self.back, self.horizon, self.pitch, self.known, self.seen = self.road.length, True, 373.0, -.01, True, (ROWS, visual.W)
        self.c, self.thin, self.trust = SimpleNamespace(line=self.road.line), True, (2.5, 1.0, .06, 2.5)
        self.lens = {n: street_flat.lens_of(circuit.name, n[:3]) for n in self.names}
        whole = street_unfold.load(circuit.work)
        if whole is not None:
            cut = np.flatnonzero(np.diff(np.r_[0, whole.joint.astype(int)]) == 1) * whole.old / len(whole.joint)
            self.piece = lambda s: np.searchsorted(cut, np.asarray(s, float) % whole.old) % len(cut)


def net(lens):
    return visual.Points(N, street_flat.covered(lens), rows=ROWS)


def extract(q, near, sure, log=print):
    """A picture every 2.5 m of the first lap, every 5 m of the others, and all those with a firm place (``sure``: {car: frames})."""
    nets = {}
    for n in q.names:
        if (q.work / f"{n}.f.npy").exists():
            continue
        c, k, lens = n[:3], int(n[3:]), q.lens[n]
        a, b = q.circuit.lap(c, k)
        first, count = int(q.circuit.frame(c, a - 1.0)), int((b - a + 2.0) * q.circuit.fps)
        t = q.circuit.time(c, first + np.arange(count))
        s = near(c, t + q.circuit.late(c, t))
        keep, last, gap = [], -1e9, 2.5 if n == q.names[0] else 5.0
        mine = set((np.asarray(sure.get(c, []), int) - first).tolist())
        for i in range(count):
            if s[i] - last >= gap or i in mine:
                keep.append(i)
                last = s[i] if s[i] - last >= gap else last
        want, out, buf = set(keep), [], []
        nets.setdefault(lens, net(lens) if lens not in nets else None)
        for i, g in enumerate(visual.pictures(q.circuit.video / f"{c}.mp4", first, count, 1, card=False)):
            if i in want:
                buf.append(g.copy())
            if len(buf) == 8 or (i == count - 1 and buf):
                out.append([v.cpu().numpy() for v in nets[lens](np.array(buf))])
                buf = []
        kp, de, sc = (np.concatenate([o[j] for o in out]) for j in range(3))
        keep = np.array(keep[:len(kp)])
        np.savez(q.work / f"{n}.npz", kp=kp.astype(np.float32), de=de, sc=sc, s=s[keep], frame=first + keep)
        np.save(q.work / f"{n}.s.npy", s[keep])
        np.save(q.work / f"{n}.f.npy", first + keep)
        log(f"{n}: {len(kp)} pictures", flush=True)


def begin(q, ground, usual, mounts, placed, log=print):
    """``start`` and ``near`` of every picture. ``mounts`` {car: (tilt, roll, height)}, ``placed`` {car: rows of placed pictures}."""
    import torch
    S, firm = q.rough(), 0
    for n in q.names:
        names = [x for x in S if x.startswith(n + "/")]
        s = np.array([S[x] for x in names])
        frames = np.array([int(x.rsplit("_", 1)[1]) for x in names])
        rows = placed.get(n[:3], np.zeros((0, 27)))
        at = {int(f): r for f, r in zip(rows[:, 1], rows)}
        near = rows[(rows[:, 1] > frames[0] - 500) & (rows[:, 1] < frames[-1] + 500)]
        if len(near) > 3:                               # the rough place is off by the same few metres for some seconds
            sp = q.road.project(near[:, 2:5])[0]
            sr = np.interp(near[:, 1], frames, np.unwrap(s, period=q.L))
            s = s + np.interp(frames, near[:, 1], np.clip((sp - sr + q.L / 2) % q.L - q.L / 2, -8, 8))
        m = mounts.get(n[:3], USUAL_MOUNT)
        p = np.column_stack([s % q.L, usual(s), 0 * s, *(np.full(len(s), v) for v in m[:3])])
        R, C = ground.pose(torch.from_numpy(p).cuda())
        R, C = R.double().cpu().numpy(), C.double().cpu().numpy() + ground.origin
        for i, x in enumerate(names):
            r = at.get(int(frames[i]))
            if r is None:                               # between two placed pictures at most .3 s apart
                j = int(np.searchsorted(rows[:, 1], frames[i])) if len(rows) else 0
                if 0 < j < len(rows) and rows[j, 1] - rows[j - 1, 1] <= 15:
                    a, b = rows[j - 1], rows[j]
                    w = (frames[i] - a[1]) / (b[1] - a[1])
                    r = a.copy()
                    r[2:5] = a[2:5] * (1 - w) + b[2:5] * w
                    r[5:14] = Slerp([0, 1], Rotation.from_matrix([a[5:14].reshape(3, 3), b[5:14].reshape(3, 3)]))(w).as_matrix().ravel()
            if r is None:
                q.start[x], q.near[x] = (R[i], C[i]), q.trust[:3]
            else:
                q.start[x], q.near[x] = (r[5:14].reshape(3, 3), r[2:5]), (.4, .2, .05)
                firm += 1
    log(f"{len(q.start)} pictures, {firm} with a firm place", flush=True)


def build(q, log=print):
    """``pages.npz``: every picture of the map with its points' places."""
    import pycolmap
    rec, z = pycolmap.Reconstruction(str(q.work / "ba")), np.load(q.work / "init.npz")
    org, out = z["C"].mean(0), {k: [] for k in ("name", "R", "C", "xyz", "kp", "de", "sc")}
    P3 = {i: p.xyz + org for i, p in rec.points3D.items() if p.track.length() >= 3}
    F = {n: dict(np.load(q.work / f"{n}.npz")) for n in q.names}
    for im in sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name):
        n, i = im.name.split("/")[0], int(im.name.split("/")[1].split("_")[0])
        g = im.cam_from_world()
        R, x = g.rotation.matrix(), np.full((N, 3), np.nan)
        for k, p in enumerate(im.points2D):
            if k < N and p.has_point3D() and p.point3D_id in P3:
                x[k] = P3[p.point3D_id]
        if np.isfinite(x[:, 0]).sum() < 40:
            continue
        for k, v in zip(out, (im.name, R, -R.T @ g.translation + org, x, *(F[n][j][i][:N] for j in ("kp", "de", "sc")))):
            out[k].append(v)
    out = {k: np.array(v) for k, v in out.items()}
    s, d, h = q.road.project(out["C"])
    nose = -out["R"][:, 2]
    yaw = (np.arctan2(nose[:, 1], nose[:, 0]) - q.road.heading(s) + np.pi) % (2 * np.pi) - np.pi
    np.savez(q.work / "pages.npz", s=s, d=d, yaw=yaw, h=h, **out)
    lap = np.array([x.split("/")[0] for x in out["name"]])
    for n in q.names:
        k = lap == n
        log(f"{n}: {k.sum()} pictures, height {np.median(h[k]):.3f}, spread {np.percentile(np.abs(h[k] - np.median(h[k])), 68):.3f}, sideways {np.round(np.percentile(d[k], [1, 50, 99]), 2)}, points {np.median(np.isfinite(out['xyz'][k][:, :, 0]).sum(1)):.0f}", flush=True)


ROUNDS = ((30, 5, 1.5, 4., False), (15, 4, 1.0, 2., False), (8, 3, 1.0, 1.5, False), (4, 2, 1.0, 1., False))


def run(q, log=print):
    street_sfm.match(q, log)
    street_patch.guide(q, log, off=8.0)
    street_sfm.solve(q, log)
    street_sfm.adjust(q, log, threads=11, rounds=ROUNDS)
    build(q, log)


class Eye:
    """Stands in for ``street_drawn.Finder`` in ``street_album.matches``: points of 1280 x 720 pictures, given back as pixels of the full-size strip."""

    def __init__(self, lens):
        self.lens, self.points, self.match = lens, net(lens), visual.Matcher(size=(ROWS, visual.W))

    @staticmethod
    def strip(xy):
        from .street_drawn import K, TOP
        return (np.asarray(xy, np.float32) + .5) * K - [.5, TOP + .5]

    def look(self, pictures, few=8):
        import torch
        v = [self.points(pictures[x:x + few]) for x in range(0, len(pictures), few)]
        return tuple(torch.cat(a) for a in zip(*v))


def album(q, ground):
    """The map as an album (``street_album.Album``)."""
    import torch

    from . import street_album
    z = np.load(q.work / "pages.npz")
    A = street_album.Album(ground)
    for i, name in enumerate(z["name"]):
        good = np.isfinite(z["xyz"][i][:, 0]) & (z["sc"][i] > 0)
        code, frame = str(name)[:3], int(str(name).rsplit("_", 1)[1])
        A.pages.append((torch.from_numpy(z["kp"][i]), torch.from_numpy(z["de"][i]).half(), torch.from_numpy(np.where(good, z["sc"][i], 0).astype(np.float32)), good, np.nan_to_num(z["xyz"][i]), np.ones(N, bool)))
        A.at.append((z["s"][i], z["d"][i], z["yaw"][i], good.sum(), float(q.circuit.time(code, frame)), street_album.crc32(code.encode())))
    return A.ready()
