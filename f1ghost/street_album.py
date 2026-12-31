"""The second look of a camera that looks back. Pictures placed by the drawing of road and walls (``street_drawn.py``) become an album: every point of such a picture has a
place on the road or on a wall. The other pictures of cameras that look back show the same place on another lap from almost the same spot, so they are recognised far
more often than the drawing is. Only pictures placed by the drawing are in the album: no place rests on another that was itself taken from the album."""
import subprocess
from binascii import crc32
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .street_drawn import H, TOP, W, WIDE, follow, solve

LEAST = 40                                        # points a picture needs to enter the album
PAIRS = 4                                         # pages of the album per picture


def points(path, frames, step, finder, name=None, part=40, workers=6):
    """The points (place, description, score) of the pictures ``frames`` (every ``step``-th), read on the processor and kept in the file ``name``."""
    if name is not None and name.exists():
        z = np.load(name)
        if len(z["frames"]) == len(frames) and (z["frames"] == frames).all():
            return z["xy"], z["des"], z["score"]

    def read(x):
        cmd = ["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{(frames[x] + .5) / 50:.4f}", "-i", str(path), "-frames:v", str(len(frames[x:x + part])),
               "-vf", f"select='not(mod(n,{step}))',crop={W}:{H}:0:{TOP},format=gray", "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
        b = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout
        return np.frombuffer(b[:len(b) // (W * H) * W * H], np.uint8).reshape(-1, H, W)
    xy, des, score = np.zeros((len(frames), finder.points.n, 2), np.uint16), np.zeros((len(frames), finder.points.n, 256), np.float16), np.zeros((len(frames), finder.points.n), np.float16)
    with ThreadPoolExecutor(workers) as pool:
        starts = list(range(0, len(frames), part))
        for n in range(0, len(starts), 2 * workers):                              # not more in memory than this
            for x, P in zip(starts[n:n + 2 * workers], pool.map(read, starts[n:n + 2 * workers])):
                if len(P):
                    a, b, c = finder.look(P)
                    xy[x:x + len(P)], des[x:x + len(P)], score[x:x + len(P)] = a.cpu().numpy(), b.cpu().numpy(), c.cpu().numpy()
    if name is not None:
        name.parent.mkdir(parents=True, exist_ok=True)
        np.savez(name, frames=frames, xy=xy, des=des, score=score)
    return xy, des, score


def cards(seen, which):
    import torch
    return torch.from_numpy(seen[0][which].astype(np.float32)).cuda(), torch.from_numpy(seen[1][which]).cuda(), torch.from_numpy(seen[2][which].astype(np.float32)).cuda()


class Album:
    def __init__(self, ground):
        self.G, self.pages, self.at = ground, [], []

    def add(self, finder, code, seen, rows):
        """Pages from placed ``rows`` and the points ``seen`` in their pictures."""
        import torch
        G = self.G
        s, d, _ = G.road.project(rows[:, 2:5])
        nose = -rows[:, 5:14].reshape(-1, 3, 3)[:, 2]
        yaw = (np.arctan2(nose[:, 1], nose[:, 0]) - G.road.heading(s) + np.pi) % (2 * np.pi) - np.pi
        for x in range(0, len(rows), 16):
            xy, des, score = cards(seen, slice(x, x + 16))
            for i, r in enumerate(rows[x:x + 16]):
                _, S, Q = finder.draw(np.array([s[x + i], 0, 0, 0, 0, 1.1]), (r[5:14].reshape(3, 3), r[2:5]))
                u, v = xy[i, :, 0].long(), xy[i, :, 1].long()
                a, c = S[v, u], Q[v, u]
                k = torch.isfinite(a) & torch.isfinite(c) & (c > -.5) & (c < G.k.shape[1] - .5) & (score[i] > 0)
                a, c = torch.nan_to_num(a), torch.nan_to_num(c).clamp(0, G.k.shape[1] - 1)
                k &= G.k[torch.floor(a).long() % G.n, torch.round(c).long()] > 0
                X, wall, good = finder.draw.exact(xy[i], a, c, r[5:14].reshape(3, 3), r[2:5])
                k &= good
                self.pages.append((xy[i].cpu(), des[i].cpu(), torch.where(k, score[i], 0 * score[i]).cpu(), k.cpu().numpy(), X.cpu().numpy(), wall.cpu().numpy()))
                self.at.append((s[x + i], d[x + i], yaw[x + i], r[14], r[0], crc32(code.encode())))

    def choose(self, s, d, t, code, reach=40.0, own=6.0):
        """Pages for one picture: near along the road, then across, many points; no lap twice; not from the same few seconds of the same car."""
        A = self.table
        L = self.G.road.length
        ds = (A[:, 0] - s + L / 2) % L - L / 2
        cost = np.abs(ds) / 4 + np.abs(A[:, 1] - d) / 2 - np.minimum(A[:, 3], 150) / 75
        same = (A[:, 5] == crc32(code.encode())) & (np.abs(A[:, 4] - t) < own)
        k = np.flatnonzero((np.abs(ds) < reach) & ~same)
        out, laps = [], set()
        for i in k[np.argsort(cost[k])]:
            lap = (A[i, 5], int(A[i, 4] // 30))
            if lap not in laps:
                laps.add(lap)
                out.append(i)
            if len(out) == PAIRS:
                break
        return out

    def ready(self):
        self.table = np.array(self.at, float).reshape(-1, 6)
        return self


def place(album, finder, code, t, s, d, seen, m, batch=24, pairs=None):
    """Poses of pictures (their points ``seen``) near the places ``s``, ``d``; ``m`` = the camera's (tilt, roll, height) on this car. As ``Finder``."""
    import torch
    G, jobs = album.G, [(i, p) for i in range(len(t)) for p in album.choose(s[i], d[i], t[i], code)]
    found = [[] for _ in t]
    for x in range(0, len(jobs), batch):
        J = jobs[x:x + batch]
        i = [j for j, _ in J]
        a, da, sa = (v[i] for v in seen)
        b, db, sb = (torch.stack([album.pages[p][q] for _, p in J]).cuda() for q in range(3))
        M, _ = finder.match(a, da, sa, b, db, sb)
        M, a = M.cpu().numpy(), a.cpu().numpy()
        for n, (j, p) in enumerate(J):
            k = np.flatnonzero(M[n] >= 0)
            k = k[album.pages[p][3][M[n][k]]]
            if len(k) >= 8:
                found[j].append((p, a[n][k].astype(float), album.pages[p][4][M[n][k]], album.pages[p][5][M[n][k]]))
    out = []
    # the pose is sought from every page's own place, with the attitude this car's camera has there; the start most points agree with wins
    who = [(i, v[0]) for i, f in enumerate(found) for v in f]
    if not who:
        return [None] * len(t)
    q = np.array([[*album.table[p, :3], *m[:3]] for _, p in who], float)
    R, C = G.pose(torch.from_numpy(q).cuda())
    R, C, at = R.double().cpu().numpy(), C.double().cpu().numpy() + G.origin, 0
    for f in found:
        n0, at = at, at + len(f)
        if sum(len(v[1]) for v in f) < 20:
            out.append(None)
            continue
        xy, X, wall, page = np.concatenate([v[1] for v in f]), np.concatenate([v[2] for v in f]), np.concatenate([v[3] for v in f]), np.concatenate([np.full(len(v[1]), n) for n, v in enumerate(f)])
        best = None
        for n in range(len(f)):
            al = G.along[int(q[n0 + n, 0] / G.step) % G.n].cpu().numpy().astype(float)
            r = solve(xy, X, wall, finder.lens, R[n0 + n], C[n0 + n], np.array([al[0], al[1], 0]), finder.hold, rounds=WIDE)
            if best is None or r[2].sum() > best[0][2].sum():
                best = r, q[n0 + n, 2]
            if r[2].mean() > .7:
                break
        (Rn, Cn, good, dx, sure), yaw = best
        out.append((Rn, Cn, good, len(xy), dx + np.array([0, 0, yaw, 0, 0, 0]), sure, wall, len(np.unique(page[good])) if good.any() else 0))
    return out


def stretch(circuit, code, f, rows, seen, m, album, finder, near, usual, chunk=150):
    """All pictures ``f`` of a stretch (``rows`` from ``street_drawn.stretch``; ``seen`` their points) from the album; the rows have the same columns, 17 = pages that
    agree, 18 to 20 against the page the pose began from."""
    road, L = album.G.road, album.G.length
    old = rows[rows[:, 14] >= 25]
    off = np.zeros(0)
    if len(old):
        so, _, _ = road.project(old[:, 2:5])
        off = (so - near(code, old[:, 0]) + L / 2) % L - L / 2
    t = circuit.time(code, f)
    t = t + circuit.late(code, t)
    s0, res = near(code, t), [None] * len(f)
    guess = np.interp(t, old[:, 0], off) if len(old) else 0 * t

    def told(i):
        s, d, _ = road.project(res[i][1][None])
        return i, (s[0] - s0[i] + L / 2) % L - L / 2, d[0], res[i][2].sum()

    def run(which):
        for x in range(0, len(which), chunk):
            w = which[x:x + chunk]
            for i, r in zip(w, place(album, finder, code, t[w], (s0 + guess)[w], usual((s0 + guess)[w]), cards(seen, w), m)):
                if r is not None and r[2].sum() >= 25 and r[2].mean() > .4:
                    res[i] = r
        keep = [told(i) for i in range(len(f)) if res[i] is not None]
        return [keep[i] for i in follow(t, s0, keep)]
    way = run(np.arange(len(f)))
    if len(way) > 1:                                                              # the rest once more, from where the neighbours say
        k = np.array(way)
        guess = np.interp(np.arange(len(f)), k[:, 0], k[:, 1])
        way = run(np.setdiff1d(np.arange(len(f)), k[:, 0].astype(int)))
    on, out = {int(k[0]) for k in way}, []
    for i in range(len(f)):
        x = res[i]
        out.append(np.r_[t[i], f[i], x[1], x[0].ravel(), x[2].sum(), x[3], s0[i], x[7], x[4], x[5][:3]] if i in on else
                   np.r_[t[i], f[i], np.full(12, np.nan), 0, 0 if x is None else x[3], s0[i], np.zeros(10)])
    return np.array(out)
