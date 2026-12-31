"""The second look of a camera that looks back. Pictures placed by the drawing of road and walls (``street_drawn.py``) become an album: every point of such a picture has a
place on the road or on a wall. The other pictures of cameras that look back show the same place on another lap from almost the same spot, so they are recognised far
more often than the drawing is. Only pictures placed by the drawing are in the album: no place rests on another that was itself taken from the album."""
import subprocess
from binascii import crc32
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .street_drawn import H, HOLD, TOP, W, WIDE, follow, solve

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
        part_ = name.with_name("." + name.name)
        np.savez(part_, frames=frames, xy=xy, des=des, score=score)
        part_.rename(name)                                                      # whole or not at all: others wait for it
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

    def save(self, name):
        import torch
        np.savez(name, table=self.table, **{f"p{i}": (torch.stack([p[i] for p in self.pages]).numpy() if i < 3 else np.stack([p[i] for p in self.pages])) for i in range(6)})

    def load(self, name):
        import torch
        z = np.load(name)
        self.at, v = list(z["table"]), [z[f"p{i}"] for i in range(6)]
        self.pages = [(*(torch.from_numpy(v[i][n]) for i in range(3)), *(v[i][n] for i in range(3, 6))) for n in range(len(self.at))]
        return self.ready()


def matches(album, finder, code, t, s, d, seen, m, batch=24):
    """The card's part: what the pictures (their points ``seen``) near the places ``s``, ``d`` have in common with the album. ``m`` = the camera's (tilt, roll, height) on
    this car. Per pair of picture and page: number of the picture, page, the pose to begin from (page's place, this camera's attitude there), points."""
    import torch
    G, jobs, out = album.G, [(i, p) for i in range(len(t)) for p in album.choose(s[i], d[i], t[i], code)], []
    for x in range(0, len(jobs), batch):
        J = jobs[x:x + batch]
        i = [j for j, _ in J]
        b, db, sb = (torch.stack([album.pages[p][q] for _, p in J]).cuda() for q in range(3))
        a, da, sa = cards(seen, i)
        M = finder.match(a, da, sa, b, db, sb)[0].cpu().numpy()
        for n, (j, p) in enumerate(J):
            k = np.flatnonzero(M[n] >= 0)
            k = k[album.pages[p][3][M[n][k]]]
            if len(k) >= 8:
                out.append((j, p, seen[0][j][k].astype(np.float32), album.pages[p][4][M[n][k]], album.pages[p][5][M[n][k]]))
    if not out:
        return None
    q = np.array([[*album.table[v[1], :3], *m[:3]] for v in out], float)
    R, C = G.pose(torch.from_numpy(q).cuda())
    return dict(picture=np.array([v[0] for v in out]), page=np.array([v[1] for v in out]), start=q, R=R.double().cpu().numpy(), C=C.double().cpu().numpy() + G.origin,
                along=G.along[torch.from_numpy((q[:, 0] / G.step).astype(int) % G.n).cuda()].cpu().numpy().astype(float) * [1, 1, 0], n=np.array([len(v[2]) for v in out]),
                xy=np.concatenate([v[2] for v in out]), X=np.concatenate([v[3] for v in out]), wall=np.concatenate([v[4] for v in out]))


def _pose(job):
    """One picture from its pages: the start most points agree with wins."""
    xy, X, wall, page, R, C, along, yaw, lens, hold = job
    best = None
    for n in range(len(R)):
        r = solve(xy, X, wall, lens, R[n], C[n], along[n], hold, rounds=WIDE)
        if best is None or r[2].sum() > best[0][2].sum():
            best = r, yaw[n]
        if r[2].mean() > .7:
            break
    (Rn, Cn, good, dx, sure), y = best
    return Rn, Cn, good.sum(), len(xy), dx + np.array([0, 0, y, 0, 0, 0]), sure, len(np.unique(page[good])), (good & wall).sum()


def poses(z, lens, pool, hold=HOLD):
    """The processor's part: {number of the picture: pose} from what ``matches`` kept."""
    e = np.r_[0, np.cumsum(z["n"])]
    first = np.flatnonzero(np.r_[True, np.diff(z["picture"]) != 0])
    jobs, who = [], []
    for a, b in zip(first, np.r_[first[1:], len(z["picture"])]):
        w = slice(e[a], e[b])
        if e[b] - e[a] >= 25:
            jobs.append((z["xy"][w].astype(float), z["X"][w], z["wall"][w], np.repeat(np.arange(b - a), z["n"][a:b]), z["R"][a:b], z["C"][a:b], z["along"][a:b], z["start"][a:b, 2], lens, hold))
            who.append(int(z["picture"][a]))
    return dict(zip(who, pool.map(_pose, jobs, chunksize=8)))


def rough(circuit, code, f, rows, near, road):
    """(times, rough place, off along) of the pictures ``f``, from those the drawing placed."""
    L, old, off = road.length, rows[rows[:, 14] >= 40], np.zeros(0)
    if len(old):
        off = (road.project(old[:, 2:5])[0] - near(code, old[:, 0]) + L / 2) % L - L / 2
    t = circuit.time(code, f)
    t = t + circuit.late(code, t)
    return t, near(code, t), np.interp(t, old[:, 0], off) if len(old) else 0 * t


def way(t, f, s0, res, road, least=25, share=.4):
    """Rows as in ``street_drawn.stretch`` (17 = pages that agree) of the poses ``res`` that lie on one way."""
    L = road.length

    def told(i):
        s, d, _ = road.project(res[i][1][None])
        return i, (s[0] - s0[i] + L / 2) % L - L / 2, d[0], res[i][2]
    keep = [told(i) for i in sorted(res) if res[i][2] >= least and res[i][2] > share * res[i][3]]
    on, out = {int(keep[i][0]) for i in follow(t, s0, keep)}, []
    for i in range(len(f)):
        x = res.get(i)
        out.append(np.r_[t[i], f[i], x[1], x[0].ravel(), x[2], x[3], s0[i], x[6], x[4], x[5][:3]] if i in on else
                   np.r_[t[i], f[i], np.full(12, np.nan), 0, 0 if x is None else x[3], s0[i], np.zeros(10)])
    return np.array(out)
