"""What the methods for cameras that look back share: the road from above as a grid with its walls (``Ground``), poses on it, the way such a camera usually points,
a rough place from the timing data. (Comparing the road in the picture, laid flat, with the road from above was tried first as the whole method and given up: in Baku
the asphalt shows nothing to hold on to.)"""
from functools import lru_cache

import numpy as np

from . import visual
from .circuits import Circuit
from .street_map import frame
from .surface import CELL, HALF

FINE = 2                                          # surface cells taken together: 0.1 m
STEP = CELL * FINE
NEAR, FAR = 3.0, 32.0                             # m behind the camera that are compared
CLEAR = .2                                        # how clear a wall must be to be used
PLAIN = 40.0                                      # brightness squared: what varies less than this is asphalt and says little
WALLS = 2.5                                       # weight of the walls' faces against the road
KEYS = ("s", "d", "yaw", "tilt", "roll", "high")


def _box(x, n):
    import torch.nn.functional as f
    return f.avg_pool2d(x, n, 1, (n[0] // 2, n[1] // 2), count_include_pad=True)


def level(g, fine=1, wall=0):
    """Brightness against its surroundings, in units of how much it varies there; (values, 1 where known). ``g``: (n, along, across), nan where unknown; of the
    ``wall`` first and last columns every one is levelled by itself, along the wall only."""
    import torch
    k = torch.isfinite(g).float()[:, None]
    v = torch.nan_to_num(g)[:, None]
    small, large = ((21, 11), (41, 41)) if fine == 1 else ((11, 5), (21, 21))
    a = (v - _box(v, small) / _box(k, small).clamp(min=1e-3)) * k
    if wall:
        for c in (slice(None, wall), slice(-wall, None)):
            q = (small[0], 1)
            a[..., c] = ((v[..., c] - _box(v[..., c], q) / _box(k[..., c], q).clamp(min=.05)) * k[..., c]).clamp(-60, 60)
    a = (a / (_box(a * a, large) / _box(k, large).clamp(min=.05) + PLAIN).sqrt()).clamp(-3, 3)
    if wall:                                              # few cells, but only they (and dashes) tell the place along the road
        a[..., :wall] *= WALLS
        a[..., -wall:] *= WALLS
    return a[:, 0], k[:, 0]


def attitude(circuit, road, cell=2.0):
    """How the cars stand on the road at every place, as the cameras that look forward measured it: (places, climb of the nose, climb of the left side), both per
    metre and against each camera's own mounting. The road's slope alone is not enough: 0.01 rad moves what is seen at 20 m by 4 m."""
    from scipy.ndimage import gaussian_filter1d
    from .street_export import load
    S, N, U = [], [], []
    slope = np.gradient(np.r_[road.line[-20:, 2], road.line[:, 2], road.line[:20, 2]], road.length / road.n)
    slope = gaussian_filter1d(slope, 3)[20:-20]
    for c in circuit.codes:
        r = load(circuit.work.parent / "pose", c)
        if r is None:
            continue
        r = r[(r[:, 14] >= 60) & (r[:, 18] == 0)]
        if len(r) < 300:
            continue
        s, d, _ = road.project(r[:, 2:5])
        f, right = r[:, 5:14].reshape(-1, 3, 3)[:, 2], r[:, 5:14].reshape(-1, 3, 3)[:, 0]
        k = (np.abs(d) < 8) & (np.abs(f[:, 2]) < .7)
        s, f, right = s[k], f[k], right[k]
        i = np.minimum((s / road.length * road.n).astype(int), road.n - 1)
        nose, lean = np.arctan2(f[:, 2], np.hypot(f[:, 0], f[:, 1])), -right[:, 2] / np.hypot(right[:, 0], right[:, 1])
        S.append(s)
        N.append(nose - np.median(nose - np.arctan(slope[i])))
        U.append(lean - np.median(lean - road.up[i]))
    s, v = np.concatenate(S), np.column_stack([np.concatenate(N), np.concatenate(U)])
    n = int(road.length / cell)
    i = np.minimum((s / road.length * n).astype(int), n - 1)
    o = np.argsort(i, kind="stable")
    e = np.searchsorted(i[o], np.arange(n + 1))
    out = np.array([np.median(v[o[a:b]], 0) if b - a >= 5 else (np.nan, np.nan) for a, b in zip(e, e[1:])])
    at = (np.arange(n) + .5) * road.length / n
    k = np.isfinite(out[:, 0])
    return at, *(np.interp(at, at[k], out[k, q], period=road.length) for q in range(2))


class Ground:
    """The road from above, with the 3-D place of every cell, in the frame the pictures were solved in. ``fine`` = 1: 0.1 m, 2: 0.2 m."""

    def __init__(self, circuit, fine=1, image=None, walls=True):
        import torch
        self.road, self.fine = frame(circuit.work), fine
        road, m = self.road, FINE * fine
        img = np.load(circuit.work.parent / "surface" / "surface.npz")["image"] if image is None else image
        self.step, n = CELL * m, len(img) // m * m
        g = img[:n].astype(np.float32).mean(2)
        g[img[:n, :, 0] == 0] = np.nan
        self.s, D = np.arange(n // m) * self.step + self.step / 2, np.arange(img.shape[1] // m) * self.step + self.step / 2 - HALF
        g = g.reshape(n // m, m, -1, m).mean((1, 3))
        w = circuit.work.parent / "surface" / "walls.npz"
        side = np.tile(D, (len(g), 1))
        self.high, self.wall, self.sharp = np.zeros(len(D)), 0, None
        if walls and w.exists():                                 # right wall from the top down, the road from right to left, left wall from the foot up
            w = np.load(w)
            near = np.clip(np.searchsorted(w["s"], self.s), 1, len(w["s"]) - 1)
            near = np.where(self.s - w["s"][near - 1] < w["s"][near] - self.s, near - 1, near)
            left, right = w["away"][near].T
            clear = w["clear"][near] > CLEAR
            g[clear[:, :1] & (D[None] > left[:, None] - .1) | clear[:, 1:] & (D[None] < right[:, None] + .1)] = np.nan
            face, h = [], np.arange(.05, 1.21, .1) + .05
            for k in ("sharp_left", "sharp_right"):                    # 5 cm cells to those used here
                q, m = w[k].astype(np.float32), int(round(self.step / float(w["fine"])))
                q = np.where(q > 0, q, np.nan)[:len(self.s) * m, :24]
                q = np.pad(q, ((0, len(self.s) * m - len(q)), (0, 0)), constant_values=np.nan)
                face.append(q.reshape(len(self.s), m, 12, 2).mean((1, 3)))
            for k in range(2):
                face[k][~clear[:, k]] = np.nan
            gap = np.full((len(g), 6), np.nan)
            side = np.column_stack([np.repeat(right[:, None], len(h) + 6, 1), side, np.repeat(left[:, None], len(h) + 6, 1)])
            g = np.column_stack([face[1][:, ::-1], gap, g, gap, face[0]]).astype(np.float32)
            self.high, self.wall = np.r_[h[::-1], np.zeros(12 + len(D)), h], len(h)
            self.sharp, self.sharp_step = [w["sharp_right"], w["sharp_left"]], float(w["fine"])
        self.n, self.length = len(g), road.length
        at = np.arange(road.n + 1) * road.length / road.n
        per = lambda v: np.interp(self.s, at, np.r_[v, v[0]])  # noqa: E731
        q = np.roll(road.line, -2, 0) - np.roll(road.line, 2, 0)
        q /= np.hypot(*q[:, :2].T)[:, None]
        q = np.column_stack([per(q[:, k]) for k in range(3)])
        q /= np.hypot(*q[:, :2].T)[:, None]                      # per metre on the level: also the slope
        self.origin = road.line.mean(0)
        put = lambda v: torch.from_numpy(np.asarray(v, np.float32)).cuda()  # noqa: E731
        self.p, self.along, self.up = put(np.column_stack([per(road.line[:, k]) for k in range(3)]) - self.origin), put(q), put(per(road.up))
        where, nose, lean = attitude(circuit, road)
        nose, lean = (np.interp(self.s, where, v, period=road.length) for v in (nose, lean))
        self.nose, self.lean = put(nose), put(lean)
        a, b = int(NEAR / self.step), int(20 / self.step)              # the attitude against the road that is seen behind the car, not against the level
        c = np.cumsum(np.r_[q[-b:, 2], q[:, 2]])
        self.rel = np.column_stack([nose - (c[b - a:-a] - c[:-b]) / (b - a), lean - per(road.up)])
        self.side, self.high = put(side), put(self.high)
        v, k = level(put(g)[None], fine, self.wall)
        self.v, self.k, self.kept = v[0], k[0], {}
        self.back = torch.arange(-int(FAR / self.step), -int(NEAR / self.step), device="cuda")

    def cells(self, i):
        """3-D places (n, along, across, 3) of the cells behind the cells ``i``, and their numbers."""
        import torch
        j = (i[:, None] + self.back) % self.n
        a, p, D = self.along[j], self.p[j], self.side[j]
        return torch.stack([p[..., 0, None] - a[..., 1, None] * D, p[..., 1, None] + a[..., 0, None] * D, p[..., 2, None] + self.up[j][..., None] * D + self.high], -1), j

    def pose(self, q):
        """(R world to camera, centre) of cameras looking back; rows ``KEYS``: place, m left, the car's heading against the line, tilt > 0 = looks down, roll, height."""
        import torch
        x, q = q[:, 0].double() / self.step - .5, q.float()
        i = torch.floor(x)
        f = (x - i).float()[:, None]
        i = i.long() % self.n
        j = (i + 1) % self.n
        a, p = self.along[i] * (1 - f) + self.along[j] * f, self.p[i] * (1 - f) + self.p[j] * f
        c, s, n = torch.cos(q[:, 2]), torch.sin(q[:, 2]), torch.nn.functional.normalize
        fwd = n(torch.stack([a[:, 0] * c - a[:, 1] * s, a[:, 1] * c + a[:, 0] * s, self.nose[i]], 1))
        left = n(torch.stack([-fwd[:, 1], fwd[:, 0], self.lean[i]], 1))
        left = n(left - fwd * (left * fwd).sum(1, True))
        up = torch.linalg.cross(fwd, left)
        x, y, z = left, -up, -fwd                                # right in the picture is the car's left
        c, s = torch.cos(q[:, 3, None]), torch.sin(q[:, 3, None])
        y, z = c * y - s * z, s * y + c * z
        c, s = torch.cos(q[:, 4, None]), torch.sin(q[:, 4, None])
        x, y = c * x - s * y, s * x + c * y
        C = p + torch.stack([-a[:, 1], a[:, 0], self.up[i]], 1) * q[:, 1, None] + up * q[:, 5, None]
        return torch.stack([x, y, z], 1), C


CAR = (((323, 462), (385, 434), (415, 445), (520, 450), (650, 438), (735, 438), (860, 450), (962, 443), (995, 434), (1080, 465), (1080, 580), (985, 650), (930, 640), (985, 530), (1000, 508),
         (760, 556), (620, 556), (402, 530), (435, 605), (500, 690), (500, 720), (425, 720), (322, 575)),                                                            # rear wing with both planes
        ((690, 408), (718, 408), (718, 540), (690, 540)),                                                                                             # its pillar
        ((648, 545), (1100, 545), (1100, 720), (648, 720)),                                                                                           # engine cover
        ((0, 625), (110, 604), (300, 612), (380, 690), (380, 720), (0, 720)), ((1030, 660), (1100, 604), (1280, 604), (1280, 720)))             # tyres


def covered(lens, grow=5):
    """True where the picture shows the car itself (rear wing, pillar, engine cover, tyres) or a sign. All cars look alike; a shorter lens makes everything smaller."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation
    im = Image.new("L", (visual.W, visual.H), 0)
    d = ImageDraw.Draw(im)
    k = lens[0] / 1080
    for p in CAR:
        d.polygon([(640.5 + (x - 640.5) * k if 0 < x < 1280 else x, 359.7 + (y - 359.7) * k if y < 720 else y) for x, y in p], fill=1)
    m = binary_dilation(np.array(im, bool), iterations=grow)
    m[20:80, 85:200] = m[20:80, 1055:1225] = True
    return m


def project(X, R, lens):
    """Pixels of places (n, ..., 3) relative to the cameras with the rotations ``R`` (n, 3, 3), and their distance along the view."""
    import torch
    p = torch.einsum("n...k,nmk->n...m", X, R)
    z = p[..., 2]
    zz = z.clamp(min=.5)
    a, b = p[..., 0] / zz, p[..., 1] / zz
    f, cx, cy, k = lens
    r = f * (1 + k * (a * a + b * b))
    z = torch.where((a.abs() < 1.2) & (b.abs() < .8), z, -1.)
    return r * a + cx, r * b + cy, z


def lay(P, w, ground, i, q, lens, mask, depth=False):
    """Pictures ``P[w]`` on the cells behind the cells ``i``, seen from the poses ``q`` (rows ``KEYS``, or (R, centre)): (n, along, across), nan where they do not
    show the road; numbers of the cells along; with ``depth`` also how far away they were."""
    import torch
    X, j = ground.cells(i)
    R, C = q if isinstance(q, tuple) else ground.pose(q)
    u, v, z = project(X - C[:, None, None], R, lens)
    ok = (z > NEAR - 1) & (u > 1) & (u < visual.W - 2) & (v > 1) & (v < visual.H - 2)
    u, v = u.clamp(0, visual.W - 2), v.clamp(0, visual.H - 2)
    x, y = u.long(), v.long()
    fu, fv = u - x, v - y
    at = w[:, None, None] * (visual.W * visual.H) + y * visual.W + x
    F = P.view(-1)
    c = (F[at].float() * (1 - fu) + F[at + 1].float() * fu) * (1 - fv) + (F[at + visual.W].float() * (1 - fu) + F[at + visual.W + 1].float() * fu) * fv
    ok &= ~mask.view(-1)[y * visual.W + x]
    c = torch.where(ok, c, torch.nan)
    return (c, j, z) if depth else (c, j)


def flatten(circuit, code, rows, ground, mask, lens, most=30.0, batch=64):
    """Pictures with known poses (rows t, frame, centre (3), R (9), in the ground's frame) as one picture of the road from above: every cell from the nearest one."""
    import torch
    from .street import STEP
    out, far = (torch.full((ground.n, len(ground.D)), v, device="cuda") for v in (float("nan"), 1e9))
    f = np.round(rows[:, 1]).astype(int)
    by, first = {int(x): k for k, x in enumerate(f)}, int(f.min())
    s = ground.road.project(rows[:, 2:5])[0]
    buf, who = [], []

    def put():
        P = torch.from_numpy(np.array(buf)).cuda()
        i = torch.from_numpy(np.round(s[who] / ground.step - .5).astype(int)).cuda()
        R = torch.from_numpy(rows[who, 5:14].reshape(-1, 3, 3).astype(np.float32)).cuda()
        C = torch.from_numpy((rows[who, 2:5] - ground.origin).astype(np.float32)).cuda()
        c, j, z = lay(P, torch.arange(len(buf), device="cuda"), ground, i, (R, C), lens, mask, True)
        z = torch.where(torch.isfinite(c) & (z < most), z, 1e9)
        for n in range(len(buf)):
            k = z[n] < far[j[n]]
            a, b = torch.nonzero(k, as_tuple=True)
            out[j[n][a], b], far[j[n][a], b] = c[n][a, b], z[n][a, b]
    for n, p in enumerate(visual.pictures(circuit.video / f"{code}.mp4", first, (int(f.max()) - first) // STEP + 1, STEP)):
        k = by.get(first + n * STEP)
        if k is not None:
            buf.append(p)
            who.append(k)
        if len(buf) == batch:
            put()
            buf, who = [], []
    if buf:
        put()
    return out


LENS = {"GAS": (905.0, 640.5, 359.7, -.249), "COL": (905.0, 640.5, 359.7, -.249)}          # the Alpines' in every race; all others:
USUAL = (1080.0, 640.5, 359.7, -.083)


@lru_cache(None)
def lens_of(race, code):
    """The lens of the backward camera of one car in one race to begin with (the map solves it better); a session file can name another one (``backward``: ``lenses``)."""
    own = Circuit(race).facts.get("backward", {}).get("lenses", {})
    return tuple(own[code]) if code in own else LENS.get(code, USUAL)


HIGH = 1.11                                       # m of the camera over the road


def rough(circuit, road, cell=10.0):
    """Function (car, times) -> place on the map's line, from the driven distance. How far that is off is the same for every car at the same place; the cameras that look
    forward know how much. Good to about 5 m in Azerbaijan and Austria, to 30 m in Monaco."""
    from .street_export import load
    S, O, L = [], [], road.length
    for c in circuit.codes:
        r = load(circuit.work.parent / "pose", c, lambda t: circuit.late(c, t))
        if r is not None:
            r = r[r[:, 14] >= 60]
            s, p = road.project(r[:, 2:5])[0], circuit.place(c, r[:, 0]) * L / circuit.length
            S.append(p % L)
            O.append((s - p + L / 2) % L - L / 2)
    s, o = np.concatenate(S), np.concatenate(O)
    n = int(L / cell)
    i = np.minimum((s / L * n).astype(int), n - 1)
    k = np.argsort(i, kind="stable")
    e = np.searchsorted(i[k], np.arange(n + 1))
    m = np.array([np.median(o[k[a:b]]) if b - a > 5 else np.nan for a, b in zip(e, e[1:])])
    at, ok = (np.arange(n) + .5) * L / n, np.isfinite(m)
    turn = np.unwrap(m[ok], period=L)

    def place(code, t):
        p = circuit.place(code, t) * L / circuit.length
        return p + np.interp(p % L, at[ok], turn, period=L)
    return place
