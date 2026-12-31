"""Where is a car whose camera looks back? The road in the picture is laid flat and compared with the road from above (``surface.py``), which was made from the
cameras that look forward. White lines, kerbs, dashes and seams look the same from both sides, so no map of its own is needed, no place known from another
camera, and a longer lens cannot pass for a narrower street: the surface has metres in both directions."""
import numpy as np

from . import visual
from .street_map import frame
from .surface import CELL, HALF, limits

FINE = 2                                          # surface cells taken together: 0.1 m
STEP = CELL * FINE
NEAR, FAR = 3.0, 32.0                             # m behind the camera that are compared
CLEAR = .2                                        # how clear a wall must be to be used
PLAIN = 40.0                                      # brightness squared: what varies less than this is asphalt and says little
WALLS = 2.5                                       # weight of the walls' faces against the road
ACROSS = .25                                      # m sideways between the trials of the first look
KEYS = ("s", "d", "yaw", "tilt", "roll", "high")
SCALE = np.array([.3, .1, .005, .004, .006, .04])        # by how much a picture's own values are tried out
LOOSE = np.array([30., 5., .3, .012, .012, .05])         # how far they may be from where they are expected (1 sigma): s, d and heading are free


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


def soften(v, k, wide):
    """Values blurred by ``wide`` = cells (along, across; 1 sigma), so that a line still touches its counterpart when it lies beside it."""
    import torch
    if not wide or max(wide) <= 0:
        return v
    w = k[:, None]
    x = v[:, None]
    for n, dim in zip(wide, (2, 3)):
        if n <= 0:
            continue
        r = int(np.ceil(2.5 * n))
        g = torch.exp(-.5 * (torch.arange(-r, r + 1, device=v.device).float() / n) ** 2)
        g = (g / g.sum()).view(1, 1, *((-1, 1) if dim == 2 else (1, -1)))
        pad = (r, 0) if dim == 2 else (0, r)
        x = torch.nn.functional.conv2d(x, g, padding=pad)
        w = torch.nn.functional.conv2d(w, g, padding=pad)
    return (x / w.clamp(min=.1))[:, 0] * k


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

    def soft(self, wide):
        """The surface blurred by ``wide`` m (along, across)."""
        if wide not in self.kept:
            self.kept[wide] = soften(self.v[None], self.k[None], tuple(w / self.step for w in wide))[0]
        return self.kept[wide]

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


def alike(P, m, z, i, ground, soft, lens, mask, wide, a):
    """Likeness of picture ``m`` seen from the poses ``z`` with the reference, for all shifts of up to ``a`` steps along: (poses, 2a + 1)."""
    import torch
    G = ground
    n = next(v for v in (128, 144, 160, 180, 192, 216, 240, 256, 288, 320, 384, 432, 512) if v >= len(G.back) + 2 * a)
    fft = lambda v: torch.fft.rfft(v, n=n, dim=1)  # noqa: E731
    out = []
    for h in range(0, len(z), 256):
        L, _ = lay(P, torch.full((len(z[h:h + 256]),), m, device="cuda"), G, i[h:h + 256], z[h:h + 256], lens, mask)
        x, kx = level(L, G.fine, G.wall)
        x = soften(x, kx, tuple(w / G.step for w in wide))
        r = (i[h:h + 256, None] + torch.arange(int(G.back[0]) - a, int(G.back[-1]) + a + 1, device="cuda")) % G.n
        y, ky = soft[r], G.k[r]
        fx, fk, f2, gy, gk, g2 = (fft(v) for v in (x, kx, x * x, y, ky, y * y))
        at = lambda p, g: torch.fft.irfft((p.conj() * g).sum(2), n=n, dim=1)[:, :2 * a + 1]  # noqa: E731
        c = at(fx, gy) / (at(f2, gk) * at(fk, g2)).clamp(min=1).sqrt()
        out.append(c * (at(fk, gk) / (.6 * kx.sum((1, 2))).clamp(min=400 / G.fine).view(-1, 1)).clamp(0, 1).sqrt())          # little in common: little weight
    return torch.cat(out)


def volume(P, s0, ground, lens, mask, fixed, reach=30.0, side=4.5, yaws=np.arange(-.06, .061, .03), wide=(.6, .25)):
    """Coarse look at all pictures: likeness at every shift along (steps of the ground) and across (``ACROSS`` m), the best of all headings; (likeness, number of the
    starting point (along) x headings + number of the heading). ``fixed`` = tilt, roll, height."""
    import torch
    G, soft = ground, ground.soft(wide)
    ds, D = np.arange(-reach, reach + .1, 5.0), np.arange(-side, side + .01, 2 * ACROSS)
    a, e = int(round(2.5 / G.step)), int(round(5.0 / G.step))
    H = np.array([(x, d, y) for x in ds for y in yaws for d in D])
    V, W = [], []
    for m in range(len(P)):
        i = torch.from_numpy(int(np.round(s0[m] / G.step - .5)) + np.round(H[:, 0] / G.step).astype(int)).cuda()
        z = np.zeros((len(H), 6))
        z[:, 1], z[:, 2], z[:, 3:] = H[:, 1], H[:, 2], fixed
        z = torch.from_numpy(z).cuda()
        z[:, 0] = (i + .5) * G.step
        c = alike(P, m, z, i, G, soft, lens, mask, wide, a).view(len(ds), len(yaws), len(D), -1)
        c = torch.nn.functional.interpolate(c.permute(0, 1, 3, 2).flatten(0, 1), size=2 * len(D) - 1, mode="linear", align_corners=True).view(len(ds), len(yaws), 2 * a + 1, -1)
        c, w = c.max(1)
        w = w + torch.arange(len(ds), device="cuda")[:, None, None] * len(yaws)
        v = torch.zeros(e * (len(ds) - 1) + 2 * a + 1, c.shape[2], device="cuda")
        u = torch.zeros_like(v, dtype=torch.long)
        for h in range(len(ds)):
            z = slice(h * e, h * e + 2 * a + 1)
            k = c[h] > v[z]
            v[z], u[z] = torch.where(k, c[h], v[z]), torch.where(k, w[h], u[z])
        V.append(v)
        W.append(u)
    return torch.stack(V), torch.stack(W)


def starts(V, W, way, s0, ground, fixed, reach=30.0, yaws=np.arange(-.06, .061, .03)):
    """Poses (n, 6) for ``fit`` from the steps of ``track``: also tilt and roll as they were against the road where the likeness was found."""
    G, g = ground, np.arange(len(way))
    w = W.cpu().numpy()[g, way[:, 0], way[:, 1]]
    i0 = np.round(s0 / G.step - .5).astype(int)
    i = i0 + way[:, 0] - (V.shape[1] - 1) // 2
    h = i0 + np.round((np.arange(-reach, reach + .1, 5.0) / G.step)[w // len(yaws)]).astype(int)
    turn = G.rel[h % G.n] - G.rel[i % G.n]
    return np.column_stack([(i + .5) * G.step, (way[:, 1] - (V.shape[2] - 1) // 2) * ACROSS, yaws[w % len(yaws)], fixed[0] + turn[:, 0], fixed[1] + turn[:, 1], np.full(len(g), fixed[2])])


def track(V, along=2, across=2, toll=.02):
    """The possible way with the greatest likeness through a ``volume``: from picture to picture the place may move ``along`` and ``across`` steps against the driven
    distance, every step costs ``toll``. (step along, step across) of every picture."""
    import torch
    f = torch.nn.functional
    n, A, B = V.shape
    off = [(i, j) for i in range(-along, along + 1) for j in range(-across, across + 1)]
    cost = torch.tensor([toll * np.hypot(i, j) for i, j in off], device=V.device)
    C, back = V[0], []
    for t in range(1, n):
        p = f.pad(C[None, None], (across, across, along, along), value=-1e9)
        u = f.unfold(p, (2 * along + 1, 2 * across + 1)).view(len(off), A, B) - cost[:, None, None]
        m, k = u.max(0)
        back.append(k.to(torch.uint8))
        C = m + V[t]
    x, y = divmod(int(C.argmax()), B)
    out = [(x, y)]
    for k in back[::-1]:
        i, j = off[int(k[x, y])]
        x, y = x + i, y + j
        out.append((x, y))
    return np.array(out[::-1])


def fit(P, w, q, ground, lens, mask, expect, loose=LOOSE, rounds=8, hold=(), batch=96, wide=(0, 0)):
    """Fine fit of poses ``q`` (n, 6) of the pictures ``w``: (poses, likeness, share of the usual cells seen, how sure (n, 6))."""
    import torch
    G, out, V = ground, [], ground.soft(wide)
    cells = tuple(w / G.step for w in wide)
    free = [k for k in range(6) if KEYS[k] not in hold]
    expect = np.broadcast_to(np.asarray(expect, float), (len(q), 6))
    known = np.isfinite(expect[0]).astype(np.float32)[free]                                    # nan: nothing is expected, only the step is held back
    h, loose, known = (torch.from_numpy(np.asarray(v, np.float32)).cuda() for v in (SCALE[free], np.asarray(loose)[free], known))
    for a in range(0, len(q), batch):
        base = torch.from_numpy(np.asarray(q[a:a + batch], float)).cuda()
        i = torch.round(base[:, 0] / G.step - .5).long()
        org = (i + .5) * G.step                                  # places relative to a cell: single precision is enough for the rest
        n, W = len(base), torch.from_numpy(np.asarray(w[a:a + batch])).cuda()
        x0 = torch.cat([(base[:, :1] - org[:, None]), base[:, 1:]], 1).float()
        x, damp = x0.clone(), torch.full((n,), .01, device="cuda")
        want = np.nan_to_num(expect[a:a + batch].copy())
        want[:, 0] -= org.cpu().numpy() if np.isfinite(expect[0, 0]) else 0
        want = torch.from_numpy(want.astype(np.float32)).cuda()[:, free]

        def look(x, W, i, org):
            v = torch.cat([org[:, None] + x[:, :1].double(), x[:, 1:].double()], 1)
            L, j = lay(P, W, G, i, v, lens, mask)
            v, k = level(L, G.fine, G.wall)
            return soften(v, k, cells), k, j

        def cost(x):
            v, k, j = look(x, W, i, org)
            g, k = V[j], k * G.k[j]
            m = k.sum((1, 2)).clamp(min=1)
            gg, vv, gv = (g * g * k).sum((1, 2)), (v * v * k).sum((1, 2)), (g * v * k).sum((1, 2))
            like = gv / (gg * vv).clamp(min=1).sqrt()
            return like, v, k, g, m, (gv / gg.clamp(min=1)).clamp(.2, 3.)
        like, v, k, g, m, amp = cost(x)
        for _ in range(rounds):
            J = []
            for f, e in zip(free, h):
                y = x.clone()
                y[:, f] += e
                v2, k2, _ = look(y, W, i, org)
                J.append(torch.where((k > 0) & (k2 > 0), (v2 - v) / e, 0.).flatten(1))
            J = torch.stack(J, 1)
            r = (amp[:, None, None] * g - v) * k
            wt = 1 / (1 + (r / 1.0) ** 2)
            A = torch.einsum("nac,nbc->nab", J * wt.flatten(1)[:, None], J) * .02          # neighbouring cells are not independent
            B = torch.einsum("nac,nc->na", J, (wt * r).flatten(1)) * .02 + (want - x[:, free]) / loose ** 2 * known
            A += torch.diag(1 / loose ** 2)
            D = torch.diag_embed(torch.diagonal(A, dim1=1, dim2=2)) * damp[:, None, None]
            dx = torch.linalg.solve(A + D, B)
            dx = torch.maximum(torch.minimum(dx, 4 * h), -4 * h)
            y = x.clone()
            y[:, free] += dx
            new = cost(y)
            ok = (new[0] > like - 1e-4) & (new[4] > .8 * m)
            x = torch.where(ok[:, None], y, x)
            damp = torch.where(ok, damp * .3, damp * 10).clamp(1e-4, 1e3)
            like, v, k, g, m, amp = (torch.where(ok.view(-1, *[1] * (o.dim() - 1)), o2, o) for o, o2 in zip((like, v, k, g, m, amp), new))
        sure = torch.full((n, 6), float("nan"), device="cuda")
        sure[:, free] = torch.diagonal(torch.linalg.inv(A), dim1=1, dim2=2).sqrt()
        out.append((torch.cat([org[:, None] + x[:, :1].double(), x[:, 1:].double()], 1).cpu().numpy(), like.cpu().numpy(), (m / 2e4).cpu().numpy(), sure.cpu().numpy()))
    return tuple(np.concatenate(v) for v in zip(*out))


LENS = {("azerbaijan", "ALB"): (820.0, 640.5, 359.7, -.2), ("azerbaijan", "HAM"): (1050.0, 640.5, 359.7, -.083), ("azerbaijan", "LEC"): (1090.0, 640.5, 359.7, -.083),
        "GAS": (905.0, 640.5, 359.7, -.249), "COL": (905.0, 640.5, 359.7, -.249)}          # the Alpines'; all others:
USUAL = (1080.0, 640.5, 359.7, -.083)


def lens_of(race, code):
    """The lens of the backward camera of one car in one race; one car may carry another lens in another race."""
    return LENS.get((race, code), LENS.get(code, USUAL))

HIGH = 1.11                                       # m of the camera over the road


def smooth(t, x, w, wide=.6, order=2):
    """Values and slopes of parabolas fitted around every moment (weights ``w``, 1 sigma ``wide`` s), twice more against what lies far off."""
    keep = np.ones(len(t))
    r = int(np.ceil(3 * wide / max(np.median(np.diff(t)), 1e-3)))
    for turn in range(3):
        y, dy = np.empty(len(t)), np.empty(len(t))
        for i in range(len(t)):
            k = slice(max(0, i - r), i + r + 1)
            u = t[k] - t[i]
            g = np.exp(-.5 * (u / wide) ** 2) * np.maximum(w[k], 1e-3) * keep[k]
            A = np.vander(u, order + 1, increasing=True)
            c = np.linalg.solve(A.T @ (g[:, None] * A) + np.diag([1e-9, 1e-4, 1e-3][:order + 1]), A.T @ (g * x[k]))
            y[i], dy[i] = c[0], c[1]
        e = np.abs(x - y)
        keep = 1 / (1 + (e / max(3 * np.median(e), .05)) ** 2)
    return y, dy


def narrow(P, q, ground, lens, mask, wide=(.4, .2), along=2.0, side=1.5, step=.25, yaws=(-.02, 0., .02), tilts=(-.01, -.005, 0., .005, .01), dear=.004):
    """The look of ``volume`` again, close to the poses ``q``: finer, several tilts, every rad of tilt or heading beyond the expected one costs. (likeness (n, along,
    across), number of the trial, trials (heading, tilt))."""
    import torch
    G, soft = ground, ground.soft(wide)
    a, D = int(along / G.step), np.arange(-int(round(side / step)), int(round(side / step)) + 1) * step
    H = np.array([(y, x) for y in yaws for x in tilts])
    price = torch.from_numpy((dear * ((H[:, 1] / .005) ** 2 + (H[:, 0] / .02) ** 2)).astype(np.float32)).cuda()[:, None, None]
    V, W = [], []
    for m in range(len(P)):
        z = np.tile(q[m], (len(H) * len(D), 1))
        z[:, 1] += np.tile(D, len(H))
        z[:, 2:4] += np.repeat(H, len(D), 0)
        i = torch.full((len(z),), int(np.floor(q[m, 0] / G.step)), device="cuda")
        c = alike(P, m, torch.from_numpy(z).cuda(), i, G, soft, lens, mask, wide, a).view(len(H), len(D), -1).transpose(1, 2) - price
        v, w = c.max(0)
        V.append(v)
        W.append(w)
    return torch.stack(V), torch.stack(W), H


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


def stretch(circuit, code, a, b, grounds, mask, near, lens, tilt, roll=0.0, high=HIGH, reach=15.0, step=10, chunk=250, log=print):
    """Every ``step``-th picture of a car from ``a`` to ``b`` s: rows t, frame, centre (3), rotation (9), rough place, pose (6 ``KEYS``), likeness (first look, close look, fits at two sharpnesses), seen,
    place and sideways place of the smooth way, 1 where the first look alone finds the same place."""
    import torch
    coarse, fine = grounds
    first, last = (int(circuit.frame(code, t - float(circuit.late(code, t)))) for t in (a, b))
    first, out, yaws = first + -first % step, [], np.arange(-.06, .061, .03)
    G = visual.pictures(circuit.video / f"{code}.mp4", first, (last - first) // step + 1, step)
    done = first
    while True:
        P = [p for p, _ in zip(G, range(chunk))]
        if len(P) < 5:
            break
        n = len(P)
        P = torch.from_numpy(np.array(P)).cuda()
        f = done + np.arange(n) * step
        done += n * step
        t = circuit.time(code, f)
        t = t + circuit.late(code, t)
        s0, g = near(code, t), np.arange(n)
        V, W = volume(P, s0, coarse, lens, mask, (tilt, roll, high), reach, yaws=yaws)
        way = track(V, 2, 2)
        q = starts(V, W, way, s0, coarse, (tilt, roll, high), reach, yaws)
        top = V.flatten(1).argmax(1).cpu().numpy()
        lone = (np.abs(top // V.shape[2] - way[:, 0]) * coarse.step < 1.5) & (np.abs(top % V.shape[2] - way[:, 1]) * ACROSS < .6)          # the picture says so by itself
        like = [V.cpu().numpy()[g, way[:, 0], way[:, 1]]]
        pace = np.maximum(np.gradient(s0, t), 5)
        for turn in range(2):
            off, _ = smooth(t, q[:, 0] - s0, np.maximum(like[-1], .02) ** 2, 1.2)
            d, dd = smooth(t, q[:, 1], np.maximum(like[-1], .02) ** 2, .6)
            q = np.column_stack([s0 + off, d, np.arctan2(dd, pace), np.full(n, tilt), np.full(n, roll), np.full(n, high)])
            step = (.25, .15)[turn]
            V, W, H = narrow(P, q, coarse, lens, mask, **(dict(side=1.5, step=step) if turn == 0 else dict(side=.6, step=step, along=1.4, yaws=(-.01, 0., .01), tilts=(-.005, 0., .005))))
            way = track(V, 1, 1, .01)
            w = W.cpu().numpy()[g, way[:, 0], way[:, 1]]
            q[:, 0] += (way[:, 0] - V.shape[1] // 2) * coarse.step
            q[:, 1] += (way[:, 1] - V.shape[2] // 2) * step
            q[:, 2:4] += H[w]
            like.append(V.cpu().numpy()[g, way[:, 0], way[:, 1]])
        off, _ = smooth(t, q[:, 0] - s0, np.maximum(like[-1], .02) ** 2, 1.0)
        d, dd = smooth(t, q[:, 1], np.maximum(like[-1], .02) ** 2, .5)
        expect = np.column_stack([s0 + off, d, np.arctan2(dd, pace), np.full(n, tilt), np.full(n, roll), np.full(n, high)])
        loose = [1.0, .3, .015, .007, .007, .03]
        q, l1, _, _ = fit(P, g, q, coarse, lens, mask, expect, loose, 6, wide=(.3, .15))
        q, l2, m, sure = fit(P, g, q, fine, lens, mask, expect, loose, 6, wide=(.1, .05))
        R, C = fine.pose(torch.from_numpy(q).cuda())
        out.append(np.column_stack([t, f, C.cpu().numpy() + fine.origin, R.cpu().numpy().reshape(-1, 9), s0, q, like[0], like[2], l1, l2, m, expect[:, 0], expect[:, 1], lone]))
    return np.vstack(out) if out else np.zeros((0, 29))
