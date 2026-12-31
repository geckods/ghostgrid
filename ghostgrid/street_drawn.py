"""Where is a car whose camera looks back? The road from above (``surface.py``) and the faces of its walls (``street_walls.py``), both made from the cameras that look
forward, are drawn as this camera would see them from about where the car is. The points a picture has in common with the drawing have known places, so they give
its pose. Nothing is needed from another camera of the same car."""
import os
import subprocess
from itertools import islice

import numpy as np

from . import visual
from .street_flat import CAR, WALLS, Ground

W, TOP, H = 1920, 504, 424                        # the part of the 1920 x 1080 picture that shows road and walls
K = 1.5                                           # from the 1280 x 720 pixels of the lenses
HALF_WIDTH = 9.0                                  # of the road from above
FAR = 45.0                                        # m behind the camera that are drawn


def pictures(path, first, count, every):
    """Grey strips (H, W) of the pictures ``first, first + every, ...`` at full size."""
    if count * every > 400:
        visual.ahead(path, first, count * every)
    card = os.environ.get("GHOSTGRID_DECODE", "card") == "card"
    vf = f"select='not(mod(n,{every}))',{'hwdownload,format=nv12,' if card else ''}crop={W}:{H}:0:{TOP}{'' if card else ',format=gray'}"
    cmd = ["ffmpeg", "-v", "error", "-threads", *(["1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] if card else ["5"]), "-ss", f"{(first + .5) / 50:.4f}", "-i", str(path),
           "-frames:v", str(count), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=W * H) as p:
        for _ in range(count):
            b = p.stdout.read(W * H)
            if len(b) < W * H:
                break
            yield np.frombuffer(b, np.uint8).reshape(H, W)


def blocks(items, n):
    """Lists of ``n`` items, none lost between two lists (``zip(items, range(n))`` takes one too many each time: that cost a night's results)."""
    items = iter(items)
    while part := list(islice(items, n)):
        yield part


def covered(lens, grow=8):
    """True where the strip shows the car itself; every car looks alike, a shorter lens makes everything smaller."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import binary_dilation
    im, k = Image.new("L", (W, H), 0), lens[0] / 1080
    d = ImageDraw.Draw(im)
    for p in CAR:
        d.polygon([(((640.5 + (x - 640.5) * k if 0 < x < 1280 else x) + .5) * K - .5, ((359.7 + (y - 359.7) * k if y < 720 else y + 40) + .5) * K - .5 - TOP) for x, y in p], fill=1)
    return binary_dilation(np.array(im, bool), iterations=grow)


class Drawing:
    """Draws the reference for a camera that looks back."""

    def __init__(self, ground, lens):
        import torch
        self.G, self.lens = ground, lens
        f, cx, cy, q = lens
        y, x = np.mgrid[0:H:2, 0:W:2].astype(np.float64)
        u, v = ((x + 1.) / K - cx) / f, ((y + TOP + 1.) / K - cy) / f
        a, b = u.copy(), v.copy()
        for _ in range(6):
            r = 1 + q * (a * a + b * b)
            a, b = u / r, v / r
        self.ray = torch.from_numpy(np.stack([a, b, np.ones_like(a)], -1).astype(np.float32)).cuda()          # (h, w, 3) at half size
        G = ground
        wall = torch.ones(G.v.shape[1], device="cuda")
        if G.wall:
            wall[:G.wall] = wall[-G.wall:] = 1 / WALLS
        self.image = (G.v * wall * 28 + 110) * (G.k > 0) + 110 * (G.k <= 0)
        self.columns = G.v.shape[1]
        self.sharp = None if G.sharp is None else [torch.from_numpy(v).cuda().float() for v in G.sharp]          # right, left
        self.first = G.wall + 6 if G.wall else 0                                                              # first column of the road itself

    def __call__(self, q, at=None):
        """(drawing (H, W), cell along and column of every pixel at half size (nan: nothing)) for one pose ``q`` (``street_flat.KEYS``)
        or, near ``q[0]``, for a rotation and centre ``at`` (map)."""
        import torch
        G = self.G
        R, C = G.pose(torch.from_numpy(np.asarray(q, float)[None]).cuda())
        R, C = R[0], C[0]
        if at is not None:
            R, C = (torch.from_numpy(np.asarray(v, np.float32)).cuda() for v in (at[0], at[1] - G.origin))
        i0 = int(np.floor(q[0] / G.step))
        idx = torch.arange(i0 - int(FAR / G.step), i0 - int(2 / G.step), device="cuda")
        j = idx % G.n
        p, al, up = G.p[j], G.along[j][:, :2], G.up[j]
        ray = self.ray @ R                                                                                    # to the map's directions (row vectors: R is world to camera)
        # the road behind as a plane, weighted to what is near
        lat = torch.tensor([-6., 6.], device="cuda")
        X = torch.stack([p[:, None, 0] - al[:, None, 1] * lat, p[:, None, 1] + al[:, None, 0] * lat, p[:, None, 2] + up[:, None] * lat], -1)
        far = torch.arange(len(idx), 0, -1, device="cuda").float() * G.step
        w = (1 / (4 + far))[:, None].expand(-1, 2).flatten()
        P = X.reshape(-1, 3) - C
        A = torch.cat([P[:, :2], torch.ones_like(P[:, :1])], 1)
        n = torch.linalg.solve(A.T @ (w[:, None] * A) + 1e-6 * torch.eye(3, device="cuda"), A.T @ (w * P[:, 2]))
        t = n[2] / (ray[..., 2] - ray[..., 0] * n[0] - ray[..., 1] * n[1])
        t = torch.where((t > 0) & (t < 80), t, torch.nan)
        xy = ray[..., :2] * t[..., None]                                                                      # relative to the camera
        # place on the line: the nearest step of every second pixel
        small = xy[::2, ::2]
        dd = (small[..., None, 0] - (p[:, 0] - C[0])) ** 2 + (small[..., None, 1] - (p[:, 1] - C[1])) ** 2
        k = torch.nan_to_num(dd, nan=1e9).argmin(-1)
        rel = small - (p[k, :2] - C[:2])
        s = idx[k].float() - i0 + (rel * al[k]).sum(-1) / G.step
        d = -al[k][..., 1] * rel[..., 0] + al[k][..., 0] * rel[..., 1]
        bad = (k == 0) | (k == len(idx) - 1) | torch.isnan(small[..., 0])
        s, d = torch.where(bad, torch.nan, s), torch.where(bad, torch.nan, d)
        big = lambda v: torch.nn.functional.interpolate(v[None, None], scale_factor=2, mode="bilinear", align_corners=False)[0, 0]  # noqa: E731
        s, col = big(s), self.first + (big(d) + HALF_WIDTH) / G.step - .5
        depth, faces = t.clone(), []
        if G.wall:
            q0 = ray.shape[1]
            for side, cols in ((0, torch.arange(G.wall)), (1, torch.arange(self.columns - G.wall, self.columns))):
                at = cols[-1] if side == 0 else cols[0]                                                      # foot of the wall
                away = G.side[j, at]
                known = G.k[j, cols[0]:cols[-1] + 1].any(1)
                F = torch.stack([p[:, 0] - al[:, 1] * away, p[:, 1] + al[:, 0] * away, p[:, 2] + up * away], 1) - C
                c = F @ R.T
                a, z = c[:, 0] / c[:, 2].clamp(min=.5), c[:, 2]
                x = self.ray[H // 4, :, 0]                                                                    # every column of the picture
                lo, hi = torch.minimum(a[1:], a[:-1]), torch.maximum(a[1:], a[:-1])
                hit = (x[:, None] >= lo) & (x[:, None] < hi) & (z[1:] > 1.5) & (z[:-1] > 1.5) & known[1:] & known[:-1]
                zz = torch.where(hit, (z[1:] + z[:-1]) / 2, 1e9)
                zn, m = zz.min(1)
                ok = zn < 1e8
                f = ((x - a[m]) / (a[m + 1] - a[m] + 1e-9)).clamp(0, 1)
                zh, foot = z[m] * (1 - f) + z[m + 1] * f, F[m, 2] * (1 - f) + F[m + 1, 2] * f
                high = ray[..., 2] * zh - foot                                                                # (h, w) m over the road at the wall
                on = ok & (high > .05) & (high < 1.2) & ~(depth < zh - .05)
                sw = (idx[m].float() - i0 + f).expand(q0 and ray.shape[0], -1)
                cw = (cols[-1] + .5 - high / .1) if side == 0 else (cols[0] - .5 + high / .1)
                s, col, depth = torch.where(on, sw, s), torch.where(on, cw, col), torch.where(on, zh.expand_as(depth), depth)
                s = torch.where(ok & (high >= 1.2) | ok & (depth > zh + .3), torch.nan, s)                    # above and behind the wall
                faces.append((on, sw, high))
        big = lambda v: torch.nn.functional.interpolate(v[None, None], size=(H, W), mode="bilinear", align_corners=False)[0, 0]  # noqa: E731
        S, Q = big(s), big(col)
        gx, gy = Q, S + i0 - float(idx[0])
        im = self.image[j]
        grid = torch.stack([gx / (im.shape[1] - 1) * 2 - 1, gy / (im.shape[0] - 1) * 2 - 1], -1)
        out = torch.nn.functional.grid_sample(im[None, None], torch.nan_to_num(grid, nan=-3.)[None], mode="bilinear", align_corners=True, padding_mode="zeros")[0, 0]
        out = torch.where(torch.isfinite(S) & (out > 0), out, 110.)
        for side, (on, sw, high) in enumerate(faces if self.sharp is not None else ()):
            face, m = self.sharp[side], big(on.float()) > .5
            y, x = ((big(sw) + i0 + .5) * G.step / G.sharp_step - .5)[m], (big(high) / G.sharp_step - .5)[m].clamp(0, face.shape[1] - 1.01)
            a, b = torch.floor(y), torch.floor(x)
            fy, fx, a, b = y - a, x - b, a.long(), b.long()
            c, e = a % len(face), (a + 1) % len(face)
            out[m] = (face[c, b] * (1 - fx) + face[c, b + 1] * fx) * (1 - fy) + (face[e, b] * (1 - fx) + face[e, b + 1] * fx) * fy
        return out.clamp(0, 255).to(torch.uint8), S + i0, Q



    def places(self, s, col):
        """3-D places (map) of cells: numbers along and columns with fractions (tensors)."""
        import torch
        G = self.G
        i = torch.floor(s).long()
        f = (s - i)[:, None]
        a, b = i % G.n, (i + 1) % G.n
        mix = lambda v: v[a] * (1 - f) + v[b] * f  # noqa: E731
        p, al, up = mix(G.p), mix(G.along)[:, :2], mix(G.up[:, None])[:, 0]
        c = torch.round(col).long().clamp(0, self.columns - 1)
        road = (c >= G.wall) & (c < self.columns - G.wall)
        left = torch.where(road, (col - self.first + .5) * G.step - HALF_WIDTH, G.side[a, c])
        high = torch.where(road, 0., torch.where(c < G.wall, (G.wall - .5 - col) * .1 + .05, (col - (self.columns - G.wall)) * .1 + .1))
        return torch.stack([p[:, 0] - al[:, 1] * left, p[:, 1] + al[:, 0] * left, p[:, 2] + up * left + high], 1).double() + torch.from_numpy(G.origin).cuda(), ~road

    def exact(self, xy, s, col, R, C, rounds=5):
        """Cells (``s``, ``col``, from a drawing at the pose ``R``, ``C``) moved along the road or up and along the wall until they lie on the pixels ``xy``; (places, on a
        wall, True where that worked). The drawing itself is only good to some pixels: it takes the walls as upright in the picture."""
        import torch
        G = self.G
        f, cx, cy, k = self.lens
        R, C = torch.from_numpy(np.asarray(R, float)).cuda(), torch.from_numpy(np.asarray(C, float)).cuda()
        s, col, xy = s.double(), col.double(), xy.double()
        kind = torch.round(col)
        lo = torch.where(kind < G.wall, -.49, torch.where(kind >= self.columns - G.wall, self.columns - G.wall - .49, G.wall - .49)).double()
        hi = torch.where(kind < G.wall, G.wall - .51, torch.where(kind >= self.columns - G.wall, self.columns - .51, self.columns - G.wall - .51)).double()

        def seen(s, col):
            q = (self.places(s, col)[0] - C) @ R.T
            a = q[:, :2] / q[:, 2:].clamp(min=.5)
            a = a * (1 + k * (a * a).sum(1, True))
            return torch.stack([(a[:, 0] * f + cx) * K - .5, (a[:, 1] * f + cy) * K - TOP - .5], 1), q[:, 2]
        for _ in range(rounds):
            e = xy - seen(s, col)[0]
            h = .2
            c1 = torch.where(col + h > hi, col - h, col + h)                      # the difference stays on the same surface
            a, b = (seen(s + h, col)[0] - seen(s - h, col)[0]) / (2 * h), (seen(s, c1)[0] - seen(s, col)[0]) / (c1 - col)[:, None]
            det = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
            det = torch.where(det.abs() < 1e-6, 1e-6, det)
            ds, dc = (e[:, 0] * b[:, 1] - e[:, 1] * b[:, 0]) / det, (a[:, 0] * e[:, 1] - a[:, 1] * e[:, 0]) / det
            s, col = s + ds.clamp(-20, 20), torch.minimum(torch.maximum(col + dc.clamp(-4, 4), lo), hi)
        p, z = seen(s, col)
        X, wall = self.places(s, col)
        return X, wall, ((p - xy).norm(dim=1) < 1.5) & (z > 1.5)


WIDE = (400., 150., 60., 30., 15., 8., 5., 3., 3., 2.5, 2.5)          # rounds of ``solve`` from a start that may be 20 m off
HOLD = np.array([np.inf, np.inf, .15, .008, .008, .04])          # how far a pose may lie from what is expected (1 sigma): along, across, heading, tilt, roll, height


def _turned(R0, x):
    """Rotations world to camera after small turns: heading, tilt, roll."""
    c, s = np.cos(x[2]), np.sin(x[2])
    R = R0 @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])                        # about the map's upright
    c, s = np.cos(x[3]), np.sin(x[3])
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ R
    c, s = np.cos(x[4]), np.sin(x[4])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ R


def solve(xy, X, wall, lens, R0, C0, ahead, hold=HOLD, side=.2, up=.07, px=2.5, rounds=(12., 8., 5., 3., 3., 2.5, 2.5)):
    """The pose near ``R0``, ``C0`` that explains the points best, errors counted in metres where the points are: the walls' distance is known to a decimetre or two, which
    is many pixels when they are near. ``ahead`` = the line's direction. (R, centre, True for points that agree, changes, how sure (6))."""
    f, cx, cy, k = lens
    left = np.array([-ahead[1], ahead[0], 0])
    v = np.column_stack([(xy[:, 0] + .5) / K - cx, (xy[:, 1] + TOP + .5) / K - cy]) / f
    a = v.copy()
    for _ in range(6):
        a = v / (1 + k * np.sum(a * a, 1))[:, None]

    def residual(x):
        R, C = _turned(R0, x), C0 + ahead * x[0] + left * x[1] + np.array([0, 0, x[5]])
        q = (X - C) @ R.T
        z = np.maximum(q[:, 2], 1.0)
        e = np.column_stack([q[:, 0] - a[:, 0] * z, q[:, 1] - a[:, 1] * z])
        blur = px * z / (f * K)
        return e / np.column_stack([np.hypot(side, blur), np.hypot(up, blur)]), q[:, 2]
    x, h = np.zeros(6), np.array([.02, .02, 5e-4, 5e-4, 5e-4, .01])
    for c in rounds:
        r, z = residual(x)
        w = (z > 1.5) / (1 + np.sum(r * r, 1) / c ** 2) ** 2
        J = np.stack([(residual(x + h * (np.arange(6) == i))[0] - r) / h[i] for i in range(6)], -1)          # (n, 2, 6)
        A = np.einsum("n,nki,nkj->ij", w, J, J) + np.diag(1 / hold ** 2) + 1e-6 * np.eye(6)
        g = np.einsum("n,nki,nk->i", w, J, r) + x / hold ** 2
        x = x - np.clip(np.linalg.solve(A, g), [-6, -2, -.1, -.02, -.02, -.1], [6, 2, .1, .02, .02, .1])
    r, z = residual(x)
    good = (z > 1.5) & (np.sum(r * r, 1) < 9)
    return _turned(R0, x), C0 + ahead * x[0] + left * x[1] + np.array([0, 0, x[5]]), good, x, np.sqrt(np.diag(np.linalg.inv(A)))


def follow(t, s0, cand, slow=1.0, side=1.5, lost=8.0):
    """One way through poses found for some moments: ``cand`` = [(number of the picture, off along, across, points)]. The offset from the driven distance changes by
    about ``slow`` m/s, the sideways place by about ``side`` m/s. Numbers of the candidates on the way."""
    c = np.array(cand, float)
    if not len(c):
        return np.zeros(0, int)
    o = np.lexsort((c[:, 1], c[:, 0]))
    c = c[o]
    T, gain = t[c[:, 0].astype(int)], np.minimum(c[:, 3], 80) / 10
    best, back = gain.copy(), np.full(len(c), -1)
    for i in range(len(c)):
        k = np.flatnonzero((T[:i] < T[i] - 1e-6) & (T[:i] > T[i] - 40))
        if len(k):
            dt = np.maximum(T[i] - T[k], .2)
            e = best[k] - np.minimum(((c[i, 1] - c[k, 1]) / (.6 + slow * dt)) ** 2 + ((c[i, 2] - c[k, 2]) / (.5 + side * dt)) ** 2, 40)
            m = int(e.argmax())
            if e[m] > 0:
                best[i], back[i] = gain[i] + e[m], k[m]
    i, out = int(best.argmax()), []
    while i >= 0:
        out.append(o[i])
        i = back[i]
    return np.array(out[::-1])


class Finder:
    """Poses of strips from a drawing each."""

    def __init__(self, ground, lens, n=1024):
        self.draw, self.lens, self.hold = Drawing(ground, lens), lens, HOLD
        self.points, self.match = visual.Points(n, covered(lens), rows=H), visual.Matcher(size=(H, W))

    def look(self, strips, few=8):
        import torch
        parts = [self.points(np.asarray(strips[x:x + few])) for x in range(0, len(strips), few)]          # few at once: the card's memory
        return tuple(torch.cat(v) for v in zip(*parts))

    def __call__(self, seen, poses):
        """``seen`` = ``look`` of the strips, ``poses`` (n, 6) to draw from: [(R, centre, points that agree, points in common, changes, how sure, on a wall, xy, X) or None]."""
        import torch
        G = self.draw.G
        ims, S, Q = zip(*(self.draw(q) for q in poses))
        a, da, sa = seen
        b, db, sb = self.points(torch.stack(ims).cpu().numpy())
        m, _ = self.match(a, da, sa, b, db, sb)
        R, C = G.pose(torch.from_numpy(np.asarray(poses, float)).cuda())
        R, C, out = R.double().cpu().numpy(), C.double().cpu().numpy() + G.origin, []
        for i in range(len(poses)):
            k = torch.nonzero(m[i] >= 0)[:, 0]
            z = b[i][m[i][k]]
            x, y = z[:, 0].long(), z[:, 1].long()
            s, c = S[i][y, x], Q[i][y, x]
            ok = torch.isfinite(s) & torch.isfinite(c)
            if int(ok.sum()) < 12:
                out.append(None)
                continue
            X, wall = self.draw.places(s[ok], c[ok])
            xy, X, wall = a[i][k][ok].cpu().numpy().astype(float), X.cpu().numpy(), wall.cpu().numpy()
            al = G.along[int(poses[i][0] / G.step) % G.n].cpu().numpy().astype(float)
            Rn, Cn, good, dx, sure = solve(xy, X, wall, self.lens, R[i], C[i], np.array([al[0], al[1], 0]), self.hold)
            out.append((Rn, Cn, good, len(xy), dx, sure, wall, xy, X) if good.sum() >= 12 else None)
        return out


def stretch(circuit, code, a, b, finder, near, tilt, usual, roll=0.0, high=1.11, reach=12.0, step=20, chunk=150, batch=15, keep_points=None):
    """Every ``step``-th picture of a car from ``a`` to ``b`` s on its own. Rows: t, frame, centre (3), rotation (9), points that agree, points in common, rough place,
    ``reach`` = 0: the rough place is good to a few metres, every picture is tried there. ``keep_points`` = (file, every how many frames): the points of the pictures are
    kept for the album (``street_album.py``).
    points on walls, along and across against what was expected, change of heading, tilt, roll, height, uncertainty along, across, heading."""
    from concurrent.futures import ThreadPoolExecutor
    first, last = (int(circuit.frame(code, t - float(circuit.late(code, t)))) for t in (a, b))
    first += -first % max(step, 40)                                               # the same first picture whatever the step
    dense = keep_points[1] if keep_points else step
    times, count, kept = step // dense, (last - first) // step + 1, []
    ready = None
    if keep_points and keep_points[0].exists():                                    # the points were read before (``scripts/points.py``): no pictures needed
        z = np.load(keep_points[0])
        if z["frames"][0] == first and z["frames"][-1] > last - 3 * max(step, 40):
            count = min(count, int(z["frames"][-1] - first) // step + 1)
            n = (count - 1) * times + 1
            ready = z["xy"][:n], z["des"][:n], z["score"][:n]
    G = pictures(circuit.video / f"{code}.mp4", first, count * times, dense) if ready is None else range(len(ready[0]))
    road, L = finder.draw.G.road, finder.draw.G.length
    out, done, before = [], first, None

    def ask(seen, which, q):
        r = []
        for x in range(0, len(which), batch):
            w = which[x:x + batch]
            r += finder(tuple(v[w] for v in seen), q[x:x + batch])
        return r

    def told(g, s0):
        s, d, _ = road.project(g[1][None])
        return (s[0] - s0 + L / 2) % L - L / 2, d[0]
    parts = blocks(G, chunk * times)
    with ThreadPoolExecutor(1) as pool:
        load = lambda: np.array(next(parts, []))  # noqa: E731
        soon = pool.submit(load)
        while True:
            P = soon.result()
            if len(P) < 2:
                break
            soon, n = pool.submit(load), (len(P) + times - 1) // times
            f = done + np.arange(n) * step
            done += n * step
            t = circuit.time(code, f)
            t = t + circuit.late(code, t)
            s0, g = near(code, t), np.arange(n)
            import torch
            if ready is not None:
                seen = tuple(torch.from_numpy(v[P].astype(q)).cuda() for v, q in zip(ready, (np.float32, np.float16, np.float32)))
            else:
                seen = finder.look(P)
            if keep_points and ready is None:
                kept.append((done - n * step + np.arange(len(P)) * dense, *(v.cpu().numpy().astype(q) for v, q in zip(seen, (np.uint16, np.float16, np.float16)))))
            seen = tuple(v[::times] for v in seen)
            base = lambda w, off, d, yaw: np.column_stack([s0[w] + off, d, yaw, np.full(len(w), tilt), np.full(len(w), roll), np.full(len(w), high)])  # noqa: E731
            # where along? every fifth picture from several places
            some, cand = g[::5] if reach else g, []
            for off in np.arange(-reach, reach + .1, 6.0):
                off = off + (before or 0.0) * (reach > 0)
                for w, r in zip(some, ask(seen, some, base(some, off, usual(s0[some] + off), 0 * some))):
                    if r is not None and r[2].sum() >= 20 and r[2].mean() > .5:
                        cand.append((w, *told(r, s0[w]), r[2].sum()))
            way = follow(t, s0, cand)
            if len(way) < (2 if reach else 1):
                before = None
                out += [np.r_[t[i], f[i], np.full(12, np.nan), 0, 0, s0[i], np.zeros(10)] for i in g]
                continue
            c = np.array(cand)[way]
            off, d, yaw = np.interp(g, c[:, 0], c[:, 1]), None, np.zeros(n)
            d = usual(s0 + off)
            for turn in range(2):                                                 # all pictures from there, then once more from where they are
                r = ask(seen, g, base(g, off, d, yaw))
                keep = [(i, *told(r[i], s0[i]), r[i][2].sum()) for i in g if r[i] is not None and r[i][2].sum() >= 15 and r[i][2].mean() > .5]
                way = follow(t, s0, keep)
                if len(way) < 2 or turn:
                    break
                k = np.array(keep)[way]
                off, d2 = np.interp(g, k[:, 0], k[:, 1]), np.interp(g, k[:, 0], k[:, 2])
                gap = np.min(np.abs(g[:, None] - k[None, :, 0]), 1)
                d, yaw0 = np.where(gap < 5, d2, usual(s0 + off)), yaw
                yaw = np.array([yaw0[i] + r[i][4][2] if r[i] is not None and gap[i] == 0 else np.nan for i in g])
                yaw = np.where(gap < 5, np.interp(g, g[np.isfinite(yaw)], yaw[np.isfinite(yaw)]), 0)
            on = {int(keep[i][0]) for i in way}
            before = float(np.median([keep[i][1] for i in way[-5:]])) if len(way) else None
            for i in g:
                x = r[i]
                if i not in on:
                    out.append(np.r_[t[i], f[i], np.full(12, np.nan), 0, 0 if x is None else x[3], s0[i], np.zeros(10)])
                else:
                    out.append(np.r_[t[i], f[i], x[1], x[0].ravel(), x[2].sum(), x[3], s0[i], (x[2] & x[6]).sum(), x[4], x[5][:3]])
    out = np.array(out)
    if keep_points and ready is None and len(out):
        k = [np.concatenate(v) for v in zip(*kept)]
        on = k[0] <= out[-1, 1]
        keep_points[0].parent.mkdir(parents=True, exist_ok=True)
        np.savez(keep_points[0], frames=k[0][on].astype(int), xy=k[1][on], des=k[2][on], score=k[3][on])
    return out


def line(circuit, road, cell=5.0):
    """Function place -> m to the left where cars usually are, from the cameras that look forward: only where to begin drawing."""
    from .street_export import load
    S, D = [], []
    for c in circuit.codes:
        r = load(circuit.work.parent / "pose", c)
        if r is not None:
            s, d, _ = road.project(r[r[:, 14] >= 60][::3, 2:5])
            S.append(s)
            D.append(d)
    s, d, n = np.concatenate(S), np.concatenate(D), int(road.length / cell)
    i = np.minimum((s / road.length * n).astype(int), n - 1)
    o = np.argsort(i, kind="stable")
    e = np.searchsorted(i[o], np.arange(n + 1))
    m = np.array([np.median(d[o[a:b]]) if b - a > 5 else np.nan for a, b in zip(e, e[1:])])
    k, at = np.isfinite(m), (np.arange(n) + .5) * road.length / n
    return lambda s: np.interp(np.asarray(s) % road.length, at[k], m[k], period=road.length)


def mounting(circuit, code, a, b, finder, near, usual, reach=12.0, many=32, high=1.11):
    """(tilt, roll, height) of the camera on the car, from pictures all over a stretch that find many points; (…, how many pictures)."""
    from concurrent.futures import ThreadPoolExecutor
    t = np.linspace(a + 1, b - 1, many)
    f = np.array([int(circuit.frame(code, x - float(circuit.late(code, x)))) for x in t])
    with ThreadPoolExecutor(4) as pool:
        P = list(pool.map(lambda x: next(iter(pictures(circuit.video / f"{code}.mp4", int(x), 1, 1)), None), f))
    k = [i for i, p in enumerate(P) if p is not None]
    seen, s0, best = finder.look(np.array([P[i] for i in k])), near(code, t[k]), {}
    finder.hold = np.array([np.inf, np.inf, .15, .03, .01, .08])
    for tilt in (-.015, .01):
        for off in np.arange(-reach, reach + .1, 6.0):
            q = np.column_stack([s0 + off, usual(s0 + off), 0 * s0, 0 * s0 + tilt, 0 * s0, 0 * s0 + high])
            for x in range(0, len(k), 16):
                for i, r in enumerate(finder(tuple(v[x:x + 16] for v in seen), q[x:x + 16])):
                    if r is not None and r[2].sum() >= 30 and r[2].mean() > .6 and r[2].sum() > best.get(x + i, (0,))[0]:
                        best[x + i] = r[2].sum(), tilt + r[4][3], r[4][4], high + r[4][5]
    finder.hold = HOLD
    v = np.array(list(best.values())).reshape(-1, 4)
    return (*(np.median(v[:, 1:], 0) if len(v) > 2 else (np.nan, 0.0, high)), len(v))
