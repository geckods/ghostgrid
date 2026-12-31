"""The faces of the walls beside the road, unrolled: how far away they stand and what is written on them, from the cameras that look forward.
A wall looks the same from nearby and from farther away only if its distance is right; that finds the distance, everywhere and without points on it."""
import numpy as np

from . import street, visual
from .street_flat import project
from .street_map import frame
from .surface import choose

EVERY = 4                                         # frames between pictures; the poses in between are interpolated
STEP = .1                                         # m along the road
HIGH = np.arange(.1, 1.21, .1)                    # m over the road
AWAY = np.arange(1.6, 14.01, .1)                  # m from the reference line that are tried
NEAR, FAR = (1.15, 2.0), (2.0, 3.6)               # views: distance ahead over distance beside


class Line:
    """The reference line at every step, on the card."""

    def __init__(self, road, step=STEP):
        import torch
        s = np.arange(0, road.length - step / 2, step) + step / 2
        at = np.arange(road.n + 1) * road.length / road.n
        per = lambda v: np.interp(s, at, np.r_[v, v[0]])  # noqa: E731
        q = np.roll(road.line, -2, 0) - np.roll(road.line, 2, 0)
        q /= np.hypot(*q[:, :2].T)[:, None]
        q = np.column_stack([per(q[:, k]) for k in range(2)])
        q /= np.hypot(*q.T)[:, None]
        self.s, self.n, self.step, self.origin, self.length = s, len(s), step, road.line.mean(0), road.length
        put = lambda v: torch.from_numpy(np.asarray(v, np.float32)).cuda()  # noqa: E731
        self.p, self.along, self.up = put(np.column_stack([per(road.line[:, k]) for k in range(3)]) - self.origin), put(q), put(per(road.up))

    def places(self, j, away, high):
        """3-D places of cells ``j`` along, ``away`` m to the left, ``high`` m over the road there (tensors that fit each other)."""
        import torch
        a, p = self.along[j], self.p[j]
        return torch.stack(torch.broadcast_tensors(p[..., 0] - a[..., 1] * away, p[..., 1] + a[..., 0] * away, p[..., 2] + self.up[j] * away + high), -1)


def sample(P, w, X, R, C, lens, mask):
    """Brightness of the places ``X`` (n, ...) in the pictures ``P[w]`` (n), nan where hidden or outside; distance along the view."""
    import torch
    n, extra = len(w), [1] * (X.dim() - 2)
    u, v, z = project(X - C.view(n, *extra, 3), R, lens)
    ok = (z > 2) & (u > 1) & (u < visual.W - 2) & (v > 1) & (v < visual.H - 2)
    u, v = u.clamp(0, visual.W - 2), v.clamp(0, visual.H - 2)
    x, y = u.long(), v.long()
    fu, fv = u - x, v - y
    at = w.view(n, *extra) * (visual.W * visual.H) + y * visual.W + x
    F = P.view(-1)
    c = (F[at].float() * (1 - fu) + F[at + 1].float() * fu) * (1 - fv) + (F[at + visual.W].float() * (1 - fu) + F[at + visual.W + 1].float() * fu) * fv
    return torch.where(ok & ~mask.view(-1)[y * visual.W + x], c, torch.nan), z


def between(rows, frames):
    """(centres, rotations) at ``frames`` from recognised pictures at most 0.25 s apart, and which frames have them."""
    i = np.clip(np.searchsorted(rows[:, 1], frames), 1, len(rows) - 1)
    a, b = rows[i - 1], rows[i]
    u = (frames - a[:, 1]) / np.maximum(b[:, 1] - a[:, 1], 1)
    ok = (u >= 0) & (u <= 1) & (b[:, 1] - a[:, 1] <= 12)
    q = a[:, 2:14] * (1 - u[:, None]) + b[:, 2:14] * u[:, None]
    x, _, y = np.linalg.svd(q[:, 3:].reshape(-1, 3, 3))
    return q[:, :3], x @ y, ok


def views(circuit, laps, batch=48):
    """Pictures of recognised laps, in batches: number of the lap, pictures, place, metres to the left, R, centre, lens."""
    import torch
    road = frame(circuit.work)
    put = lambda v: torch.from_numpy(v.astype(np.float32)).cuda()  # noqa: E731
    for n, (code, (first, last), rows) in enumerate(laps):
        lens, count = street.LENSES[circuit.top.get(code, 0)], (last - first) // EVERY + 1
        C, R, ok = between(rows[np.argsort(rows[:, 1])], first + np.arange(count) * EVERY)
        s, d, _ = road.project(C)
        buf, who = [], []
        for k, p in enumerate(visual.pictures(circuit.video / f"{code}.mp4", first, count, EVERY)):
            if ok[k]:
                buf.append(p)
                who.append(k)
            if len(buf) == batch or (buf and k == count - 1):
                yield n, torch.from_numpy(np.array(buf)).cuda(), s[who], put(d[who]), put(R[who]), put(C[who] - road.line.mean(0)), lens
                buf, who = [], []


def _flat(x, n=21):
    """Brightness along the wall against its surroundings: (..., along, height); (values, 1 where known)."""
    import torch
    k = torch.isfinite(x).float()
    v = torch.nan_to_num(x)
    box = lambda q: torch.nn.functional.avg_pool1d(q.transpose(-1, -2).flatten(0, -2)[:, None], n, 1, n // 2)[:, 0].view(*q.shape[:-2], q.shape[-1], q.shape[-2]).transpose(-1, -2)  # noqa: E731
    return ((v - box(v) / box(k).clamp(min=.05)) * k).clamp(-60, 60), k


def build(circuit, many=10, log=print):
    """How far the walls stand from the line (m, left > 0) at every step, how clear that is."""
    import torch
    from scipy.ndimage import median_filter
    road = frame(circuit.work)
    line, laps = Line(road), choose(circuit, many)[0]
    mask = torch.from_numpy(visual.car_mask()).cuda()
    high, away = (torch.from_numpy(v.astype(np.float32)).cuda() for v in (HIGH, AWAY))
    A, H, n = len(AWAY), len(HIGH), line.n
    total, count = (torch.zeros(2, 2, n, A, H, device="cuda") for _ in range(2))          # side, near or far view, along, distance, height
    pool = lambda q: torch.nn.functional.avg_pool1d(q.sum(-1).T[:, None], 61, 1, 30)[:, 0].T  # noqa: E731
    sums = torch.zeros(2, 4, n, A, device="cuda")

    def lap_done():
        """Near against far views of one lap: how a lap lies beside another does not matter then."""
        for side in range(2):
            a, b = (total[side, c] / count[side, c].clamp(min=1) for c in range(2))
            k = ((count[side, 0] > 0) & (count[side, 1] > 0)).float()
            for x, v in enumerate((a * b * k, a * a * k, b * b * k, k)):
                sums[side, x] += pool(v)
        total.zero_()
        count.zero_()
    reach, last = torch.arange(int(3 / STEP), int(36 / STEP), device="cuda"), -1
    for lap, P, s, d, R, C, lens in views(circuit, laps, 16):
        if lap != last:
            if last >= 0:
                lap_done()
            log(f"lap {lap + 1} of {len(laps)}", flush=True)
            last = lap
        i = torch.from_numpy(np.floor(s / STEP).astype(int)).cuda()
        j = (i[:, None] + reach) % n                                          # (pictures, along)
        for side in range(2):
            w = away * (1 - 2 * side)
            c, z = sample(P, torch.arange(len(P), device="cuda"), line.places(j[:, :, None, None], w[None, None, :, None], high), R, C, lens, mask)
            ratio = z[..., :1] / (w[None] - d[:, None]).abs().clamp(min=1.0)[:, None, :, None]          # distance ahead over distance beside
            for cls, (lo, hi) in enumerate((NEAR, FAR)):
                v, k = _flat(torch.where((ratio > lo) & (ratio < hi), c, torch.nan).transpose(1, 2))
                total[side, cls].index_add_(0, j.flatten(), v.transpose(1, 2).flatten(0, 1))
                count[side, cls].index_add_(0, j.flatten(), k.transpose(1, 2).flatten(0, 1))
    lap_done()
    every, walls, clear = int(round(1 / STEP)), np.full((2, n), np.nan), np.zeros((2, n))
    for side in range(2):
        ab, aa, bb, k = sums[side]
        S = ab / (aa * bb + 1.0).sqrt() * (k > .3 * H)
        S = S.cpu().numpy()[::every]                                           # every metre
        # the way along the wall: its distance changes slowly, a gate or a corner costs
        jump = np.minimum(np.abs(AWAY[:, None] - AWAY[None]) / .1 * .04, 1.2)
        D, back = S[0].copy(), []
        for t in range(1, len(S)):
            e = D[None] - jump
            q = e.argmax(1)
            back.append(q)
            D = S[t] + e[np.arange(A), q]
        x = [int(D.argmax())]
        for q in back[::-1]:
            x.append(int(q[x[-1]]))
        x = np.array(x[::-1])
        l, m, r = (S[np.arange(len(S)), np.clip(x + o, 0, A - 1)] for o in (-1, 0, 1))
        w = AWAY[x] + np.where(l - 2 * m + r < -1e-3, .05 * np.clip((l - r) / np.minimum(l - 2 * m + r, -1e-3), -1, 1), 0)
        w = median_filter(w, 5, mode="wrap")
        at = np.arange(len(w)) * every
        walls[side], clear[side] = np.interp(np.arange(n), at, w) * (1 - 2 * side), np.interp(np.arange(n), at, m)
    log(f"walls clear (> .3) at {np.mean(clear[0] > .3):.0%} left, {np.mean(clear[1] > .3):.0%} right", flush=True)
    return dict(s=line.s, away=walls.T, clear=clear.T)


FINE, TALL = .05, np.arange(.025, 1.35, .05)      # m: cells of the sharp faces, along and up


def _full(path, first, count, every):
    """Grey pictures at full size, rows above the car's own nose."""
    import subprocess
    if count * every > 400:
        visual.ahead(path, first, count * every)
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-ss", f"{(first + .5) / 50:.4f}", "-i", str(path), "-frames:v", str(count),
           "-vf", f"select='not(mod(n,{every}))',hwdownload,format=nv12,crop=1920:760:0:0", "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=1920 * 760) as p:
        for _ in range(count):
            b = p.stdout.read(1920 * 760)
            if len(b) < 1920 * 760:
                break
            yield np.frombuffer(b, np.uint8).reshape(760, 1920)


def sharp(circuit, walls, many=8, every=3, batch=32, log=print):
    """The faces of the walls of ``build`` with cells of 5 cm, from the nearest views at full size, every lap laid on the others: (left, right), (cells along, up), bytes, 0 unknown."""
    import torch
    road = frame(circuit.work)
    line, laps = Line(road, FINE), choose(circuit, many)[0]
    n, H, put = line.n, len(TALL), lambda v: torch.from_numpy(np.asarray(v, np.float32)).cuda()
    away = [put(np.interp(line.s, walls["s"], walls["away"][:, k])) for k in range(2)]
    mask = torch.nn.functional.interpolate(torch.from_numpy(visual.car_mask().astype(np.float32))[None, None], size=(1080, 1920))[0, 0, :760].cuda() > .5
    high, reach, faces = put(TALL), torch.arange(int(2.5 / FINE), int(24 / FINE), device="cuda"), []
    for code, (first, last), rows in laps:
        f, cx, cy, q = street.LENSES[circuit.top.get(code, 0)]
        count = (last - first) // every + 1
        C, R, ok = between(rows[np.argsort(rows[:, 1])], first + np.arange(count) * every)
        s, d, _ = road.project(C)
        img, best = torch.zeros(2, n, H, device="cuda"), torch.full((2, n), 1e9, device="cuda")
        for k, p in enumerate(_full(circuit.video / f"{code}.mp4", first, count, every)):
            if not ok[k]:
                continue
            P, j = torch.from_numpy(p.copy()).cuda().float(), (int(s[k] / FINE) + reach) % n
            Rk, Ck = put(R[k]), put(C[k] - line.origin)
            for side in range(2):
                w = away[side][j]
                X = (line.places(j[:, None], w[:, None], high[None]) - Ck) @ Rk.T
                z = X[..., 2].clamp(min=.5)
                a, b = X[..., 0] / z, X[..., 1] / z
                r = f * (1 + q * (a * a + b * b))
                u, v = (r * a + cx) * 1.5 - .5, (r * b + cy) * 1.5 - .5
                ratio = z[:, 0] / (w - float(d[k])).abs().clamp(min=.8)
                fit = torch.where((ratio > 1.0) & (ratio < 3.0) & (u[:, 0] > 2) & (u[:, 0] < 1917) & (v.amax(1) < 757) & (v.amin(1) > 1), (ratio - 1.25).abs(), 1e9)
                m = torch.nonzero(fit < best[side][j])[:, 0]
                if not len(m):
                    continue
                u, v = u[m], v[m]
                x, y = u.long().clamp(0, 1918), v.long().clamp(0, 758)
                fu, fv = u - x, v - y
                c = (P[y, x] * (1 - fu) + P[y, x + 1] * fu) * (1 - fv) + (P[y + 1, x] * (1 - fu) + P[y + 1, x + 1] * fu) * fv
                c = torch.where(mask[y, x], 0., c.clamp(1, 255))
                img[side][j[m]], best[side][j[m]] = c, fit[m]
        faces.append(img.to(torch.uint8).cpu())
        log(f"{code}: {float((img > 0).float().mean()):.0%} of the walls seen", flush=True)
    out, F = [], torch.stack(faces).cuda()                                      # lap, side, along, up
    piece, most = int(12 / FINE), int(1.0 / FINE)
    for side in range(2):
        G = F[:, side].float()
        flat, known = _flat(torch.where(G > 0, G, torch.nan), 41)
        ref = (flat.sum(0) / known.sum(0).clamp(min=1))
        shifts = np.zeros((len(G), n // piece))
        for turn in range(2):
            moved = []
            for lap in range(len(G)):
                c = []
                for o in range(-most, most + 1):
                    a, ka = torch.roll(flat[lap], o, 0), torch.roll(known[lap], o, 0)
                    kk = ka * (ref != 0)
                    cut = lambda v: v[:n // piece * piece].view(-1, piece * H).sum(1)  # noqa: E731
                    c.append(cut(a * ref * kk) / (cut(a * a * kk) * cut(ref * ref * kk) + 1e4).sqrt())
                c = torch.stack(c)                                              # shift, piece
                b = c.argmax(0)
                w = torch.where(c.amax(0) > .3, (b - most).float(), torch.nan).cpu().numpy()
                shifts[lap] = np.nan_to_num(w, nan=0)
                at = (np.arange(n // piece) + .5) * piece
                o = torch.from_numpy(np.round(np.interp(np.arange(n), at, shifts[lap])).astype(int)).cuda()
                i = (torch.arange(n, device="cuda") - o) % n
                moved.append((flat[lap][i], known[lap][i], G[lap][i]))
            ref = sum(m[0] for m in moved) / sum(m[1] for m in moved).clamp(min=1)
        raw = torch.stack([m[2] for m in moved])
        raw = torch.where(raw > 0, raw, torch.nan)
        raw = raw / torch.nanmedian(raw.flatten(2), 2, keepdim=True).values.clamp(min=20) * 90               # laps in sun and in shade
        out.append(torch.nan_to_num(torch.nanmedian(raw, 0).values).clamp(0, 255).to(torch.uint8).cpu().numpy())
        log(f"side {side}: single laps lie {np.median(np.abs(shifts)) * FINE:.2f} m (median) along, 90 % {np.percentile(np.abs(shifts), 90) * FINE:.2f}", flush=True)
    return dict(sharp_left=out[0], sharp_right=out[1], fine=FINE, tall=TALL)


__all__ = ["build", "sharp", "Line", "sample"]
