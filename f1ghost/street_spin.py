"""Where a car goes while it spins. The map knows the road looking forward; a car that has turned round sees what no map picture shows, and is lost (``street.py``). But its
own pictures follow each other fifty times a second: what stands still in them says how the camera moved from one to the next. The way is chained from the last recognised
picture before the spin and to the first ones after it. The road is a plane at a known distance below the camera, which gives the metres.

Unknown per picture: place, heading, and small changes of height, pitch and roll. For every point seen in two pictures two things can be asked: does it lie on the line on which
a thing that stands still must lie (everything: walls, houses, trees), and, if it lies on the road, is it where the road's plane puts it. Cars and marshals that move fit neither and lose their say."""
from pathlib import Path

import numpy as np

from . import street, street_lines, street_map, street_sfm, visual

STEPS = (1, 2, 4, 7, 12, 18, 27, 40, 60, 90, 130, 190)       # pictures apart that are compared
PIXEL = 1.5                                                 # px: usual error of a point
WHEEL, PACE = .4, .2                                        # m/s: usual error of the speed channel; pictures 0.04 s apart share it (3.7 values a second)
LEAN, TILT, HIGH = np.radians(1.2), np.radians(1.2), .03                           # usual change of pitch and roll, and of the camera's height (m)
MOST = 120                                                  # points per picture
FLATNESS = .03                                              # share of its distance by which a point on the road is off the plane
BRAKE = 11.0                                                # m/s2: what tyres can do
DRIFT = .25                                                 # m a second away from recognised pictures: what the closed chains were off by (LAW 1.4 m after 9 s, PIA 2.3 m after 8 s)
LOOSE = 3.0                                                 # m
THIN = .3                                                   # share of sightings that fit below which a link of the chain is called weak
TURN = 20.0                                                 # degrees: a run of recognised pictures facing the same way as the chain is believed even if the chain has drifted
SLIP = .035                                                # radians between where a driving car points and where it goes
BACKWARD = (3, 4, 8, 9)                                      # lenses that look back
BACK = (8, 1.27, 1.0)                                       # a camera that looks back: its lens, degrees upward, m above the road (medians of 15,784 pictures in Monaco)
SECOND = 40                                                 # points a picture needs at the second look
SHARE = .1                                                  # neighbouring points and pictures share their errors: ten count as one


def follow(circuit, code, a, b, until=None, back=False, log=print):
    """Points of all pictures from ``a`` to ``b`` s, 50 a second (at 25 a second the chain broke at impacts: GAS in Baku 14 m off, with all of them 1.3 m), then ten a second to
    ``until``, where the car stands or crawls; and which points are the same in which pairs."""
    import torch
    first = int(round(circuit.frame(code, a - float(circuit.late(code, a)))))
    G, frame = [], []
    for start, n, every in ((first, round((b - a) * 50), 1), (first + round((b - a) * 50), round(((until or b) - b) * 10), 5)):
        g = [x.copy() for x in visual.pictures(circuit.video / f"{code}.mp4", start, n, every, True)] if n > 0 else []
        G, frame = G + g, frame + [start + every * i for i in range(len(g))]
    G, frame = np.stack(G), np.array(frame)
    t = circuit.time(code, frame)
    net, match = visual.Points(1024, visual.rear_mask() if back else None), visual.Matcher(9)
    X = [net(G[i:i + 16]) for i in range(0, len(G), 16)]
    x, d, v = (torch.cat([q[j] for q in X]) for j in range(3))
    P, M = np.array([(i, i + h) for h in STEPS for i in range(len(G) - h)]), []
    for q in range(0, len(P), 16):
        i, j = torch.tensor(P[q:q + 16]).cuda().T
        M.append(match(x[i], d[i], v[i], x[j], d[j], v[j])[0].cpu().numpy())
    M = np.vstack(M)
    log(code, len(G), "pictures; points found again so many pictures later:", {h: int(np.median((M[P[:, 1] - P[:, 0] == h] >= 0).sum(1))) for h in STEPS if h < len(G)}, flush=True)
    return dict(t=t + circuit.late(code, t), frame=frame, xy=x.cpu().numpy() + .5, pairs=P, m=M.astype(np.int16))


def fresh(F, still=.12, moving=2.0):
    """Without pictures the video shows twice while the car moves (the feed hangs for a moment at an impact): they say "no motion" and are wrong."""
    n, one = len(F["t"]), F["pairs"][:, 1] - F["pairs"][:, 0] == 1
    went = np.full(n, np.nan)
    for (i, j), m in zip(F["pairs"][one], F["m"][one]):
        k = np.flatnonzero(m >= 0)
        if len(k) > 50:
            went[j] = np.median(np.hypot(*(F["xy"][i, k] - F["xy"][j, m[k]]).T))
    around = np.array([np.nanmax(np.r_[0, went[max(i - 2, 0):i], went[i + 1:i + 3]]) for i in range(n)])
    keep = ~((went < still) & (around > moving))
    to = np.cumsum(keep) - 1
    q = keep[F["pairs"]].all(1)
    return dict(t=F["t"][keep], frame=F["frame"][keep], xy=F["xy"][keep], pairs=to[F["pairs"][q]], m=F["m"][q]), int((~keep).sum())


def aboard(F, still=1.5, moving=9.0, cell=8):
    """Without the points that ride along (dirt and light on the lens, trim, reflections): they keep their place in the picture while everything else moves. They are found
    again more reliably than anything outside and would hold the car still. (matches, share taken out)"""
    m, xy, stuck = F["m"].copy(), F["xy"], np.zeros(F["xy"].shape[:2], bool)
    where, seen = np.zeros((720 // cell + 1, 1280 // cell + 1)), np.zeros((720 // cell + 1, 1280 // cell + 1))
    at = (xy / cell).astype(int)
    for (i, j), q in zip(F["pairs"], m):
        k = np.flatnonzero(q >= 0)
        if len(k) < 30:
            continue
        went = np.hypot(*(xy[i, k] - xy[j, q[k]]).T)
        if np.median(went) < moving:
            continue
        w = went < still
        stuck[i, k[w]] = stuck[j, q[k[w]]] = True
        np.add.at(where, (at[i, k[w], 1], at[i, k[w], 0]), 1)
        np.add.at(seen, (at[i, k, 1], at[i, k, 0]), 1)
    bad = (where >= 5) & (where > .25 * seen)
    stuck |= bad[at[..., 1], at[..., 0]]
    for n, (i, j) in enumerate(F["pairs"]):
        q = m[n]
        q[stuck[i] | (q >= 0) & stuck[j, np.maximum(q, 0)]] = -1
    return dict(F, m=m), float(1 - (m >= 0).sum() / max((F["m"] >= 0).sum(), 1))


def rays(xy, lens):
    """Directions in the camera (x right, y down, z ahead) of picture points."""
    f, cx, cy, k = street.LENSES[lens]
    u = (xy - [cx, cy]) / f
    r = u.copy()
    for _ in range(4):
        r = u / (1 + k * np.sum(r ** 2, -1, keepdims=True))
    return np.concatenate([r, np.ones(r.shape[:-1] + (1,))], -1)


def _turn(a):
    """Rotations: heading, pitch, roll (..., 3) of the car, to the plane's axes (x ahead at heading 0, y left, z up)."""
    import torch
    c, s = torch.cos(a), torch.sin(a)
    o, i = torch.zeros_like(c[..., 0]), torch.ones_like(c[..., 0])
    Z = torch.stack([c[..., 0], -s[..., 0], o, s[..., 0], c[..., 0], o, o, o, i], -1)
    Y = torch.stack([c[..., 1], o, s[..., 1], o, i, o, -s[..., 1], o, c[..., 1]], -1)
    X = torch.stack([i, o, o, o, c[..., 2], -s[..., 2], o, s[..., 2], c[..., 2]], -1)
    m = lambda q: q.reshape(q.shape[:-1] + (3, 3))  # noqa: E731
    return m(Z) @ m(Y) @ m(X)


def _seen(p, q, ra, r, C, h0):
    """Where (in the camera's plane) the picture with pose ``q`` = (x, y, heading, pitch, roll, height) shows the point that lies in direction ``ra`` of the one with pose ``p``, ``1 / r`` m deep."""
    import torch
    a = _turn(p[2:5]) @ (C @ ra)
    w = (_turn(q[2:5]) @ C).T @ (a + r * torch.stack([p[0] - q[0], p[1] - q[1], p[5] - q[5]]))
    return w[:2] / torch.clamp(w[2], min=.05), w[2]


def _road(p, ra, C, h0):
    """1 / depth of that point if it lies on the road (below 0: above the horizon)."""
    return -(_turn(p[2:5]) @ (C @ ra))[2] / (h0 + p[5])


def solve(F, C, h0, lens, anchors, start, speed, true, drives=-1e9, rounds=25, log=print, seed=0):
    """Poses (n, 6) in the plane's axes: the way that explains best where all points are seen, each at its own unknown distance (eliminated point by point). ``C`` = camera to car,
    ``h0`` = its height; ``anchors``: rows picture, x, y, heading, sigma m, sigma rad; ``start``: first guess of x, y, heading. ``speed``: m/s per picture, only a loose tie
    where ``true`` (wheels lock in a spin). Returns poses, their uncertainty (x, y, heading), share of sightings that fit, points on the road."""
    import torch
    from torch.func import jacfwd, vmap
    rng, dt, f = np.random.default_rng(seed), torch.float64, street.LENSES[lens][0]
    R, n = rays(F["xy"], lens), len(F["t"])
    after = [[] for _ in range(n)]                              # the later pictures each one was compared with
    for (i, j), m in zip(F["pairs"], F["m"]):
        after[i].append((int(j), m))
    refs = np.arange(0, n - 1, 2)
    N, V = MOST, max(map(len, after))
    A, B, W = np.zeros((len(refs), N, 3)), np.zeros((len(refs), N, V, 2)), np.zeros((len(refs), N, V))
    J = np.zeros((len(refs), V), int)
    for k, i in enumerate(refs):
        if not after[i]:
            J[k] = min(i + 1, n - 1)
            A[k, :, 2] = 1
            continue
        M = np.array([m for _, m in after[i]])
        J[k] = after[i][-1][0]
        many = (M >= 0).sum(0)
        o = np.argsort(-(np.minimum(many, 4) + rng.random(len(many))), kind="stable")
        o = o[many[o] >= 2][:N]
        A[k, :len(o)] = R[i, o]
        A[k, len(o):, 2] = 1
        for v, (j, _) in enumerate(after[i]):
            J[k, v] = j
            m = M[v, o]
            W[k, :len(o), v] = m >= 0
            B[k, :len(o), v] = R[J[k, v], np.maximum(m, 0), :2]
    T = lambda x: torch.tensor(x, dtype=dt).cuda()  # noqa: E731
    A, B, W, J, I = T(A), T(B), T(W), torch.tensor(J).cuda(), torch.tensor(refs).cuda()
    C, X = T(C), torch.zeros(n, 6, dtype=dt).cuda()
    X[:, :3] = T(start)
    seen = vmap(vmap(vmap(lambda p, q, a, r: _seen(p, q, a, r, C, h0), (None, 0, None, None)), (None, None, 0, 0)))
    slope = vmap(vmap(vmap(jacfwd(lambda p, q, a, r: _seen(p, q, a, r, C, h0)[0], argnums=(0, 1, 3)), (None, 0, None, None)), (None, None, 0, 0)))
    road = vmap(vmap(lambda p, a: _road(p, a, C, h0), (None, 0)))
    bend = vmap(vmap(jacfwd(lambda p, a: _road(p, a, C, h0)), (None, 0)))
    flat = road(X[I], A)
    rho = torch.where(flat > .02, flat, torch.full_like(flat, .02)).clamp(max=.5)
    an = T(anchors)
    ai, k = an[:, 0].long(), torch.arange(n).cuda()
    prior = T([0, 0, 0, 1 / LEAN ** 2, 1 / LEAN ** 2, 1 / HIGH ** 2])
    smooth = T([0, 0, 0, 1 / (TILT / 2) ** 2, 1 / (TILT / 2) ** 2, 1 / (HIGH / 4) ** 2])
    step_t, speed = T(np.maximum(np.diff(F["t"]), .01)), T(speed)
    true, rolls = T(true.astype(float)), torch.tensor(F["t"][:-1] < drives).cuda()      # while it just drives, nothing else is as good as the channel
    old, damp, best = np.inf, 1e-3, None

    def weights(X, rho, wide):
        s, z = seen(X[I], X[J], A, rho)
        e = (s - B) * f
        w = W * (z > .3) / (1 + (e ** 2).sum(-1) / (PIXEL * wide) ** 2) ** 2 / PIXEL ** 2 * SHARE
        flat = road(X[I], A)
        off = (rho - flat) / (FLATNESS * flat.clamp(min=.03))
        g = (flat > .03) * (W.sum(-1) > 0) / (1 + off ** 2 / wide ** 2) ** 2 * SHARE
        return e, w, flat, off, g
    for it in range(rounds):
        wide = max(1.0, 16.0 * .7 ** it)
        for _ in range(3):                                      # the points first: they are cheap
            e, w, flat, off, g = weights(X, rho, wide)
            _, _, jr = slope(X[I], X[J], A, rho)
            jr = jr * f
            q = 1 / (FLATNESS * flat.clamp(min=.03))
            top = ((w[..., None] * jr * e).sum((-1, -2)) + g * q * off)
            low = (w[..., None] * jr ** 2).sum((-1, -2)) + g * q ** 2 + 1.0
            rho = (rho - (top / low).clamp(-.1, .1)).clamp(-.002, 2.0)
        e, w, flat, off, g = weights(X, rho, wide)
        ja, jb, jr = (x * f for x in slope(X[I], X[J], A, rho))
        jf = bend(X[I], A)
        q = 1 / (FLATNESS * flat.clamp(min=.03))
        K = len(I)
        full = torch.zeros(K, N, V + 1, 2, 6 * (V + 1), dtype=dt).cuda()         # local unknowns: the picture itself, then those it is compared with
        full[:, :, :V, :, :6] = ja
        for v in range(V):
            full[:, :, v, :, 6 * (v + 1):6 * (v + 2)] = jb[:, :, v]
        full[:, :, V, 0, :6] = -jf * q[..., None]                                 # on the road
        ww = torch.cat([w, g[..., None]], -1)[..., None].expand(-1, -1, -1, 2)
        ee = torch.cat([e, torch.stack([off, 0 * off], -1)[:, :, None]], 2)
        rr = torch.cat([jr, torch.stack([q, 0 * q], -1)[:, :, None]], 2)
        full, ww, ee, rr = full.reshape(K, N, -1, 6 * (V + 1)), ww.reshape(K, N, -1), ee.reshape(K, N, -1), rr.reshape(K, N, -1)
        Jw = full * ww[..., None]
        L = torch.einsum("knoa,knob->kab", Jw, full)
        G = torch.einsum("knoa,kno->ka", Jw, ee)
        E = torch.einsum("knoa,kno->kna", Jw, rr)
        D, b = (ww * rr ** 2).sum(-1) + 1.0, (ww * rr * ee).sum(-1)
        L = L - torch.einsum("kna,knb->kab", E / D[..., None], E)
        G = G - torch.einsum("kna,kn->ka", E, b / D)
        ids = (torch.cat([I[:, None], J], 1)[..., None] * 6 + torch.arange(6).cuda()).reshape(K, -1)
        M, r = torch.zeros(36 * n * n, dtype=dt).cuda(), torch.zeros(6 * n, dtype=dt).cuda()
        M.index_add_(0, (ids[:, :, None] * 6 * n + ids[:, None]).reshape(-1), L.reshape(-1))
        r.index_add_(0, ids.reshape(-1), G.reshape(-1))
        M, r = M.reshape(6 * n, 6 * n), r.reshape(n, 6)
        dia = torch.arange(6 * n).cuda().reshape(n, 6)
        M[dia, dia] += prior
        r += prior * X
        d = (X[1:] - X[:-1]) * smooth
        r[1:] += d
        r[:-1] -= d
        M[dia[1:], dia[1:]] += smooth
        M[dia[:-1], dia[:-1]] += smooth
        M[dia[1:], dia[:-1]] -= smooth
        M[dia[:-1], dia[1:]] -= smooth
        u = X[1:, :2] - X[:-1, :2]                                               # no jumps: a car changes its speed by some 30 m/s2 (more at an impact)
        k1, k0 = 1 / step_t[1:], 1 / step_t[:-1]
        c = 1 / (30 * (step_t[1:] + step_t[:-1]) / 2)
        a = (u[1:] * k1[:, None] - u[:-1] * k0[:, None]) * c[:, None]
        parts = ((dia[2:], c * k1), (dia[1:-1], -c * (k1 + k0)), (dia[:-2], c * k0))
        for x, y in parts:
            r[x[:, 0] // 6, :2] += a * y[:, None]
            for x2, y2 in parts:
                for j in (0, 1):
                    M[x[:, j], x2[:, j]] += y * y2
        way = u.norm(dim=1).clamp(min=.005)                                       # as far as the wheels turned, unless they were locked or spinning
        tol = (WHEEL + torch.where(rolls, .025, .07) * speed[:-1]) * step_t
        off_ = (way - speed[:-1] * step_t) / tol
        y = torch.where(rolls, torch.ones_like(off_), 1 / (1 + (off_ / (2 * wide)) ** 2) ** 2) * PACE * true[:-1] * step_t / .04
        n_ = u / way[:, None] / tol[:, None]
        for c, i0 in ((1, dia[1:]), (-1, dia[:-1])):
            r[i0[:, 0] // 6, :2] += c * (y * off_)[:, None] * n_
            for d_, i1 in ((1, dia[1:]), (-1, dia[:-1])):
                for j in (0, 1):
                    for l in (0, 1):
                        M[i0[:, j], i1[:, l]] += c * d_ * y * n_[:, j] * n_[:, l]
        cs, sn = torch.cos(X[:-1, 2]), torch.sin(X[:-1, 2])                      # and while the wheels roll it goes where its nose points, but for the slip of the tyres
        g_ = 1 / (SLIP * way + .01)
        y = PACE * step_t / .04 * rolls
        q = (cs * u[:, 1] - sn * u[:, 0]) * g_
        parts = ((dia[1:, 0], -sn * g_), (dia[1:, 1], cs * g_), (dia[:-1, 0], sn * g_), (dia[:-1, 1], -cs * g_), (dia[:-1, 2], -(cs * u[:, 0] + sn * u[:, 1]) * g_))
        for i0, a0 in parts:
            r[i0 // 6, i0 % 6] += y * a0 * q
            for i1, a1 in parts:
                M[i0, i1] += y * a0 * a1
        z = X[ai, :3] - an[:, 1:4]
        z[:, 2] = torch.atan2(torch.sin(z[:, 2]), torch.cos(z[:, 2]))
        s = torch.stack([an[:, 4], an[:, 4], an[:, 5]], 1)
        y = 1 / s ** 2 / torch.where(an[:, 5:6] > 1, 1., (1 + ((z / s) ** 2).sum(1, keepdim=True) / (9 * wide ** 2)) ** 2)    # a place without a heading was read by itself: always counts
        for c in range(3):
            M[dia[:, c], dia[:, c]] += torch.zeros(n, dtype=dt).cuda().index_add_(0, ai, y[:, c])
        r[:, :3].index_add_(0, ai, y * z)
        M[dia.reshape(-1), dia.reshape(-1)] += 1e-6
        step = -torch.linalg.solve(M, r.reshape(-1)).reshape(n, 6)
        X = X + step
        rho = (rho - ((b + torch.einsum("kna,ka->kn", E, step.reshape(-1)[ids])) / D).clamp(-.1, .1)).clamp(-.002, 2.0)
        big = float(step[:, :3].abs().max())
        if wide == 1.0 and big < 2e-3:
            break
    e, w, flat, off, g = weights(X, rho, 1.0)
    cov = torch.diagonal(torch.linalg.inv(M)).reshape(n, 6)[:, :3].clamp(min=0).sqrt()
    good = ((e ** 2).sum(-1) < 9) * W
    fit = (good.sum((1, 2)) / W.sum((1, 2)).clamp(min=1)).cpu().numpy()
    on = ((off.abs() < 1.5) * (flat > .03) * (W.sum(-1) > 0)).sum(1).cpu().numpy()
    log("rounds %d, last step %.4f; sightings within 3 px %.0f %%, points on the road per picture %.0f" % (it + 1, big, 100 * float(good.sum() / W.sum()), np.median(on)), flush=True)
    return X.cpu().numpy(), cov.cpu().numpy(), np.interp(np.arange(n), refs, fit), np.interp(np.arange(n), refs, on)


def begin(F, C, lens, there, speed, slides_from=-1e9):
    """First guess of the way, starting at ``there`` = (x, y, heading): the turn from the points near the horizon, the way as fast as the speed channel says: along the car while it
    drives, straight on once it has turned by half a radian after ``slides_from`` s."""
    R, n = rays(F["xy"], lens), len(F["t"])
    X, move = np.zeros((n, 3)), np.zeros(3)
    X[0] = there
    near = {}
    for (i, j), m in zip(F["pairs"], F["m"]):
        if j == i + 1:
            near[int(i)] = m
    for i in range(n - 1):
        m = near.get(i, np.zeros(0, int) - 1)
        k = np.flatnonzero(m >= 0)
        a, b = R[i, k] @ C.T, R[i + 1, m[k]] @ C.T                  # in the car's axes
        if len(k) > 20:
            far = a[:, 2] / np.hypot(a[:, 0], a[:, 1]) > -.06        # near the horizon: only the turn shows
            t = np.angle(np.exp(1j * (np.arctan2(a[:, 1], a[:, 0]) - np.arctan2(b[:, 1], b[:, 0]))))
            move[2] = np.median(t[far]) if far.sum() > 10 else move[2]
        if F["t"][i] < slides_from:
            there = (*there[:2], X[i, 2])
        go = there[2] if abs(X[i, 2] - there[2]) > .5 else X[i, 2]
        X[i + 1] = X[i] + [np.cos(go) * speed[i] * (F["t"][i + 1] - F["t"][i]), np.sin(go) * speed[i] * (F["t"][i + 1] - F["t"][i]), move[2]]
    return X


def level(road, s, along=18, side=6):
    """The road around place ``s`` as a plane: (origin, axes 3x3: ahead, left, up), and how far the road is from it (m, 90 %)."""
    g, d = np.meshgrid(np.arange(s - along, s + along + 1, 2.0), np.arange(-side, side + 1, 2.0))
    i = np.round(g.ravel() % road.length / road.length * road.n).astype(int) % road.n
    h = road.h[i]
    p = road.line[i] + np.column_stack([-np.sin(h), np.cos(h), road.up[i]]) * d.ravel()[:, None]
    o = p.mean(0)
    up = np.linalg.svd(p - o)[2][2]
    up *= np.sign(up[2])
    a = np.array([1.0, 0, 0]) - up[0] * up
    a /= np.linalg.norm(a)
    return o, np.array([a, np.cross(up, a), up]), float(np.percentile(np.abs((p - o) @ up), 90))


class Pieces:
    """Where the map was broken and its line made whole (``street_unfold``): each piece of the map with everything recognised in it, turned and moved to where the whole line has it."""

    def __init__(self, circuit, road, reach=40):
        from . import street_unfold
        self.road, self.raw, self.whole, self.reach = road, street_map.frame(circuit.work), street_unfold.load(circuit.work), reach

    def _fit(self, s):
        if not hasattr(self, "all"):
            raw, W = self.raw, self.whole
            g = np.arange(int(raw.length)).astype(float)
            j = W.inside(g)
            on = lambda r, x: np.column_stack([np.interp(x % r.length, r.arc, r.line[:len(r.arc), k], period=r.length) for k in range(2)])  # noqa: E731
            a, b, piece = on(raw, g), on(self.road, W(g)), np.cumsum(np.r_[0, np.diff(j.astype(int)) != 0])
            self.all = np.zeros((len(g), 3))
            for i in np.flatnonzero(~j):
                k = np.flatnonzero((piece == piece[i]) & (np.abs(g - i) <= self.reach))
                if len(k) < 8:
                    j[i] = True
                    continue
                A, B = a[k] - a[k].mean(0), b[k] - b[k].mean(0)
                r = np.angle(np.sum((A[:, 0] - 1j * A[:, 1]) * (B[:, 0] + 1j * B[:, 1])))
                c, q = np.cos(r), np.sin(r)
                self.all[i] = r, *(b[k].mean(0) - np.array([[c, -q], [q, c]]) @ a[k].mean(0))
            self.none = j
        i = np.floor(s % self.raw.length).astype(int) % len(self.none)
        return self.all[i], ~self.none[i]

    def __call__(self, centre, turn=None, s=None):
        """(places, rotations world to camera (n, 9), True where they are in no joint)."""
        if self.whole is None:
            return centre, turn, np.ones(len(centre), bool)
        T, ok = self._fit(self.raw.project(centre)[0] if s is None else s)
        c, q, o = np.cos(T[:, 0]), np.sin(T[:, 0]), 0 * T[:, 0]
        R = np.stack([c, -q, o, q, c, o, o, o, o + 1], 1).reshape(-1, 3, 3)
        out = np.einsum("nij,nj->ni", R, centre) + np.column_stack([T[:, 1:], o])
        return out, None if turn is None else np.einsum("nij,nkj->nik", turn.reshape(-1, 3, 3), R).reshape(-1, 9), ok


def known(circuit, code, a, b, pieces=None):
    """Recognised pictures from ``a`` to ``b`` s as in ``pose``, all headings: t, centre (3), rotation (9), points, lens."""
    from . import street_export
    q = street_export.load(circuit.work.parent / "pose", code, lambda t: circuit.late(code, t))
    q = q[(q[:, 0] >= a) & (q[:, 0] <= b) & (q[:, 14] >= street_export.LEAST)]
    K = np.column_stack([q[:, 0], q[:, 2:14], q[:, 14], q[:, 18]])
    if pieces is not None and len(K):
        K[:, 1:4], K[:, 4:13], ok = pieces(K[:, 1:4], K[:, 4:13])
        K = K[ok]
    return K


def slides(t, v, most=None):
    """Speeds a car can have had when the wheels say ``v``: tyres do not slow it by more than ``most`` m/s2, so where the channel falls faster the wheels are locked and it slides on.
    (speed, True where the channel is to be believed). An impact can stop it sooner; the pictures say so."""
    u, most = v.copy(), most or BRAKE
    for i in range(1, len(v)):
        u[i] = max(v[i], u[i - 1] - most * (t[i] - t[i - 1]))
    return u, u < v + .5


def witnessed(circuit, code, road, a, b, look=BACK):
    """For a car whose camera looks back: places from the car behind (camera ``other_car`` in the tables) as if they were recognised pictures."""
    q = np.load(circuit.work.parent / "spin" / f"seen_{code}.npy")                 # kept by ``lay``: in the tables the chain itself takes their place
    return np.array([_backward(road, t, s % road.length, d, turn, look) for t, s, d, turn in q[(q[:, 0] >= a) & (q[:, 0] <= b)]]).reshape(-1, 15)


def noticed(circuit, code, road, near, look=BACK):
    """Places from another car's pictures whatever the tables make of them: ``near`` = watcher, from, to, farthest m ahead. For a car beside or just ahead of the watcher while the camera of its own looks
    back: no other car is that near. Medians over a third of a second. As ``witnessed``, but the heading is not known."""
    import csv
    who, a, b, far = near
    with open(circuit.work.parent / "street" / f"{who}.csv") as f:
        T = np.array([[float(r[k]) for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad")] for r in csv.DictReader(f) if a - 1 < float(r["t_s"]) < b + 1 and r["basis"] != "gap"])
    got = []
    for d in (circuit.net, *(circuit.work.parent / z for z in ("seen", "pairs", "moments"))):
        for p in Path(d).glob(f"{who}_?????.npz"):
            z = np.load(p)["rows"]
            t = z[:, 1] + circuit.late(who, z[:, 1])
            k = (t >= a) & (t <= b) & (z[:, 2] < far)
            got.append(np.column_stack([t[k], z[k, 2:4]]))
    got = np.vstack(got)
    got = got[np.unique(np.round(got[:, 0], 2), return_index=True)[1]]
    from . import street_check
    from .onboard_merge import CAMERA_LEFT
    from .sightings import REAR
    s, d, y = (np.interp(got[:, 0], T[:, 0], T[:, k]) for k in (1, 2, 3))
    got[:, 1], got[:, 2] = got[:, 1] * street_check.FAR + street_check.ALONG + REAR, got[:, 2] * street_check.LEFT + CAMERA_LEFT       # as in street_seen.readings
    P = np.column_stack([got[:, 0], s + got[:, 1] * np.cos(y) - got[:, 2] * np.sin(y), d + got[:, 2] * np.cos(y) + got[:, 1] * np.sin(y)])
    part = np.floor((P[:, 0] - a) / .33)
    M = np.array([np.median(P[part == i], 0) for i in np.unique(part)])
    return np.array([_backward(road, t, s % road.length, d, 0.0, look) for t, s, d in M]).reshape(-1, 15)


def landed(circuit, code, road, F, look, most=1.2):
    """The camera is switched to the front soon after the last picture of ``F``: the first places recognised then (a third of a second of them), carried back to that picture as far as the speed channel says it drove. As ``witnessed``."""
    import csv
    from . import street_steady
    from .session import Session
    a = F["t"][-1]
    with open(circuit.work.parent / "street" / f"{code}.csv") as f:
        q = np.array([[float(r[k]) for k in ("t_s", "dist_m", "lateral_offset_m")] for r in csv.DictReader(f) if a < float(r["t_s"]) <= a + most + .5 and r["basis"] == "measured" and r["camera"] == "top"])
    if len(q) < 4 or q[0, 0] > a + most:
        return np.zeros((0, 15))
    number = {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}[code]
    t, v = street_steady.channel(circuit.key, number)
    way = np.r_[0, np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(t))]
    go = lambda x: np.interp(x + .35, t, way)  # noqa: E731
    q = q[q[:, 0] < q[0, 0] + .5]
    side = np.polyfit(q[:, 0] - a, q[:, 2], 1)
    s, d = float(np.median(q[:, 1] - go(q[:, 0]) + go(a))) % road.length, float(np.polyval(side, 0))
    turn = np.arctan2(side[0], max(3.0, float(np.interp(a + .35, t, v))))
    return _backward(road, a, s, d, turn, look)[None]


def _backward(road, t, s, d, turn, look):
    """A row as ``known`` gives them, of a camera that looks back, from a place in the tables. The camera's direction is the usual one of those cameras."""
    n, up = len(road.arc), np.radians(look[1])
    p = np.array([np.interp(s, road.arc, road.line[:n, k]) for k in range(3)])
    way = float(np.interp(s, road.arc, np.unwrap(road.h[:n])))
    h = way + turn
    c = p + d * np.array([-np.sin(way), np.cos(way), 0]) + [0, 0, look[2]]
    z = np.array([-np.cos(h) * np.cos(up), -np.sin(h) * np.cos(up), np.sin(up)])           # looks back and a little up
    x = np.array([-np.sin(h), np.cos(h), 0.0])                                              # its right is the car's left
    return np.array([t, *c, *np.vstack([x, np.cross(z, x), z]).ravel(), 20, look[0]], float)


LAMPS = (2.2, .34, 1.0, .8)                                # of the car ahead, m: behind its camera, height of the lamp in the middle, how far apart and how high the two of the wing are


def lamps(circuit, road, own, behind, seen, log=print):
    """A car seen from the car behind by its three lamps: (t, x, y, m the lamps are off) of its camera. ``own``: rows of its own chain (only its heading and how it moves between the pictures
    are used), ``behind``: rows of the watching car's chain, whose tilt comes from its recognised pictures. ``seen``: car, lamps = rows t and x, y in the picture (1280 x 720) of the left, right, middle lamp."""
    from scipy.optimize import least_squares
    T = np.array(seen["lamps"], float)
    K = known(circuit, seen["car"], T[0, 0] - .5, T[-1, 0] + .8, Pieces(circuit, road))
    f, lens = K[:, 4:13].reshape(-1, 3, 3), street.LENSES[int(K[0, 14])]
    down, roll = -np.arcsin(f[:, 2, 2]), np.arcsin(f[:, 0, 2])
    at = lambda R, t: np.array([np.interp(t, R[:, 0], np.unwrap(R[:, j]) if j == 4 else R[:, j]) for j in range(1, 5)])  # noqa: E731

    def off(v):
        out = []
        for t, *q in T:
            p, a = at(behind, t), at(own, t)
            h, d, r = p[3], np.interp(t, K[:, 0], down), np.interp(t, K[:, 0], roll)
            z = np.array([np.cos(h) * np.cos(d), np.sin(h) * np.cos(d), -np.sin(d)])
            x = np.array([np.sin(h), -np.cos(h), 0])
            x = x * np.cos(r) - np.cross(z, x) * np.sin(r)
            e = np.array([np.cos(a[3]), np.sin(a[3])])
            rear, side, floor = a[:2] + v[:2] - LAMPS[0] * e, np.array([-e[1], e[0]]) * v[2] / 2, p[2] - street_sfm.HEIGHT
            for (x0, y0), at_, up in zip(np.reshape(q, (3, 2)), (rear + side, rear - side, rear), (v[3], v[3], LAMPS[1])):
                w = np.vstack([x, np.cross(z, x), z]) @ (np.r_[at_, floor + up] - p[:3])
                out += [lens[0] * w[0] / w[2] + lens[1] - x0, lens[0] * w[1] / w[2] + lens[2] - y0]
        return np.r_[np.array(out) / 3, (v[2] - LAMPS[2]) / .1, (v[3] - LAMPS[3]) / .1]
    m = T[len(T) // 2, 0]
    p, a = at(behind, m), at(own, m)
    x = least_squares(off, [*(p[:2] + 14 * np.array([np.cos(p[3]), np.sin(p[3])]) - a[:2]), *LAMPS[2:]], loss="soft_l1")
    e = float(np.sqrt(np.mean((3 * off(x.x)[:-2]) ** 2)))
    log("seen by %s from %.1f m by its lamps: %.1f m from where its own chain had it; lamps fit within %.1f px" % (seen["car"], np.hypot(*(a[:2] + x.x[:2] - p[:2])), np.hypot(*x.x[:2]), e), flush=True)
    return m, *(a[:2] + x.x[:2]), e


TYRES = (3.4, .80, .71)                                     # m: between the axles, from the middle of the car to that of a tyre, height of a tyre


def beside(circuit, road, rows, seen, lens, log=print):
    """The other way round than ``lamps``: this car stands, another one whose place is known stands in its picture. (t, x, y, heading) of this car from where the tops of two of the other's tyres are.
    ``seen``: car, t, tyres = [[along: -1 rear 1 front, side: 1 left -1 right, x, y in the picture], ...]."""
    from scipy.optimize import least_squares
    from .sightings import REAR
    t, (f, cx, cy, _) = seen["t"], street.LENSES[lens]
    at = lambda R: np.array([np.interp(t, R[:, 0], np.unwrap(R[:, j]) if j == 4 else R[:, j]) for j in range(1, 5)])  # noqa: E731
    other, own = at(np.load(next((circuit.work.parent / "spin").glob(f"{seen['car']}_*.npz")))["rows"]), at(rows)
    e, n = np.array([np.cos(other[3]), np.sin(other[3])]), np.array([-np.sin(other[3]), np.cos(other[3])])
    P = [np.r_[other[:2] + e * ((TYRES[0] if a > 0 else 0) - REAR) + n * b * TYRES[1], TYRES[2] - street_sfm.HEIGHT] for a, b, _, _ in seen["tyres"]]

    def off(v):
        out, (x, y, h, down) = [], v
        z = np.array([np.cos(h) * np.cos(down), np.sin(h) * np.cos(down), -np.sin(down)])
        r = np.array([np.sin(h), -np.cos(h), 0])
        for p, q in zip(P, seen["tyres"]):
            w = np.vstack([r, np.cross(z, r), z]) @ (p - [x, y, 0])
            out += [(f * w[0] / max(w[2], .3) + cx - q[2]) / 8, (f * w[1] / max(w[2], .3) + cy - q[3]) / 8]
        return np.r_[out, (down - np.radians(20.5)) / np.radians(3), (h - own[3]) / .3]
    x = least_squares(off, [*own[:2], own[3], np.radians(20.5)])
    log("beside %s: %.1f m and %.0f degrees from where its own chain had it, camera %.1f degrees down, %.1f px" % (seen["car"], np.hypot(*(x.x[:2] - own[:2])), np.degrees(x.x[2] - own[3]), np.degrees(x.x[3]), 8 * np.sqrt(np.mean(off(x.x)[:-2] ** 2))), flush=True)
    return t, x.x[0], x.x[1], x.x[2]


def wheels(circuit, road, own, seen, log=print):
    """This car in the picture of another one whose place is in the tables, by the tops of its tyres: rows t, x, y. ``own``: rows of its own chain, for the heading (within a few degrees).
    ``seen``: car, marks = [[t, [along: -1 rear 1 front, side: 1 left -1 right, x, y in the picture], ...], ...]."""
    import csv
    from scipy.optimize import least_squares
    from .sightings import REAR
    down = np.radians(seen.get("down", 20))                                   # how far the watcher's camera looks down
    f, cx, cy, _ = street.LENSES[circuit.top.get(seen["car"], 0)]
    with open(circuit.work.parent / "street" / f"{seen['car']}.csv") as g:
        T = np.array([[float(r[k]) for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad")] for r in csv.DictReader(g) if seen["marks"][0][0] - 1 < float(r["t_s"]) < seen["marks"][-1][0] + 1 and r["basis"] != "gap"])
    out = []
    for t, *tyres in seen["marks"]:
        s, d, y = (np.interp(t, T[:, 0], T[:, k]) for k in (1, 2, 3))
        n, s = len(road.arc), s % road.length
        way = float(np.interp(s, road.arc, np.unwrap(road.h[:n])))
        me = np.array([np.interp(s, road.arc, road.line[:n, k]) for k in range(2)]) + d * np.array([-np.sin(way), np.cos(way)])
        h = np.interp(t, own[:, 0], np.unwrap(own[:, 4]))
        a = np.array([np.interp(t, own[:, 0], own[:, k]) for k in (1, 2)])

        def off(v, h=h, tyres=tyres, me=me, look=way + y):
            e, l, res = np.array([np.cos(v[2]), np.sin(v[2])]), np.array([-np.sin(v[2]), np.cos(v[2])]), []
            z = np.array([np.cos(look) * np.cos(v[3]), np.sin(look) * np.cos(v[3]), -np.sin(v[3])])
            r = np.array([np.sin(look), -np.cos(look), 0])
            for along, side, x, y_, *point in tyres:
                up, out_ = point or (TYRES[2], TYRES[1])                              # the top of the tyre, or a point given by its height and distance from the middle of the car
                w = np.vstack([r, np.cross(z, r), z]) @ np.r_[v[:2] + e * ((TYRES[0] if along > 0 else 0) - REAR) + l * side * out_ - me, up - street_sfm.HEIGHT]
                res += [(f * w[0] / max(w[2], .3) + cx - x) / 8, (f * w[1] / max(w[2], .3) + cy - y_) / 8]
            return np.r_[res, (v[3] - down) / np.radians(1.5), (v[2] - h) / .06]
        x = least_squares(off, [*a, h, down], loss="soft_l1")
        log("%.1f: seen by %s, %.1f m from its own chain, heading %.0f degrees off, camera %.1f down, %.1f px" % (t, seen["car"], np.hypot(*(x.x[:2] - a)), np.degrees(x.x[2] - h), np.degrees(x.x[3]), 8 * np.sqrt(np.mean(off(x.x)[:-2] ** 2))), flush=True)
        out.append((t, x.x[0], x.x[1]))
    return out


def passed(circuit, road, own, seen, lens, log=print):
    """The other way round than ``wheels``: this car's camera looks back at a car whose place is in the tables. Rows t, x, y. ``seen``: car, marks = [[t, [along: -1 rear 1 front,
    side: 1 left -1 right, x, y in the picture, m above the road, m from the middle of the car], ...], ...]. The distance comes from how large a tyre is (its top and its hub), so the tilt of the camera is left open."""
    import csv
    from scipy.optimize import least_squares
    from .sightings import REAR
    f, cx, cy, _ = street.LENSES[lens]
    with open(circuit.work.parent / "street" / f"{seen['car']}.csv") as g:
        T = np.array([[float(r[k]) for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad")] for r in csv.DictReader(g) if seen["marks"][0][0] - 1 < float(r["t_s"]) < seen["marks"][-1][0] + 1 and r["basis"] != "gap"])
    out, n = [], len(road.arc)
    for t, *tyres in seen["marks"]:
        s, d, y = (np.interp(t, T[:, 0], T[:, k]) for k in (1, 2, 3))
        way = float(np.interp(s % road.length, road.arc, np.unwrap(road.h[:n])))
        other = np.array([np.interp(s % road.length, road.arc, road.line[:n, k]) for k in range(2)]) + d * np.array([-np.sin(way), np.cos(way)])
        e, l = np.array([np.cos(way + y), np.sin(way + y)]), np.array([-np.sin(way + y), np.cos(way + y)])
        P = [np.r_[other + e * ((TYRES[0] if q[0] > 0 else 0) - REAR) + l * q[1] * q[5], q[4] - street_sfm.HEIGHT] for q in tyres]
        a, h = np.array([np.interp(t, own[:, 0], own[:, k]) for k in (1, 2)]), np.interp(t, own[:, 0], np.unwrap(own[:, 4]))

        def off(v, P=P, tyres=tyres, h=h):
            c, res = v[2] + np.pi, []
            z = np.array([np.cos(c) * np.cos(v[3]), np.sin(c) * np.cos(v[3]), -np.sin(v[3])])
            r = np.array([np.sin(c), -np.cos(c), 0])
            for p, q in zip(P, tyres):
                w = np.vstack([r, np.cross(z, r), z]) @ (p - [v[0], v[1], 0])
                res += [(f * w[0] / max(w[2], .3) + cx - q[2]) / 6, (f * w[1] / max(w[2], .3) + cy - q[3]) / 6]
            return np.r_[res, v[3] / np.radians(4), (v[2] - h) / .03]
        x = least_squares(off, [*(other + e * 6), h, 0.0])
        move = np.array([[np.cos(h), np.sin(h)], [-np.sin(h), np.cos(h)]]) @ (x.x[:2] - a)
        gap = np.array([e, l]) @ (x.x[:2] - other)
        log("%.2f: %.1f m ahead of %s and %.1f m to its left; that is %.1f m ahead and %.1f left of its own chain; heading %.1f degrees off, camera %.1f down, %.1f px" % (
            t, gap[0], seen["car"], gap[1], *move, np.degrees(x.x[2] - h), np.degrees(x.x[3]), 6 * np.sqrt(np.mean(off(x.x)[:-2] ** 2))), flush=True)
        out.append((t, x.x[0], x.x[1]))
    return out


def sighted(circuit, road, own, behind, seen):
    """Rows t, x, y: where the line of sight from the car behind passes nearest to where its own chain has the car. Only the direction is taken from the picture (``far``: rows t, x of
    the middle of the car's rear), so along the road it is where its own motion puts it."""
    out = []
    K = known(circuit, seen["car"], behind[0, 0], behind[-1, 0], Pieces(circuit, road))
    lens, down = street.LENSES[int(K[0, 14])], float(np.median(-np.arcsin(K[:, 12])))
    for t, x in seen.get("far", []):
        p, a = (np.array([np.interp(t, R[:, 0], np.unwrap(R[:, j]) if j == 4 else R[:, j]) for j in (1, 2, 4)]) for R in (behind, own))
        h = p[2] - np.arctan((x - lens[1]) / lens[0] * np.cos(down))                # far away, so at the horizon: the axis is tilted by ``down``
        e = np.array([np.cos(h), np.sin(h)])
        out.append((t, *(p[:2] + e * ((a[:2] - p[:2]) @ e))))
    return out


def chain(circuit, code, road, F, sure, more=None, log=print, both=True, slides_from=-1e9, spots=(), nose=.02, guess=None):
    """The way through ``F``'s pictures. ``sure``: [(from, to)] s in which recognised pictures are believed from the start; others only if they lie where the chain arrives by itself. ``more``: recognised pictures from a second look (``again``), used instead of those.
    Returns rows t, place in the map (3), heading in the map, uncertainty (m), points that fit, and the check: how far the chain is from recognised pictures it was not told."""
    F, twice = fresh(F)
    F, ride = aboard(F)
    K = more if more is not None else known(circuit, code, F["t"][0] - .05, F["t"][-1] + .05, Pieces(circuit, road))
    lens = int(np.bincount(K[:, 14].astype(int)).argmax())
    K = K[K[:, 14] == lens]
    trust = np.any([(K[:, 0] >= a) & (K[:, 0] <= b) for a, b in sure], 0)
    s = road.project(K[trust][-1:, 1:4])[0][0]
    o, P, rough = level(road, s)
    where = (K[:, 1:4] - o) @ P.T
    turn = np.einsum("ij,nkj->nik", P, K[:, 4:13].reshape(-1, 3, 3))                 # camera to plane
    head = np.arctan2(turn[:, 1, 2], turn[:, 0, 2]) + (np.pi if lens in BACKWARD else 0)
    c, d = np.cos(-head), np.sin(-head)
    Z = np.zeros((len(K), 3, 3))
    Z[:, 0, 0], Z[:, 0, 1], Z[:, 1, 0], Z[:, 1, 1], Z[:, 2, 2] = c, -d, d, c, 1
    near = trust & (np.abs(road.project(K[:, 1:4])[0] - s) < 25)
    u, _, v = np.linalg.svd(np.median((Z @ turn)[near], 0))
    C, h0 = u @ np.diag([1, 1, np.linalg.det(u @ v)]) @ v, float(np.median(where[near, 2]))
    log("%s: road within %.2f m of a plane; camera %.2f m above it; lens %d; %d recognised pictures, %d believed; %d repeated pictures and %.0f %% of the points, which ride along, left out" % (code, rough, h0, lens, len(K), trust.sum(), twice, 100 * ride), flush=True)
    at = np.abs(F["t"][:, None] - K[:, 0]).argmin(0)
    A = np.column_stack([at, where[:, :2], np.unwrap(head), np.hypot(.12, 6.5 / K[:, 13]) * 1.5, np.where(np.isin(K[:, 0], spots), 9., nose)])      # ``spots``: times of rows that are places without a heading
    from . import street_steady
    from .session import Session
    number = {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}[code]
    v = np.interp(F["t"] + .35, *street_steady.channel(circuit.key, number, circuit.facts.get("speed_dies", {}).get(code)))
    last = np.searchsorted(F["t"], max(K[trust, 0].max(), slides_from))             # before the spin the brakes are the driver's: hard, but the wheels turn
    true = np.ones(len(v), bool)
    if last < len(v):
        v[last:], true[last:] = slides(F["t"][last:], v[last:])
    first = np.flatnonzero(trust)[0]
    X = begin(F, C, lens, A[first, 1:4], v, slides_from) if guess is None else guess(o, P)
    X[:, :2] += A[first, 1:3] - X[int(A[first, 0]), :2]
    q = np.unique(A[trust, 0], return_index=True)                                  # through the believed pictures, then on from the last one
    i, m, y = np.arange(len(X)), q[0].astype(int), A[trust][q[1]]
    X += np.column_stack([np.interp(i, m, y[:, k] - X[m, k - 1]) for k in (1, 2, 3)])
    Y, dev, fit, on = solve(F, C, h0, lens, A[trust], X, v, true, slides_from, log=log)
    e = np.column_stack([np.hypot(*(Y[at, :2] - where[:, :2]).T), np.degrees(np.abs(np.angle(np.exp(1j * (Y[at, 2] - head)))))])
    log("recognised pictures against the chain that was not told of them (t: m, degrees):", " ".join(f"{t:.1f}:{x:.1f},{y:.0f}" for t, (x, y) in zip(K[~trust, 0], e[~trust])), flush=True)
    off = where[:, :2] - Y[at, :2]
    later = np.abs(K[:, 0] - K[trust, 0].max())
    end = K[trust, 0].max()
    weak = np.array([np.sum((fit < THIN) & (F["t"] > end) & (F["t"] < t)) > 1 for t in K[:, 0]])      # an impact in between: smoke, another car all over the picture
    run = np.array([np.sum((np.hypot(*(off - o).T) < 1.5) & (np.abs(K[:, 0] - t) < 2) & (e[:, 1] < TURN + 5 * weak)) for o, t in zip(off, K[:, 0])])
    more = trust | (e[:, 1] < 8) & (e[:, 0] < 1 + .15 * later) | (e[:, 1] < TURN + 5 * weak) & (e[:, 0] < 1.5 + .6 * later + 12 * weak) & (run >= 5)
    out = dict(first=(Y, dev, fit, on), e=e, K=K, trust=trust, more=more, origin=o, axes=P, h0=h0, lens=lens, at=at, t=F["t"])
    if both and (more & ~trust).any():
        Y, dev, fit, on = solve(F, C, h0, lens, A[more], Y[:, :3], v, true, slides_from, log=log)
        out["left"] = np.hypot(*(Y[at, :2] - where[:, :2]).T)
    flat = np.column_stack([Y[:, :2], Y[:, 5] + h0]) @ P + o
    ahead = np.column_stack([np.cos(Y[:, 2]), np.sin(Y[:, 2]), 0 * Y[:, 2]]) @ P
    got = F["t"][np.unique(A[more, 0].astype(int))]                                # beyond a weak link that no recognised picture bridges the place may be off by metres
    loose = np.array([any(((F["t"][j] > a) & (F["t"][j] < t)) for j in np.flatnonzero(fit < THIN)) if not (got >= t).any() and (a := got.max()) else False for t in F["t"]])
    out["loose"] = loose
    away = np.abs(F["t"][:, None] - got).min(1)                                    # s from the nearest recognised picture
    out["rows"] = np.column_stack([F["t"], flat, np.arctan2(ahead[:, 1], ahead[:, 0]), np.sqrt(dev[:, 0] ** 2 + dev[:, 1] ** 2 + (DRIFT * np.minimum(away, 8)) ** 2 + (LOOSE * loose) ** 2), fit, on])
    return out


def again(circuit, code, road, F, rows, lens, step=5, most=24, log=print):
    """Recognises pictures once more, now that the chain says roughly where the car is and which way it looks: with ``most`` map pictures taken near there that look the same way (from
    another part of the lap if need be) instead of the two beside its place on the lap. Finds 3 to 5 times as many points and a car turned by up to 65 degrees. Rows as ``known``."""
    import torch
    pm, net, match = street.PictureMap(circuit.work / "points.npz"), visual.Points(1024), visual.Matcher(9)
    pieces, out = Pieces(circuit, road), []
    there, way, ok = np.asarray(pm.centre, float), pieces.raw.heading(pm.s), np.ones(len(pm.s), bool)
    if pieces.whole is not None:
        way = way + pieces._fit(pm.s)[0][:, 0]
        there, _, ok = pieces(there, s=pm.s)
    k = np.flatnonzero(np.r_[True, np.diff(F["frame"] // step) > 0])
    k = k[np.abs(F["t"][k][:, None] - rows[:, 0]).min(1) < .05]
    G = {f: g.copy() for f, g in zip(range(F["frame"][k[0]], F["frame"][k[-1]] + 1), visual.pictures(circuit.video / f"{code}.mp4", F["frame"][k[0]], F["frame"][k[-1]] - F["frame"][k[0]] + 1, 1, True)) if f in set(F["frame"][k])}
    for i in k:
        if F["frame"][i] not in G:
            continue
        t, w = F["t"][i], rows[np.abs(rows[:, 0] - F["t"][i]).argmin()]
        off, turn = there[:, :2] - w[1:3], np.degrees(np.abs(np.angle(np.exp(1j * (way - w[4])))))
        far = np.hypot(*off.T)
        o = np.argsort(far / 40 + turn / 25 + np.maximum(0, off @ [np.cos(w[4]), np.sin(w[4])]) / 20)[:most]
        o = o[(far[o] < 120) & (turn[o] < 60) & ok[o]]
        if len(o) < 3:
            continue
        x, d, v = net(G[F["frame"][i]][None])
        r = torch.from_numpy(o).cuda()
        m = match(x.expand(len(o), -1, -1), d.expand(len(o), -1, -1), v.expand(len(o), -1), pm.kp[r], pm.de[r], pm.sc[r])[0].cpu().numpy()
        P, Q = [], []
        for n, j in enumerate(o):
            q = np.flatnonzero(m[n] >= 0)
            X = pm.xyz[j][m[n][q]]
            P.append(x[0].cpu().numpy()[q][np.isfinite(X[:, 0])] + .5), Q.append(X[np.isfinite(X[:, 0])])
        P, Q = np.vstack(P), np.vstack(Q)
        got = street.solve(P, Q, lens) if len(P) >= 40 else None
        if got is not None:
            out.append((t, *got[1], *got[0].ravel(), len(np.unique(P[got[2]], axis=0)), lens))
    out = np.array(out).reshape(-1, 15)
    if len(out):
        out[:, 1:4], out[:, 4:13], ok = pieces(out[:, 1:4], out[:, 4:13])
        out = out[ok]
    log("%s: looked again at %d pictures with the map pictures that look the same way: %d recognised, median %d points" % (code, len(k), len(out), np.median(out[:, 13]) if len(out) else 0), flush=True)
    return out


def _from(rows):
    """First guess for ``chain``: the rows of an earlier one."""
    def guess(o, P):
        ahead = np.column_stack([np.cos(rows[:, 4]), np.sin(rows[:, 4]), 0 * rows[:, 4]]) @ P.T
        return np.column_stack([((rows[:, 1:4] - o) @ P.T)[:, :2], np.unwrap(np.arctan2(ahead[:, 1], ahead[:, 0]))])
    return guess


def run(circuit, road, only=None, log=print):
    """All spins listed for the race (``spins`` in sessions/<race>.json: car, from, to, until, sure) into ``spin/<car>_<from>.npz``."""
    out = circuit.work.parent / "spin"
    out.mkdir(exist_ok=True)
    for q in circuit.facts.get("spins", []):
        if only and q["car"] not in only:
            continue
        F = follow(circuit, q["car"], q["from"], q["to"], q.get("until"), q.get("back", False), log)
        if q.get("back"):
            look, sure = tuple(q.get("look", BACK)), [q["sure"], *q.get("also", [])]
            K = np.vstack([witnessed(circuit, q["car"], road, *w, look) for w in sure])
            if q.get("then_front"):
                K, sure = np.vstack([K, landed(circuit, q["car"], road, F, look)]), [*sure, (F["t"][-1], F["t"][-1])]
            near = [noticed(circuit, q["car"], road, w, look) for w in q.get("near", [])]
            free = [t for w in near for t in w[:, 0]] + ([F["t"][-1]] if q.get("then_front") else [])
            K, sure = np.vstack([K, *near]), [*sure, *((t, t) for t in free)]
            told = dict(more=K, log=log, both=False, slides_from=q.get("drives_until", -1e9), nose=q.get("nose", .02))
            guess = None
            if free:                                                               # first told of the beginning only, then of the rest, from there: far ahead a first guess is too wrong
                got = chain(circuit, q["car"], road, F, sure[:1], **told)
                e = got["e"][~got["trust"]]
                log("%s: told only of the first %.1f s it is off by %.1f m, %.0f degrees at the end" % (q["car"], sure[0][1] - sure[0][0], *e[np.argmax(got["K"][~got["trust"], 0])]), flush=True)
                guess = _from(got["rows"])
            got = chain(circuit, q["car"], road, F, sure, spots=free, guess=guess, **told)
            if any(q.get(z) for z in ("seen", "wheels", "passed", "lines")):       # by the car behind, or that car by this one
                behind = np.load(next(out.glob(f"{q['seen']['car']}_*.npz")))["rows"] if q.get("seen") else None
                for _ in range(2):
                    own = got["rows"]
                    spots = [*sighted(circuit, road, own, behind, q["seen"]), lamps(circuit, road, own, behind, q["seen"], log)[:3]] if q.get("seen") else []
                    spots += wheels(circuit, road, own, q["wheels"], log) if q.get("wheels") else []
                    spots += passed(circuit, road, own, q["passed"], look[0], log) if q.get("passed") else []
                    spots += street_lines.across(circuit, q["car"], road, own, *q["lines"], log=log) if q.get("lines") else []
                    spots.sort()
                    log("its places by those sightings, m from its own chain:", " ".join("%.2f:%.1f" % (t, np.hypot(x - np.interp(t, own[:, 0], own[:, 1]), y - np.interp(t, own[:, 0], own[:, 2]))) for t, x, y in spots), flush=True)
                    new = np.repeat(K[-1:], len(spots), 0)
                    for w, (t, x, y) in zip(new, spots):
                        turn = np.interp(t, own[:, 0], np.unwrap(own[:, 4])) - np.arctan2(-w[11], -w[10])
                        w[4:13] = (w[4:13].reshape(3, 3) @ np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])).ravel()
                        w[:4] = t, x, y, 0
                        w[3] = np.interp(road.project(w[None, 1:4])[0][0] % road.length, road.arc, road.line[:len(road.arc), 2]) + look[2]
                    times = [t for t, _, _ in spots]
                    got = chain(circuit, q["car"], road, F, [*sure, *((t, t) for t in times)], spots=[*free, *times], guess=None if q.get("seen") else _from(own), **dict(told, more=np.vstack([K, new])))
            k = got["rows"][:, 0] >= q.get("keep", -1e9)                          # before that it crosses joints of the map, whose shape is not known there
            np.savez_compressed(out / f"{q['car']}_{int(q['from']):05d}.npz", rows=got["rows"][k], sure=np.zeros(1), told=K[:, 0], off=got["e"], loose=got["loose"][k], first=got["first"][0][k], blind=got["rows"][k])
            continue
        got = chain(circuit, q["car"], road, F, [q["sure"], *q.get("also", [])], log=log, slides_from=q.get("drives_until", -1e9), nose=q.get("nose", .02))
        K = again(circuit, q["car"], road, F, got["rows"], got["lens"], log=log)
        K = K[K[:, 13] >= SECOND]
        s, d, h = road.project(K[:, 1:4])
        K = K[np.abs(h - got["h0"]) < .2 + .03 * np.maximum(0, np.abs(d) - 4)]
        first = got
        got = chain(circuit, q["car"], road, F, [q["sure"], *q.get("also", [])], more=K, log=log, slides_from=q.get("drives_until", -1e9), nose=q.get("nose", .02))
        if q.get("beside") or q.get("wheels"):                                     # places from other cars, standing in its pictures or it in theirs
            own = got["rows"]
            if q.get("beside"):
                spots = [beside(circuit, road, own, q["beside"], got["lens"], log)]
            else:
                spots = [(*w, np.interp(w[0], own[:, 0], np.unwrap(own[:, 4]))) for w in wheels(circuit, road, own, q["wheels"], log)]
            new = np.repeat(K[-1:], len(spots), 0)
            for w, (t, x, y, h) in zip(new, spots):
                turn = h - np.arctan2(w[11], w[10])
                w[4:13] = (w[4:13].reshape(3, 3) @ np.array([[np.cos(turn), np.sin(turn), 0], [-np.sin(turn), np.cos(turn), 0], [0, 0, 1]])).ravel()
                w[:4] = t, x, y, 0
                w[3] = np.interp(road.project(w[None, 1:4])[0][0] % road.length, road.arc, road.line[:len(road.arc), 2]) + got["h0"]
            times = [t for t, *_ in spots]
            got = chain(circuit, q["car"], road, F, [q["sure"], *q.get("also", []), *((t, t) for t in times)], more=np.vstack([K, new]), log=log, both=False, slides_from=q.get("drives_until", -1e9), nose=q.get("nose", .02), spots=times)
        K, more, trust = got["K"], got["more"], got["trust"]
        t, dt = K[more & ~trust, 0], K[more & ~trust, 0] - K[trust, 0].max()
        if len(t):
            e = got["e"][more & ~trust]
            log("%s: %d recognised pictures after %.1f to %.1f s without any; the chain not told of them was off by %.1f m, %.0f degrees (median)" % (q["car"], len(t), dt.min(), dt.max(), *np.median(e, 0)), flush=True)
        np.savez_compressed(out / f"{q['car']}_{int(q['from']):05d}.npz", rows=got["rows"], sure=K[more, 0], told=K[trust, 0], off=got["e"][more], loose=got["loose"], first=got["first"][0], blind=first["rows"])


def exact(road, p, near):
    """(s, d) with line(s) + d * left(s) = p, from the rough ones of ``Road.project``: far beside the road the direction of the line at the nearest vertex is not good enough."""
    n = len(road.arc)
    at = lambda s: np.column_stack([np.interp(s % road.length, road.arc, road.line[:n, k], period=road.length) for k in range(2)])  # noqa: E731
    way = np.unwrap(road.h[:n])
    turn = 2 * np.pi * np.round((way[-1] - way[0]) / 2 / np.pi)
    head = lambda s: np.interp(s % road.length, np.r_[road.arc, road.length], np.r_[way, way[0] + turn])  # noqa: E731
    s, d = (np.array(x, float) for x in near)
    for _ in range(12):
        h = head(s)
        e = p[:, :2] - at(s)
        along = e[:, 0] * np.cos(h) + e[:, 1] * np.sin(h)
        d = -e[:, 0] * np.sin(h) + e[:, 1] * np.cos(h)
        s = s + np.clip(along / np.maximum(1 - np.angle(np.exp(1j * (head(s + 1) - head(s - 1)))) / 2 * d, .5), -3, 3)
    return s, d, head(s)


def lay(circuit, tabs, road, near=.13, join=.6, back=True):
    """Puts the chained ways into the tables: ``inferred``, camera ``own_motion``; ``measured`` where a recognised picture is within ``near`` s. At both ends the two ways of
    knowing the place are led into each other over ``join`` s. {car: samples}. ``back`` False: not yet those whose camera looks back, as they are to be seen by the cars behind first;
    what those saw is kept in ``spin/seen_<car>.npy``, for ``witnessed``."""
    from .street_export import CAMERAS
    from .onboard_merge import CAMERA_LEFT
    done = {}
    for q in circuit.facts.get("spins", []):
        f, r = circuit.work.parent / "spin" / f"{q['car']}_{int(q['from']):05d}.npz", tabs.get(q["car"])
        if q.get("back") and not back:
            continue
        if q.get("back") and r is not None:
            k = (r["t"] >= q["from"] - 5) & (r["t"] <= q["to"] + 5) & (r["cam"] == CAMERAS.index("other_car")) & (r["basis"] != "gap")
            f.parent.mkdir(exist_ok=True)
            np.save(f.parent / f"seen_{q['car']}.npy", np.column_stack([r[x][k] for x in ("t", "s", "d", "yaw")]).astype(float))
        if r is None or not f.exists():
            continue
        z = np.load(f)
        R, sure = z["rows"], z["sure"]
        P = R[:, 1:4] - CAMERA_LEFT * np.column_stack([-np.sin(R[:, 4]), np.cos(R[:, 4]), 0 * R[:, 4]])
        s, d, h = exact(road, P, road.project(P)[:2])
        yaw = np.unwrap(np.angle(np.exp(1j * (np.unwrap(R[:, 4]) - np.unwrap(h)))))
        yaw -= 2 * np.pi * np.round(yaw[0] / 2 / np.pi)
        i = np.flatnonzero((r["t"] >= R[0, 0]) & (r["t"] <= R[-1, 0]))
        t = r["t"][i]
        at = lambda v: np.interp(t, R[:, 0], v)  # noqa: E731, B023
        s = np.unwrap(s, period=road.length)
        new = dict(s=at(s), d=at(d), yaw=at(yaw))
        new["s"] += np.round((r["s"][i[0]] - new["s"][0]) / road.length) * road.length
        w = np.clip(np.minimum(t - R[0, 0], np.where(sure.max() > R[-1, 0] - 1.5, R[-1, 0] - t, 9)) / join, 0, 1)      # a car that stands at the end is led into nothing
        w = np.where(r["basis"][i] == "gap", 1, w)
        for k, v in new.items():
            old = r[k][i]
            if k == "yaw":
                old = old + 2 * np.pi * np.round((v - old) / 2 / np.pi)
            r[k][i] = np.where(np.isfinite(old), v * w + np.nan_to_num(old) * (1 - w), v)
        seen = np.abs(t[:, None] - sure).min(1) <= near
        r["basis"][i] = np.where(seen, "measured", "inferred")
        r["reason"][i], r["cam"][i], r["sigma"][i], r["points"][i] = "", np.where(seen, 0, CAMERAS.index("own_motion")), np.maximum(at(R[:, 5]), .12), np.nan
        done[q["car"]] = len(i)
    return done
