"""A circuit for the game where it has none (Baku): the road, its lines and the walls are the measured ones; the town around it comes from OpenStreetMap
(outlines and heights of buildings, trees, coast; (c) OpenStreetMap contributors, ODbL). Where a wall was not measured, one is drawn on a line between the
measured pieces, never closer than any car drove. Scenery only: no car's place depends on it."""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, maximum_filter1d
from scipy.spatial import cKDTree

QUERY = "scenery/query.txt beside osm.json: buildings, circuit, trees, coastline, parks of the area, from the Overpass API with 'out body geom'"


def world(p):
    """Our map (x, y, z up) in the game's axes."""
    p = np.asarray(p, float)
    return np.column_stack([p[:, 0], p[:, 2], -p[:, 1]])


class Own:
    """Our map is the circuit: a place in the game is the place on the map."""

    def __init__(self, road):
        self.road, L = road, road.line
        k = np.r_[0:len(L), 0]
        self.s, self.p = np.arange(len(L) + 1) * road.length / len(L), L[k]
        soft = np.column_stack([gaussian_filter1d(L[:, j], 3, mode="wrap") for j in (0, 1)])
        t = np.roll(soft, -1, 0) - np.roll(soft, 1, 0)
        self.left = (np.column_stack([-t[:, 1], t[:, 0]]) / np.hypot(*t.T)[:, None])[k]
        self.level = gaussian_filter1d(L[:, 2], 4, mode="wrap")[k]
        self.up = gaussian_filter1d(np.clip(road.up, -.08, .08), 6, mode="wrap")[k]

    def _at(self, s, v):
        s = np.asarray(s, float) % self.road.length
        return np.interp(s, self.s, v) if v.ndim == 1 else np.column_stack([np.interp(s, self.s, v[:, j]) for j in range(v.shape[1])])

    def flat(self, s, d):
        return self._at(s, self.p[:, :2]) + np.asarray(d, float)[:, None] * self._at(s, self.left)

    def __call__(self, s, d):
        q = self.flat(s, np.broadcast_to(d, np.shape(s)))
        return np.column_stack([q[:, 0], -q[:, 1]])

    def height(self, s):
        return self._at(s, self.level)

    def at(self, xz, hint):
        """Height of the road's plane; level beyond 10 m from the line. ``hint`` says which of two passages is meant."""
        q = np.column_stack([xz[:, 0], -xz[:, 1]])
        i = cKDTree(self.p[:-1, :2]).query(q, k=6)[1]
        i = np.take_along_axis(i, np.argmin(np.abs(self.level[i] - np.asarray(hint)[:, None]), 1)[:, None], 1)[:, 0]
        d = np.sum((q - self.p[i, :2]) * self.left[i], 1)
        return self.level[i] + self.up[i] * np.clip(d, -10, 10)


def limits(own, tables, codes, walls, step=2.0, drove=()):
    """(s, left, right, measured left, measured right): walls all round. Unmeasured: between the measured ones, and at least 1.4 m beside every car's middle.
    ``drove``: (car, from, to) s in which a single car was off the usual road (the filmed moments): no wall where it was measured or followed through its own pictures, 4 m beside it."""
    import csv
    import lzma
    L = own.road.length
    n = int(L / step)
    hi, lo = np.full(n, 3.0), np.full(n, -3.0)
    off = {1: np.zeros(n), -1: np.zeros(n)}
    for c in codes:
        with lzma.open(Path(tables) / f"{c}.csv.xz", "rt") as f:
            rows = [r for r in csv.DictReader(f) if (r["basis"] == "measured" or r["camera"] == "own_motion") and r["situation"] != "pit_lane"]
        q = np.array([(float(r["s_m"]), float(r["lateral_offset_m"])) for r in rows])
        t = np.array([float(r["t_s"]) for r in rows])
        for car, a, b in drove:
            for (at, d) in q[(t >= a) & (t <= b)] if car == c else ():
                j = (int(at / step) + np.arange(-6, 7)) % n
                for k in (1, -1):
                    if d * k > 5:
                        off[k][j] = np.maximum(off[k][j], d * k + 4)
        q = q[[r["basis"] == "measured" for r in rows]]
        i = (q[:, 0] / step).astype(int) % n
        for k, better in ((1, hi), (-1, lo)):              # the third widest of each car: one false picture does not move a wall
            o = np.lexsort((-k * q[:, 1], i))
            first = np.searchsorted(i[o], np.arange(n)) + 2
            ok = (first < len(o)) & (i[o][np.minimum(first, len(o) - 1)] == np.arange(n))
            v = q[o[np.minimum(first, len(o) - 1)], 1]
            better[ok] = np.maximum(better[ok], v[ok]) if k == 1 else np.minimum(better[ok], v[ok])
    s = (np.arange(n) + .5) * step
    out, seen, tight = [], [], []
    for v, used, k in ((walls["left"], hi, 1), (walls["right"], lo, -1)):
        g = np.isfinite(v)
        w = np.interp(s, walls["s"][g], v[g], period=L) * k
        near = np.min([np.interp(s, walls["s"], np.where(g, 0., 1.), period=L)], 0) < .5
        need = maximum_filter1d(np.minimum(used * k, 16), 9, mode="wrap") + 1.4
        need = np.maximum(need, maximum_filter1d(off[k], 5, mode="wrap"))
        w = np.maximum(w, need)
        w = np.where(near, w, gaussian_filter1d(w, 5, mode="wrap"))
        out.append(gaussian_filter1d(np.maximum(w, need), 1.5, mode="wrap") * k)
        seen.append(near)
        tight.append(need)
    return (s, *share(own, s, out, tight), *seen)


def share(own, s, walls, need, gap=.5):
    """Where the lap comes back along the same street there is one barrier between the two lanes: their walls may not take more room than there is between the lines.
    ``need``: what the cars used on each side; that is kept."""
    n, L = len(s), own.road.length
    P, step = own.flat(s, 0 * s), L / n
    side = own._at(s, own.left)
    tree, w = cKDTree(P), [np.abs(v).copy() for v in walls]
    for k, sign in ((0, 1), (1, -1)):
        for i, near in enumerate(tree.query_ball_point(P, 32.0)):
            j = np.array(near)
            j = j[np.abs((j - i + n / 2) % n - n / 2) * step > 80]
            v = P[j] - P[i]
            j, v = j[(v @ side[i]) * sign > 2], v[(v @ side[i]) * sign > 2]
            if not len(j):
                continue
            m = np.hypot(*v.T).argmin()
            j, far = j[m], np.hypot(*v[m])
            back = 0 if (P[i] - P[j]) @ side[j] > 0 else 1                 # which wall of the other lane it is
            mine, its = abs(walls[k][i]), abs(walls[back][j])
            if mine + its > far - gap:
                a, b = need[k][i], need[back][j]
                w[k][i] = a + max(far - gap - a - b, 0) * (mine - a) / max(mine - a + its - b, .1) if a + b < far - gap else (far - gap) * a / (a + b)
    return [gaussian_filter1d(v, 1.5, mode="wrap") * sign for v, sign in zip(w, (1, -1))]


def ears(p):
    """Triangles of a simple polygon (counter-clockwise), by cutting ears."""
    n = len(p)
    left, tri = list(range(n)), []
    cross = lambda a, b, c: (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])  # noqa: E731
    while len(left) > 3:
        for k in range(len(left)):
            i, j, m = left[k - 1], left[k], left[(k + 1) % len(left)]
            if cross(p[i], p[j], p[m]) <= 1e-9:
                continue
            q = p[[x for x in left if x not in (i, j, m)]]
            inside = np.ones(len(q), bool)
            for a, b in ((i, j), (j, m), (m, i)):
                inside &= (p[b][0] - p[a][0]) * (q[:, 1] - p[a][1]) - (p[b][1] - p[a][1]) * (q[:, 0] - p[a][0]) >= 0
            if not inside.any():
                tri.append((i, j, m))
                left.pop(k)
                break
        else:
            return tri
    return tri + [tuple(left)]


class Pile:
    """Quads and triangles of one material, cut into meshes the game can take."""

    def __init__(self):
        self.P, self.N, self.U, self.I, self.n = [], [], [], [], 0

    def add(self, P, N, U, tri):
        self.P.append(P), self.N.append(N), self.U.append(U), self.I.append(np.asarray(tri, int).ravel() + self.n)
        self.n += len(P)

    def quads(self, a, b, c, d, n, ua, ub, uc, ud):
        """Rows of quads a b c d, seen from the side ``n`` points to."""
        m = len(a)
        P = np.stack([a, b, c, d], 1).reshape(-1, 3)
        i = np.arange(m)[:, None] * 4
        turn = np.sum(np.cross(b - a, c - a) * n, 1) < 0
        t = np.where(turn[:, None], i + [0, 2, 1, 0, 3, 2], i + [0, 1, 2, 0, 2, 3])
        self.add(P, np.repeat(n, 4, 0), np.stack([ua, ub, uc, ud], 1).reshape(-1, 2), t)

    def meshes(self, name, mat, cell=200.0, **more):
        P, N, U, tri = np.vstack(self.P), np.vstack(self.N), np.vstack(self.U), np.concatenate(self.I).reshape(-1, 3)
        k = np.floor(P[tri[:, 0]][:, [0, 2]] / cell).astype(int)
        out = []
        for q in np.unique(k, axis=0):
            t = tri[(k == q).all(1)]
            for a in range(0, len(t), 18000):
                u, j = np.unique(t[a:a + 18000], return_inverse=True)
                out.append(dict(name=f"{name}_{q[0]}_{q[1]}_{a}", mat=mat, mesh=(P[u], N[u], U[u], j.reshape(-1)), **more))
        return out


def pictures():
    """Plain textures: asphalt, paving, concrete, fence, facades, roofs, sea."""
    import io
    from PIL import Image, ImageDraw
    rng, out = np.random.default_rng(1), {}

    def keep(name, a):
        f = io.BytesIO()
        (a if isinstance(a, Image.Image) else Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))).save(f, "PNG")
        out[name] = f.getvalue()

    def noise(c, much, n=256, soft=0):
        g = rng.normal(0, much, (n, n))
        if soft:
            g = gaussian_filter(g, soft, mode="wrap") * soft
        return np.dstack([c[k] + g for k in range(3)] + [np.full((n, n), 255.)])
    keep("asphalt.png", noise((96, 96, 98), 9) + noise((0, 0, 0), 6, soft=6) * [1, 1, 1, 0])
    keep("paving.png", noise((150, 143, 130), 6))
    keep("grass.png", noise((82, 100, 52), 12))
    keep("roof.png", noise((140, 128, 116), 8))
    keep("sea.png", noise((38, 62, 74), 5, soft=3))
    c = noise((176, 174, 168), 5)
    c[:, :3, :3] *= .55                                   # a joint every block
    c[:14, :, :3] *= .8
    keep("concrete.png", c)
    im = Image.new("RGBA", (1024, 640), (150, 153, 156, 0))     # 4 m by 2.5 m: thin wire, a post and two ropes
    d = ImageDraw.Draw(im)
    for k in range(-1024, 2048, 32):
        d.line((k, 0, k + 1024, 1024), fill=(150, 153, 156, 255), width=1)
        d.line((k + 1024, 0, k, 1024), fill=(150, 153, 156, 255), width=1)
    d.rectangle((0, 0, 18, 640), fill=(120, 123, 126, 255))
    for y in (0, 316, 632):
        d.rectangle((0, y, 1024, y + 6), fill=(130, 133, 136, 255))
    keep("fence.png", im)
    for i, (wall, win) in enumerate((((205, 184, 148), (60, 62, 66)), ((188, 170, 142), (52, 56, 62)), ((214, 203, 182), (70, 74, 80)), ((150, 160, 170), (52, 74, 92)))):
        a = Image.fromarray(noise(wall, 5).astype(np.uint8))
        d = ImageDraw.Draw(a)
        for x in range(0, 256, 64):                          # four windows, two floors
            for y in (0, 128):
                if i == 3:
                    d.rectangle((x + 3, y + 8, x + 60, y + 118), fill=(*win, 255))
                else:
                    d.rectangle((x + 16, y + 26, x + 48, y + 100), fill=tuple(int(v * .8) for v in wall) + (255,))
                    d.rectangle((x + 20, y + 30, x + 44, y + 96), fill=(*win, 255))
                    d.line((x + 32, y + 30, x + 32, y + 96), fill=(*wall, 255), width=2)
        for y in (0, 128):
            d.rectangle((0, y, 256, y + 5), fill=tuple(int(v * .85) for v in wall) + (255,))
        keep(f"facade_{i}.png", a)
    return out


def _osm(path, origin, own):
    """The open map in ours: turned and moved as a whole so that its circuit lies on our road (nothing is stretched). Returns ways, trees, circuit."""
    E = json.loads(Path(path).read_text())["elements"]
    k = np.array([111320 * np.cos(np.radians(origin[0])), 111133])
    flat = lambda g: (np.array([(p["lon"], p["lat"]) for p in g]) - [origin[1], origin[0]]) * k  # noqa: E731
    ring = next(e for e in E if e.get("tags", {}).get("type") == "circuit")
    line = []
    for m in ring["members"]:
        if m.get("geometry") and m["role"] != "pit_lane":
            p = flat(m["geometry"])
            a = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
            q = np.arange(0, a[-1], 3)
            line.append(np.column_stack([np.interp(q, a, p[:, j]) for j in (0, 1)]))
    line, A, best = np.vstack(line), own.p[:-1:3, :2], None
    tree = cKDTree(line)
    for a in np.radians(np.arange(0, 360, 5)):
        R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        t = line.mean(0) - (A @ R.T).mean(0)
        for _ in range(25):
            B = A @ R.T + t
            e, i = tree.query(B)
            w = e < np.percentile(e, 80)
            mx, my = A[w].mean(0), line[i[w]].mean(0)
            U, _, V = np.linalg.svd((A[w] - mx).T @ (line[i[w]] - my))
            R = V.T @ np.diag([1, np.linalg.det(V.T @ U.T)]) @ U.T
            t = my - R @ mx
        e = tree.query(A @ R.T + t)[0]
        if best is None or np.median(e) < best[0]:
            best = np.median(e), np.percentile(e, 95), R, t
    m, e95, R, t = best
    back = lambda p: (p - t) @ R  # noqa: E731
    ways = [(e.get("tags", {}), back(flat(g))) for e in E for g in ([e["geometry"]] if e["type"] == "way" and e.get("geometry") else
            [m["geometry"] for m in e.get("members", []) if m.get("geometry") and m.get("role") == "outer"] if e["type"] == "relation" and "building" in e.get("tags", {}) else [])]
    trees = back(flat([e for e in E if e["type"] == "node" and e.get("tags", {}).get("natural") == "tree"]))
    return ways, trees, (m, e95)


def build(circuit, own, edge, scene_folder, out, tree_from, log=print):
    """Writes the circuit's folder. ``edge``: what ``limits`` says. ``tree_from``: a model whose tree picture is borrowed."""
    from . import ac_film, kn5
    out = Path(out)
    (out / "data").mkdir(parents=True, exist_ok=True)
    (out / "ui").mkdir(exist_ok=True)
    f = circuit.facts["scene"]
    ways, trees, fit = _osm(circuit.work.parent / f["scenery"], f["origin"], own)
    log("open map against our road, turned and moved only: %.1f m (median), 95 %% within %.1f m" % fit, flush=True)
    sea, (s, left, right, *_) = f["sea_m"], edge
    piles = {k: Pile() for k in ("asphalt", "paving", "grass", "roof", "sea", "concrete", "fence", "tree", "facade_0", "facade_1", "facade_2", "facade_3")}
    S = np.r_[s, s[0] + own.road.length]
    W = {1: np.r_[left, left[0]], -1: np.r_[right, right[0]]}
    up3, high = np.array([0, 1., 0]), own.height(S)
    camber = own._at(S, own.up)
    point = lambda d, h: np.column_stack([own.flat(S, d)[:, 0], h, -own.flat(S, d)[:, 1]])  # noqa: E731
    lift = lambda d: high + camber * np.clip(d, -10, 10)  # noqa: E731
    # asphalt from wall to wall, 4 cm below the measured surface
    X = np.linspace(0, 1, 9)
    for a, b in zip(X, X[1:]):
        da, db = (W[-1] * (1 - q) + W[1] * q for q in (a, b))
        A, B = point(da, lift(da) - .04), point(db, lift(db) - .04)
        ua, ub = np.column_stack([A[:, 0], A[:, 2]]) / 3, np.column_stack([B[:, 0], B[:, 2]]) / 3
        piles["asphalt"].quads(A[:-1], B[:-1], B[1:], A[1:], np.tile(up3, (len(S) - 1, 1)), ua[:-1], ub[:-1], ub[1:], ua[1:])
    for k in (1, -1):                                      # concrete 1.1 m high, 0.4 m thick, a fence on it
        q, z = W[k], lift(W[k])
        inner, outer = point(q, z), point(q + .4 * k, z)
        n = -k * own._at(S, own.left)
        n = np.column_stack([n[:, 0], 0 * S, -n[:, 1]])
        run = S / 4
        up = lambda P, h: P + np.array([0, h, 0])  # noqa: E731
        U = lambda v: np.column_stack([run, np.full(len(S), v)])  # noqa: E731
        side = lambda P, h0, h1, nn, pile, v0=1., v1=0.: piles[pile].quads(up(P, h0)[:-1], up(P, h0)[1:], up(P, h1)[1:], up(P, h1)[:-1], nn[:-1], U(v0)[:-1], U(v0)[1:], U(v1)[1:], U(v1)[:-1])  # noqa: E731
        side(inner, -.1, 1.1, n, "concrete")
        side(outer, -.6, 1.1, -n, "concrete")
        A, B = up(inner, 1.1), up(outer, 1.1)
        piles["concrete"].quads(A[:-1], B[:-1], B[1:], A[1:], np.tile(up3, (len(S) - 1, 1)), U(0.3)[:-1], U(0.4)[:-1], U(0.4)[1:], U(0.3)[1:])
        mid = point(q + .2 * k, z)
        side(mid, 1.1, 3.6, n, "fence", 1., 0.)
        side(mid, 1.1, 3.6, -n, "fence", 1., 0.)
    # ground: as high as the nearest road, a little below it; parks green; nothing where the sea is
    L2 = own.p[:-1, :2]
    near, g = cKDTree(L2), 6.0
    lo, hi = L2.min(0) - 450, L2.max(0) + 450
    gx, gy = np.arange(lo[0], hi[0], g), np.arange(lo[1], hi[1], g)
    G = np.stack(np.meshgrid(gx, gy, indexing="ij"), -1)
    e, i = near.query(G.reshape(-1, 2), k=12)
    w = 1 / (e + 4) ** 2
    ground = ((own.level[i] * w).sum(1) / w.sum(1)).reshape(G.shape[:2])
    ground = np.maximum(gaussian_filter1d(gaussian_filter1d(ground, 1.2, axis=0), 1.2, axis=1), sea + 1.0)
    from scipy.interpolate import RegularGridInterpolator
    soil = RegularGridInterpolator((gx, gy), ground, bounds_error=False, fill_value=None)
    away, nr = near.query(G.reshape(-1, 2))
    rel = np.sum((G.reshape(-1, 2) - L2[nr]) * own.left[nr], 1)
    at = nr * own.road.length / len(L2)
    wide = np.where(rel > 0, np.interp(at, s, left, period=own.road.length), -np.interp(at, s, right, period=own.road.length))
    under = np.clip(1.5 * (1 - (np.abs(rel) - wide) / 8), 0, 1).reshape(G.shape[:2]) * (away < 60).reshape(G.shape[:2])
    Z = ground - .08 - 1.2 * under                          # below the road and its walls
    coast = [p for t, p in ways if t.get("natural") == "coastline"]
    water = np.zeros(G.shape[:2], bool)
    if coast:                                             # land lies to the left of a coastline
        a, b = np.vstack([p[:-1] for p in coast]), np.vstack([p[1:] for p in coast])
        c = cKDTree((a + b) / 2).query(G.reshape(-1, 2), k=1)[1]
        v, r = b[c] - a[c], G.reshape(-1, 2) - a[c]
        water = ((v[:, 0] * r[:, 1] - v[:, 1] * r[:, 0]) < 0).reshape(G.shape[:2]) & (away > 45).reshape(G.shape[:2])
    from matplotlib.path import Path as Shape
    park = np.zeros(G.shape[:2], bool)
    for t, p in ways:
        if t.get("leisure") in ("park", "garden") and len(p) > 3:
            park |= Shape(p).contains_points(G.reshape(-1, 2)).reshape(park.shape)
    P = np.dstack([G[..., 0], Z, -G[..., 1]])
    dx, dy = np.gradient(Z, g)
    N = np.dstack([-dx, np.ones_like(Z), dy])
    N /= np.linalg.norm(N, axis=2, keepdims=True)
    idx = np.arange(Z.size).reshape(Z.shape)
    for name, use in (("grass", park & ~water), ("paving", ~park & ~water)):
        c = use[:-1, :-1]
        a, b, c2, d = (idx[u][c] for u in ((slice(None, -1), slice(None, -1)), (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None)), (slice(None, -1), slice(1, None))))
        tri = np.column_stack([a, b, c2, a, c2, d])
        u, j = np.unique(tri, return_inverse=True)
        piles[name].add(P.reshape(-1, 3)[u], N.reshape(-1, 3)[u], P.reshape(-1, 3)[u][:, [0, 2]] / 5, j)
    m = L2.mean(0)
    big = np.array([[-5000, -5000], [5000, -5000], [5000, 5000], [-5000, 5000]]) + m
    q = np.column_stack([big[:, 0], np.full(4, sea), -big[:, 1]])[:, None]
    uv = big[:, None] / 30
    piles["sea"].quads(q[0], q[1], q[2], q[3], up3[None], uv[0], uv[1], uv[2], uv[3])
    rng, used, moved = np.random.default_rng(3), 0, 0
    for t, p in ways:
        if "building" not in t or len(p) < 4:
            continue
        p = p[:-1] if np.allclose(p[0], p[-1]) else p
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
            p = p[::-1]
        closed = np.vstack([p, p[:1]])
        fine = np.vstack([np.linspace(u, v, max(2, int(np.hypot(*(v - u)) / 2))) for u, v in zip(closed, closed[1:])])
        e, i = near.query(fine)
        d = np.sum((fine - L2[i]) * own.left[i], 1)
        a = i * own.road.length / len(L2)
        room = np.where(d > 0, np.interp(a, s, left, period=own.road.length), -np.interp(a, s, right, period=own.road.length)) + 1.0
        deep = np.where(e < 60, room - np.abs(d), -9)
        if deep.max() > 0:                                 # the open map is a few metres off: such a house steps back from the road; one across it is left out
            j = int(deep.argmax())
            if deep.max() > 8 or np.ptp(np.sign(d[e < 30])) > 1:
                moved += 1
                continue
            p = p + own.left[i[j]] * np.sign(d[j]) * deep.max()
            closed = np.vstack([p, p[:1]])
        num = lambda k: float("".join(x for x in str(t.get(k, "")).split(";")[0].split(" ")[0] if x in "0123456789.") or 0)  # noqa: E731, B023
        tall = num("height") or num("building:levels") * 3.3 + 1.5 * (num("building:levels") > 0) or rng.uniform(8, 16)
        base = float(np.min(soil(p))) - .5
        top = base + .5 + min(tall, 200)
        kind = "facade_3" if tall > 45 else f"facade_{rng.integers(3)}"
        a, b = closed[:-1], closed[1:]
        ln = np.hypot(*(b - a).T)
        n = np.column_stack([b[:, 1] - a[:, 1], 0 * ln, b[:, 0] - a[:, 0]]) / np.maximum(ln, 1e-6)[:, None]
        n[:, 2] = (b[:, 0] - a[:, 0]) / np.maximum(ln, 1e-6)       # outwards of a counter-clockwise outline, z turned round
        run = np.r_[0, np.cumsum(ln)] / 12
        hgt = (top - base) / 6.6
        c3 = lambda q, z: np.column_stack([q[:, 0], np.full(len(q), z), -q[:, 1]])  # noqa: E731
        U = lambda r, v: np.column_stack([r, np.full(len(r), v)])  # noqa: E731
        piles[kind].quads(c3(a, base), c3(b, base), c3(b, top), c3(a, top), n, U(run[:-1], hgt), U(run[1:], hgt), U(run[1:], 0), U(run[:-1], 0))
        tri = ears(p)
        if tri:
            piles["roof"].add(c3(p, top), np.tile(up3, (len(p), 1)), p / 5, np.array(tri))
        used += 1
    e, i = near.query(trees)
    keep = e > np.maximum(np.interp(i, np.arange(len(L2)), np.interp(np.arange(len(L2)) * own.road.length / len(L2), s, np.maximum(left, -right), period=own.road.length)) + 1.5, 0)
    T = trees[keep]
    hgt, z = rng.uniform(7, 11, len(T)), soil(T)
    for a in (0, np.pi / 3, 2 * np.pi / 3):
        w = np.array([np.cos(a), np.sin(a)]) * .42
        l, r = T - w * hgt[:, None], T + w * hgt[:, None]
        c3 = lambda q, z: np.column_stack([q[:, 0], z, -q[:, 1]])  # noqa: E731
        one = np.ones(len(T))
        for turn in (1, -1):
            n = np.tile([np.sin(a) * turn, .0, np.cos(a) * turn], (len(T), 1))
            piles["tree"].quads(c3(l, z), c3(r, z), c3(r, z + hgt), c3(l, z + hgt), n, np.column_stack([0 * one, one]), np.column_stack([one, one]), np.column_stack([one, 0 * one]), np.zeros((len(T), 2)))
    tex = pictures()
    src = kn5.load(tree_from[0])["tex"]
    tex["tree.dds"] = src[tree_from[1]]
    mats, meshes = [], []
    look = dict(asphalt=(.17, .13), paving=(.2, .17), grass=(.2, .17), roof=(.22, .2), sea=(.2, .15), concrete=(.2, .18), fence=(.2, .15), tree=(.25, .12))
    for k, pile in piles.items():
        if not pile.n:
            continue
        am, di = look.get(k, (.22, .2))
        cut = k in ("fence", "tree")
        prop = dict(ksAmbient=am, ksDiffuse=di, ksSpecular=.3 if k == "sea" else .02, ksSpecularEXP=60 if k == "sea" else 5, ksEmissive=0, ksAlphaRef=.5 if cut else 0)
        mats.append(dict(name=k, shader="ksTree" if k == "tree" else "ksPerPixelAT" if cut else "ksPerPixel", atest=int(cut), prop=prop, tex=dict(txDiffuse="tree.dds" if k == "tree" else k + ".png")))
        meshes += pile.meshes("1ROAD" if k == "asphalt" else k, len(mats) - 1, **({"shadow": 0} if k in ("asphalt", "sea", "paving", "grass") else {}))
    spots = []
    for k in range(4):                                     # the game wants to know where cars stand
        for n, d in (("AC_START", 0.), ("AC_PIT", 3.)) + ((("AC_HOTLAP_START", 0.),) if k == 0 else ()):
            a = np.array([own.road.length - 30. - 8 * k])
            p, q = own(a, np.array([d]))[0], own(a + 1, np.array([d]))[0]
            y = float(own.height(a)[0]) + (.5 if n != "AC_PIT" else -60)      # the game puts its mechanics beside the pit boxes: not onto the road
            f2 = (q - p) / np.linalg.norm(q - p)
            M = np.eye(4)
            M[0, :3], M[2, :3], M[3, :3] = (f2[1], 0, -f2[0]), (f2[0], 0, f2[1]), (p[0], y, p[1])
            spots.append((f"{n}_{k}", M))
    for n, d, a in (("AC_TIME_0_L", 8., 0.), ("AC_TIME_0_R", -8., 0.)):
        p, M = own(np.array([a]), np.array([d]))[0], np.eye(4)
        M[3, :3] = p[0], float(own.height([a])[0]), p[1]
        spots.append((n, M))
    kn5.write(out / "town.kn5", tex, mats, meshes, empties=spots)
    n = ac_film.road_model(Path(scene_folder), out)
    (out / "models.ini").write_text("".join(f"[MODEL_{k}]\nFILE={m}\nPOSITION=0,0,0\nROTATION=0,0,0\n\n" for k, m in enumerate(("measured_road.kn5", "town.kn5"))))
    (out / "data" / "surfaces.ini").write_text("[SURFACE_0]\nKEY=ROAD\nFRICTION=0.98\nDAMPING=0\nWAV=\nWAV_PITCH=0\nFF_EFFECT=NULL\nDIRT_ADDITIVE=0\nIS_VALID_TRACK=1\nBLACK_FLAG_TIME=0\nSIN_HEIGHT=0\nSIN_LENGTH=0\nIS_PITLANE=0\nVIBRATION_GAIN=0\nVIBRATION_LENGTH=0\n")
    (out / "ui" / "ui_track.json").write_text(json.dumps(dict(name="Baku, measured", description="road from our pictures, town from OpenStreetMap", tags=[], country="Azerbaijan", city="Baku", length="6003", width="", pitboxes="4", run="")))
    log(f"{out.name}: {n} pieces of road, {used} houses ({moved} across the road left out), {len(T)} trees, {sum(len(m['mesh'][3]) for m in meshes) // 3} triangles", flush=True)
