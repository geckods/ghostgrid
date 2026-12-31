"""The reconstruction as something to look at: the circuit's and a car's own models from the installed Assetto Corsa (read only), the cars from our
tables, written as plain files for the three.js page in ``web/``. For the picture only, places are smoothed (``smooth``) and gaps are bridged and marked
as such; the tables are not touched. The models belong to their makers and are not kept in this repository."""
import csv
import io
import json
import lzma
import re
import struct
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.linalg import solveh_banded
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, median_filter
from scipy.spatial import cKDTree

from . import kn5

AC = Path("/mnt/data/SteamLibrary/steamapps/common/assettocorsa/content")
RATE = 25                                                 # samples a second of the cars in the scene
CAMERA = -.15                                             # m: where our camera sits in the car model, forward of its origin
TEXTURES = ("txDiffuse", "txNormal", "txMask", "txDetailR", "txDetailG", "txDetailB", "txDetailA", "txDetail", "txMaps")


def image(raw):
    """A dds, png or jpg texture as a picture."""
    if raw[:4] == b"DDS ":
        h, w = struct.unpack("<2I", raw[12:20])
        flags, four, bits, *mask = struct.unpack("<I4s5I", raw[80:108])
        if not flags & 4:                                 # plain pixels
            n = bits // 8
            a = np.frombuffer(raw, np.uint8, w * h * n, 128).reshape(h, w, n).astype(np.uint32)
            v = sum(a[:, :, i] << (8 * i) for i in range(n))
            out = [((v & m) >> (m & -m).bit_length() - 1) * 255 // (m >> (m & -m).bit_length() - 1) if m else None for m in mask]
            ch = [np.zeros((h, w)) if c is None else c for c in out[:3]] + ([out[3]] if out[3] is not None and flags & 1 else [])
            if out[1] is None and out[2] is None:
                ch[1] = ch[2] = ch[0]
            return Image.fromarray(np.dstack(ch).astype(np.uint8))
    im = Image.open(io.BytesIO(raw))
    im.load()
    return im if im.mode in ("RGB", "RGBA") else im.convert("RGBA")


def _texture(args):
    raw, path, most = args
    try:
        im = image(raw)
    except Exception as e:                                # noqa: BLE001 a texture we cannot read is only a plain surface
        return path.name, f"unreadable: {e}"
    if max(im.size) > most:
        im = im.resize([max(1, round(v * most / max(im.size))) for v in im.size], Image.LANCZOS)
    alpha = im.mode == "RGBA" and np.asarray(im)[:, :, 3].min() < 250
    (im if alpha else im.convert("RGB")).save(path, "WEBP", quality=90, method=2)
    return path.name, alpha


def pack(models, out, name, key, most=2048, cell=0.0, log=print):
    """Writes ``name.bin`` and ``name.json``: one part per material, ``key(mesh)`` and square of ``cell`` m. ``key`` returns None to drop a mesh."""
    from multiprocessing import Pool
    folder = out / f"tex_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    groups, mats, jobs, used = {}, [], {}, {}
    for f, model in enumerate(models):
        for m in model["mesh"]:
            k = key(m, model["mat"][m["mat"]])
            if k is None or not len(m["idx"]):
                continue
            M = model["mat"][m["mat"]]
            if (f, m["mat"]) not in used:
                tex = {}
                for a in TEXTURES:
                    t = M["tex"].get(a)
                    if t in model["tex"]:
                        tex[a] = f"{f}_{re.sub('[^A-Za-z0-9_.-]', '_', t)}.webp"
                        jobs[tex[a]] = (model["tex"][t], folder / tex[a], most)
                used[f, m["mat"]] = len(mats)
                mats.append(dict(name=M["name"], shader=M["shader"], blend=M["blend"], atest=M["atest"], tex=tex, prop={a: round(float(b), 4) for a, b in M["prop"].items()}))
            c = m["pos"][m["idx"][:3]].mean(0) if cell else np.zeros(3)
            tri = m["idx"].reshape(-1, 3).astype(np.int64)
            sq = np.floor(m["pos"][tri[:, 0]][:, [0, 2]] / cell).astype(int) if cell else np.zeros((len(tri), 2), int)
            del c
            for q in np.unique(sq, axis=0):
                t = tri[(sq == q).all(1)]
                u, i = np.unique(t, return_inverse=True)
                groups.setdefault((used[f, m["mat"]], str(k), *map(int, q)), []).append((m["pos"][u], m["nor"][u], m["uv"][u], i.reshape(-1)))
    parts, at = [], 0
    with open(out / f"{name}.bin", "wb") as fh:
        for (mat, k, *_), g in sorted(groups.items()):
            n = np.cumsum([0] + [len(x[0]) for x in g])
            P, N, U = (np.vstack([x[i] for x in g]) for i in range(3))
            idx = np.concatenate([x[3] + a for x, a in zip(g, n)]).astype("<u4")
            N = N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            for v in (P.astype("<f4"), N.astype("<f4"), U.astype("<f4"), idx):
                fh.write(v.tobytes())
            parts.append(dict(mat=mat, key=k, at=at, nv=len(P), ni=len(idx)))
            at += len(P) * 32 + len(idx) * 4
    with Pool(6) as pool:
        got = dict(pool.map(_texture, jobs.values(), chunksize=4))
    bad = {k: v for k, v in got.items() if isinstance(v, str)}
    for m in mats:
        m["tex"] = {a: t for a, t in m["tex"].items() if t not in bad}
        m["alpha"] = bool(got.get(m["tex"].get("txDiffuse"), False) is True)
    (out / f"{name}.json").write_text(json.dumps(dict(mats=mats, parts=parts)))
    log(f"{name}: {len(parts)} parts, {sum(p['ni'] for p in parts) // 3} triangles, {len(mats)} materials, {len(jobs)} textures, unreadable {bad}", flush=True)


class Ground:
    """Height of the driving surface at a place: the highest near-level triangle there that is not far above the height expected for the road
    (there are bridges, a tunnel, and terrain below the asphalt). ``line``: the lap in x, z; only what is within 45 m of it is kept."""

    def __init__(self, models, line):
        near, parts = cKDTree(line), []
        for k in models:
            for m in k["mesh"]:
                if re.search("Grass|Tree|Flag|AT$|Alpha", k["mat"][m["mat"]]["shader"]):
                    continue
                t = m["pos"][m["idx"].reshape(-1, 3)]
                n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
                t = t[np.abs(n[:, 1]) > .8 * np.linalg.norm(n, axis=1) + 1e-12]
                if len(t):
                    size = np.ptp(t[:, :, [0, 2]], 1).max(1)
                    t = t[near.query(t.mean(1)[:, [0, 2]])[0] < 45 + size]
                    parts.append(t)
        t = np.vstack(parts)
        size = np.ptp(t[:, :, [0, 2]], 1).max(1)
        self.sets = [(q, cKDTree(q.mean(1)[:, [0, 2]])) for q in (t[size < 2.5], t[(size >= 2.5) & (size < 12)], t[size >= 12]) if len(q)]

    def at(self, xz, hint, over=.7, under=2.5, k=48):
        best = np.full(len(xz), -1e9)
        for t, tree in self.sets:
            _, i = tree.query(xz, k=min(k, len(t)))
            a, b, c = (t[i][:, :, j] for j in range(3))
            v0, v1, v2 = b[..., [0, 2]] - a[..., [0, 2]], c[..., [0, 2]] - a[..., [0, 2]], xz[:, None] - a[..., [0, 2]]
            den = v0[..., 0] * v1[..., 1] - v1[..., 0] * v0[..., 1]
            den = np.where(np.abs(den) < 1e-9, np.nan, den)
            u, w = (v2[..., 0] * v1[..., 1] - v1[..., 0] * v2[..., 1]) / den, (v0[..., 0] * v2[..., 1] - v2[..., 0] * v0[..., 1]) / den
            y = a[..., 1] + u * (b[..., 1] - a[..., 1]) + w * (c[..., 1] - a[..., 1])
            y = np.where((u > -.01) & (w > -.01) & (u + w < 1.01) & (y < hint[:, None] + over) & (y > hint[:, None] - under), y, -1e9)
            best = np.maximum(best, y.max(1))
        return np.where(best > -1e8, best, np.nan)


def smooth(v, w, step, rounds=4, scale=1.0):
    """Smooth curve through samples with weights (0: none); ``step`` is the usual third difference between samples, m. Robust to outliers."""
    n, w0 = len(v), w.copy()
    D = np.zeros((n - 3, 4)) + np.array([-1, 3, -3, 1.0])
    band = np.zeros((4, n))
    for i in range(4):
        for j in range(i, 4):
            band[3 - (j - i), j:n - 3 + j] += D[:, i] * D[:, j] / step ** 2
    v = np.where(w > 0, v, 0)
    for _ in range(rounds):
        B = band.copy()
        B[3] += w + 1e-9
        x = solveh_banded(B, w * v)
        w = w0 / (1 + (np.where(w0 > 0, v - x, 0) / scale) ** 2)
    return x


class Eased:
    """The map laid on the game's road as one piece. ``place(s, d)`` ties the two together point by point, and in a hairpin that is rough: the feed's line has corners, a car
    beside it jumps at each of them (Austria's turns 3 and 4: speeds off by 4 m/s and more, back and forth). Here a car keeps its way as it is on the map; the whole
    map is turned, scaled and moved, and what is left between the two changes slowly along the lap (``soft`` m)."""

    def __init__(self, road, place, soft=15.0, line=5.0):
        L, n = road.length, int(road.length)
        self.length, self.s = L, np.arange(n) * L / n
        raw = np.column_stack([np.interp(self.s, road.arc, road.line[:len(road.arc), k], period=L) for k in range(2)])
        self.h = np.interp(self.s, road.arc, np.unwrap(road.h[:len(road.arc)]))
        ease = lambda v, by: gaussian_filter1d(v, by * n / L, axis=0, mode="wrap")  # noqa: E731
        self.raw, self.line = raw, ease(raw, line)
        q = place(self.s, 0 * self.s) * [1, -1]                      # z of the game's world points the other way
        a, b = raw - raw.mean(0), q - q.mean(0)
        z = np.sum((a[:, 0] - 1j * a[:, 1]) * (b[:, 0] + 1j * b[:, 1])) / np.sum(a ** 2)
        self.scale, self.turn = abs(z), np.angle(z)
        turned = lambda p: self.scale * p @ np.array([[np.cos(self.turn), np.sin(self.turn)], [-np.sin(self.turn), np.cos(self.turn)]])  # noqa: E731
        off = q - turned(raw)
        side = place(self.s, 0 * self.s + 1) * [1, -1] - q
        bend = np.angle(np.exp(1j * (np.arctan2(-side[:, 0], side[:, 1]) - self.h - self.turn)))
        self.at = turned(self.line) + ease(off, soft)
        d = np.roll(self.line, -1, 0) - np.roll(self.line, 1, 0)
        self.way = np.arctan2(d[:, 1], d[:, 0])                      # of the smooth line
        h = self.way + self.turn + ease(bend, soft)
        self.left = self.scale * np.column_stack([-np.sin(h), np.cos(h)])
        self.moved = np.hypot(*(off - ease(off, soft)).T)
        self.tree = cKDTree(self.line)

    def _on(self, s, v):
        s = np.asarray(s, float) % self.length
        return np.column_stack([np.interp(s, self.s, v[:, k], period=self.length) for k in range(2)])

    def smooth(self, s, d, turn=None):
        """A place on the map's line (and a heading against it, ``turn``) as a place on the smooth line the cars are drawn by."""
        s, d = np.asarray(s, float), np.asarray(d, float)
        h = np.unwrap(self.h)
        side = np.column_stack([-np.sin(h), np.cos(h)])
        p = self._on(s, self.raw) + np.nan_to_num(d)[:, None] * self._on(s, side)
        n, L = len(self.s), self.length
        o = np.arange(-25, 26)
        ok = np.isfinite(s)
        i = (np.round(np.where(ok, s, 0) % L / L * n).astype(int)[:, None] + o) % n
        i = i[np.arange(len(s)), np.argmin(np.sum((self.line[i] - p[:, None]) ** 2, 2), 1)]
        t = np.column_stack([np.cos(self.way[i]), np.sin(self.way[i])])
        e = p - self.line[i]
        k = np.angle(np.exp(1j * (self.way[(i + 1) % n] - self.way[i - 1]))) / (2 * L / n)
        D = e[:, 1] * t[:, 0] - e[:, 0] * t[:, 1]
        S = i * L / n + np.sum(e * t, 1) / np.maximum(1 - k * D, .2)
        S = s + (S - s + L / 2) % L - L / 2
        out = np.where(ok, S, np.nan), np.where(ok & np.isfinite(d), D, np.nan)
        if turn is None:
            return out
        at = lambda x, v: np.interp(np.nan_to_num(x) % L, np.r_[self.s, L], np.r_[v, v[0] + 2 * np.pi * np.round((v[-1] - v[0]) / 2 / np.pi)])  # noqa: E731
        return *out, turn + np.angle(np.exp(1j * (at(s, h) - at(S, np.unwrap(self.way)))))

    def __call__(self, s, d):
        """World x, z of places on the smooth line. ``to_line`` of ``cars`` and ``moment`` takes a table's places there."""
        return (self._on(s, self.at) + np.broadcast_to(np.asarray(d, float), np.shape(s))[:, None] * self._on(s, self.left)) * [1, -1]


class Rounded:
    """``place(s, d)`` along a line drawn in pieces, without its corners. The timing feed's line is a chain of straight pieces, and at each corner its sideways direction jumps (up to 6 degrees in Austria's
    hairpins): a car 5 m beside it jumps by half a metre. Here line and direction change gradually (``line``, ``side``: m). The smoothing keeps bends as they are (third order: a plain one would cut the
    hairpins short): the line moves by 0.03 m at most, the direction turns by 3.3 degrees at most."""

    def __init__(self, place, lap, line=5.0, side=8.0, step=.5):
        n = int(round(lap / step))
        self.lap, self.s = lap, np.arange(n) * lap / n
        p = place(self.s, 0 * self.s)
        q = place(self.s, 0 * self.s + 1) - p
        turn = np.unwrap(np.arctan2(q[:, 1], q[:, 0]))
        self.round = 2 * np.pi * np.round((turn[-1] - turn[0]) / 2 / np.pi)
        even = self.round * np.arange(n) / n
        g = lambda v, m: gaussian_filter1d(v, m * n / lap, axis=0, mode="wrap")  # noqa: E731

        def smooth(v, m):
            a = g(v, m)
            b = g(a, m)
            return 3 * a - 3 * b + g(b, m)
        self.p, self.turn, self.unit = smooth(p, line), smooth(turn - even, side) + even, np.hypot(*q.T).mean()
        self.moved, self.turned = np.hypot(*(self.p - p).T), np.abs(self.turn - turn)

    def __call__(self, s, d):
        s = np.asarray(s, float) % self.lap
        d = np.broadcast_to(np.asarray(d, float), s.shape)
        h = np.interp(s, np.r_[self.s, self.lap], np.r_[self.turn, self.turn[0] + self.round])
        return np.column_stack([np.interp(s, self.s, self.p[:, k], period=self.lap) for k in range(2)]) + (d * self.unit)[:, None] * np.column_stack([np.cos(h), np.sin(h)])


def _usual(folder, codes, lap, step=10.0, until=400.0, to_line=None):
    """Function of the place along: sideways place of the middle car there, from the first laps of all cars."""
    S, D = [], []
    for code in codes:
        p = next(iter(Path(folder).glob(f"{code}.csv*")), None)
        if p is None:
            continue
        with (lzma.open(p, "rt") if p.suffix == ".xz" else open(p)) as f:
            for r in csv.DictReader(f):
                if float(r["t_s"]) > until:
                    break
                if r["basis"] == "measured" and r.get("route", "") != "pit" and r.get("situation", "") != "pit_lane":
                    S.append(float(r["dist_m"]))
                    D.append(float(r["lateral_offset_m"]))
    if to_line:
        S, D = to_line(np.array(S), np.array(D))
    i, D = ((np.array(S) % lap) // step).astype(int), np.array(D)
    g = np.arange(int(np.ceil(lap / step)))
    m = np.array([np.median(D[i == k]) if (i == k).sum() >= 5 else np.nan for k in g])
    if not np.isfinite(m).any():
        return lambda s: 0 * s
    return lambda s: np.interp(s % lap, (g[np.isfinite(m)] + .5) * step, m[np.isfinite(m)], period=lap)


def cars(folder, codes, place, ground, start=-4.0, laps=1.0, lap=None, basis="basis", tail=45.0, height=None, lights=0.0, to_line=None, log=print):
    """{car: arrays at RATE}: x, y, z, yaw, pitch, roll, speed, place along, basis (1 measured, 2 inferred, 0 gap, drawn as a ghost).
    Every car drives on for ``tail`` s after its lap, so that the leaders do not stop on the road. ``place(s, d)`` gives x, z in the model's world; ``height(s)`` a first guess of the road's height."""
    out, early = {}, {}
    if (Path(folder) / "start.csv.xz").exists():                       # the seconds before t = 0
        with lzma.open(Path(folder) / "start.csv.xz", "rt") as f:
            for r in csv.DictReader(f):
                early.setdefault(r["car"], []).append(r)
    usual = _usual(folder, codes, lap, to_line=to_line)
    for code in codes:
        p = next(iter(Path(folder).glob(f"{code}.csv*")), None)
        if p is None:
            continue
        with (lzma.open(p, "rt") if p.suffix == ".xz" else open(p)) as f:
            rows = early.get(code, [])
            for r in csv.DictReader(f):
                if float(r["t_s"]) > 240:
                    break
                rows.append(r)
        t = np.array([float(r["t_s"]) for r in rows])
        s, d = (np.array([float(r[k] or "nan") for r in rows]) for k in ("dist_m", "lateral_offset_m"))
        if to_line:
            s, d = to_line(s, d)
        b = np.array([dict(measured=1, inferred=2).get(r.get(basis) or r["basis"], 0) for r in rows])
        sig = np.array([float(r["sigma_m"] or "nan") for r in rows])
        ok = (b > 0) & np.isfinite(d) & np.isfinite(s)
        if (ok & (t < 80)).sum() < 20:                                # a ghost in the middle of the road all the way, where the speed channel has it
            log(code, "place not known in the first lap: only a ghost", flush=True)
            b, ok = 0 * b, ok & False
        end = t[np.argmax(s > laps * lap)] if (s > laps * lap).any() else t[-1]
        keep = t <= end + tail
        t, s, d, b, sig, ok = (v[keep] for v in (t, s, d, b, sig, ok))
        w = np.where(ok, 1.0, 0)
        # along: about 1 m of noise against a jerk of 30 m/s3; the rough place of a gap counts a little, so that the car does not drift off
        x = smooth(np.where(np.isfinite(s), s, 0), np.where(ok, 1.0, np.where(np.isfinite(s), .01, 0)), .03)
        # more than a second from the nearest known place a ghost goes to the line cars usually take there; without that it would drift off the road
        n = np.arange(len(t))
        far = np.abs(n - n[ok][np.clip(np.searchsorted(n[ok], n), 0, ok.sum() - 1)]) if ok.any() else np.full(len(t), 99)
        far = np.minimum(far, np.abs(n - n[ok][np.clip(np.searchsorted(n[ok], n) - 1, 0, ok.sum() - 1)])) if ok.any() else far
        lone = ~ok & (far > 10) & np.isfinite(s)
        y = smooth(np.where(lone, usual(np.nan_to_num(s)), d), np.where(lone, .5, w / np.maximum(np.where(np.isfinite(sig), sig, 1), .08) ** 2), .006, scale=.3)
        first = np.flatnonzero(ok)[0] if ok.any() else 0
        T = np.arange(round((t[-1] - start) * RATE)) / RATE + start
        go = max(lights, t[0]) + .25                                 # nobody moves in the first quarter of a second after the lights
        still = (t < go + .1) & np.isfinite(s)
        known = bool((still & ok).any())                              # on the grid: measured there, or only the speed channel's word for it
        still = still & ok if known else still
        box = np.median(s[still]) if still.any() else x[0]
        w = (t < lights) & np.isfinite(s)
        rolls = not known and w.sum() > 20 and np.ptp(s[w]) > 20     # a start from the pit lane: the speed channel has it driving all the time
        if not rolls:
            x = np.where(t < go, box, np.maximum(x, box))            # standing in the box until the lights go out
        S = np.interp(T, t, np.maximum.accumulate(x))
        Y = np.interp(T, t, np.where(np.arange(len(y)) < first, y[first], y))
        near = np.clip(np.round((T - t[0]) * 10).astype(int), 0, len(t) - 1)
        P = place(S + CAMERA * -1, Y)
        v = np.gradient(S, T)
        a, c = place(S - 1.5, np.interp(T - 1.5 / np.maximum(v, 4), T, Y)), place(S + 1.5, np.interp(T + 1.5 / np.maximum(v, 4), T, Y))
        yaw = np.unwrap(np.arctan2(c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]))
        h = np.full(len(T), np.nan)
        F, R = np.column_stack([np.sin(yaw), np.cos(yaw)]), np.column_stack([np.cos(yaw), -np.sin(yaw)])
        hint = height(S)
        wheel = np.array([ground.at(P + f * F + g * R, hint) for f, g in ((1.45, .7), (1.45, -.7), (-2.05, .7), (-2.05, -.7))])
        for i in range(4):
            q = np.isfinite(wheel[i])
            wheel[i] = np.interp(T, T[q], wheel[i][q]) if q.any() else hint
        k = np.ones(5) / 5
        wheel = np.array([np.convolve(np.pad(u, 2, mode="edge"), k, "valid") for u in wheel])
        front, back = wheel[:2].mean(0), wheel[2:].mean(0)
        h = back + (front - back) * 2.05 / 3.5
        out[code] = dict(x=P[:, 0], y=h, z=P[:, 1], yaw=yaw, pitch=np.arctan2(front - back, 3.5), roll=np.arctan2(wheel[[0, 2]].mean(0) - wheel[[1, 3]].mean(0), 1.4), v=v, s=S, d=Y,
                         basis=np.where(T < go + .1, int(known), b[near]), end=float(end))
        r = (d - y)[ok] if ok.any() else np.zeros(1)
        log(f"{code}: lap ends {end:.1f} s, drawn against measured sideways: median {np.median(np.abs(r)):.3f} m, 95 % {np.percentile(np.abs(r), 95):.2f} m; gaps {np.mean(b == 0):.0%}", flush=True)
    return out


def moment(folder, codes, place, ground, start, end, lap, height, more=5.0, to_line=None, log=print):
    """Like ``cars``, for any seconds of the race. Three things differ. A car points where the table's heading says, not along its path (a sliding car does not).
    A car whose table ends here (a crash) goes on in its last measured direction as far as the speed channel says, as a ghost, and stays there.
    A car in the pit lane without a measured place is not drawn, neither is one that is out already."""
    out, usual = {}, _usual(folder, codes, lap, to_line=to_line)
    T = np.arange(round((end - start) * RATE) + 1) / RATE + start
    for code in codes:
        p = next(iter(Path(folder).glob(f"{code}.csv*")), None)
        if p is None:
            continue
        with (lzma.open(p, "rt") if p.suffix == ".xz" else open(p)) as f:
            rows = [r for r in csv.DictReader(f) if start - more <= float(r["t_s"]) <= end + more]
        if len(rows) < 20 or float(rows[-1]["t_s"]) < start + 1:
            continue
        t, s, d, h, sig = (np.array([float(r[k] or "nan") for r in rows]) for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad", "sigma_m"))
        if to_line:
            s, d, h = to_line(s, d, h)
        b = np.array([dict(measured=1, inferred=2).get(r["basis"], 0) for r in rows])
        ok = (b > 0) & np.isfinite(d) & np.isfinite(s)
        chained = np.array([r.get("camera") == "own_motion" for r in rows]) & ok                          # a spin, followed from picture to picture: smooth as it is
        for i in np.flatnonzero(chained):
            chained[max(i - 2, 0):i + 3] |= ok[max(i - 2, 0):i + 3]
        pit = np.array([r["situation"] == "pit_lane" for r in rows]) & ~ok
        n, k = np.arange(len(t)), np.flatnonzero(ok)
        last = k[-1] if len(k) else -1
        over = len(k) > 0 and float(rows[-1]["t_s"]) < end + more - 1 and last < len(t) - 1          # its race ends in these seconds, after its last known place
        if over:
            near = k[(t[k] > t[last] - .45)]                       # the last few directions, carried on: the turn of the last moment counts
            turn = np.polyfit(t[near] - t[last], h[near], 1)[0] if len(near) > 2 else 0
            u, q = np.maximum(s - s[last], 0), n > last
            a = h[last] + np.clip(turn * .15, -.35, .35)
            go = a
            if abs(h[last]) > .6:                                  # it spins: it slides on along its way, not where the nose points
                go = np.arctan2(np.ptp(d[near]) * np.sign(d[near][-1] - d[near][0]), max(np.ptp(s[near]), .5)) if len(near) > 2 else 0.0
                go = float(np.clip(go, -.2, .2))
            s, d, h = np.where(q, s[last] + u * np.cos(go), s), np.where(q, d[last] + u * np.sin(go), d), np.where(q, a, h)
        held = over & (n > last)
        i = np.clip(np.searchsorted(k, n), 0, max(len(k) - 1, 0))
        far = np.minimum(np.abs(n - k[i]), np.abs(n - k[np.maximum(i - 1, 0)])) if len(k) else np.full(len(t), 999)
        lone = ~ok & ~held & (far > 25) & np.isfinite(s)            # longer than five seconds without a place: where cars usually go
        bridge = ~ok & ~held & ~lone & (far > 3) if len(k) else np.zeros(len(t), bool)
        goal = np.where(lone, usual(np.nan_to_num(s)), np.where(bridge, np.interp(n, k, d[k]) if len(k) else 0, d))
        w = np.where(ok, 1 / np.maximum(np.where(np.isfinite(sig), sig, 1), .08) ** 2, np.where(lone | bridge, .5, 0))
        x = smooth(np.where(np.isfinite(s), s, 0), np.where(ok, 1.0, np.where(np.isfinite(s) & ~held, .25, 0)), .03)
        y = smooth(np.nan_to_num(goal), w, .006, scale=.3)
        if over:                                           # from the last known place on: exactly the way carried on
            x[held], y[held] = x[last] + (s - s[last])[held], y[last] + (goal - d[last])[held]
        if chained.any():                                  # it may turn round and drive back
            part = np.convolve(chained, np.ones(5) / 5, "same")
            a = np.flatnonzero(chained)[[0, -1]]
            x[:a[0]] = np.maximum.accumulate(x[:a[0]])
            x[a[1] + 1:] = np.maximum(np.maximum.accumulate(x[a[1] + 1:]), s[a[1]]) if len(x) > a[1] + 1 else x[a[1] + 1:]
            x, y = np.where(ok, s, x) * part + x * (1 - part), np.where(ok, d, y) * part + y * (1 - part)
            S, Y = (np.where(np.interp(T, t, part) > 0, CubicSpline(t, k)(np.clip(T, t[0], t[-1])), np.interp(T, t, k)) for k in (x, y))
        else:
            x = np.maximum.accumulate(x)
            S, Y = np.interp(T, t, x), np.interp(T, t, y)
        v = np.gradient(S, T)
        P = place(S + CAMERA * -1, Y)
        road = place(S + 1.0, Y) - place(S - 1.0, Y)
        way = np.unwrap(np.arctan2(road[:, 0], road[:, 1]))
        # +d is to the left; in the model's world a turn to the left is a growing angle
        path = np.where(v > 5, np.arctan2(np.gradient(Y, T), np.maximum(v, 5)), np.nan)
        g = (ok | held) & np.isfinite(h)
        close = np.interp(T, t, far.astype(float)) < 6 if len(k) else np.zeros(len(T), bool)
        lean = np.interp(T, t[g], np.unwrap(h[g])) if g.sum() > 3 else 0 * T             # a car can turn all the way round
        path = path + 2 * np.pi * np.round((lean - np.nan_to_num(path)) / 2 / np.pi)
        use = close | (np.interp(T, t, held.astype(float)) > .5) | ~np.isfinite(path)
        yaw = way + gaussian_filter1d(np.where(use, lean, np.nan_to_num(path)), .16 * RATE)
        F, R = np.column_stack([np.sin(yaw), np.cos(yaw)]), np.column_stack([np.cos(yaw), -np.sin(yaw)])
        hint = height(S)
        wheel = np.array([ground.at(P + f * F + e * R, hint) for f, e in ((1.45, .7), (1.45, -.7), (-2.05, .7), (-2.05, -.7))])
        for j in range(4):
            q = np.isfinite(wheel[j])
            wheel[j] = np.interp(T, T[q], wheel[j][q]) if q.any() else hint
        wheel = np.array([gaussian_filter1d(q, 1.5) for q in wheel])
        front, back = wheel[:2].mean(0), wheel[2:].mean(0)
        near = np.clip(np.round((T - t[0]) * 10).astype(int), 0, len(t) - 1)
        off = (np.interp(T, t, pit.astype(float)) > .5) * 4000.0      # out of sight
        out[code] = dict(x=P[:, 0] + off, y=back + (front - back) * 2.05 / 3.5, z=P[:, 1], yaw=yaw, pitch=np.arctan2(front - back, 3.5),
                         roll=np.arctan2(wheel[[0, 2]].mean(0) - wheel[[1, 3]].mean(0), 1.4),
                         v=np.hypot(*np.gradient(P, T, axis=0).T) if chained.any() else v, s=S, d=Y, basis=np.where(T > t[-1] + .1, 0, b[near]), end=float(end))
        inside = (t >= start) & (t <= end)
        log(f"{code}: known {np.mean(ok[inside]):.0%} of the time" + (f", out at {t[-1]:.1f} s, last known {t[last]:.1f}" if over else "") + (f", drawn against measured sideways: median {np.median(np.abs((d - y)[ok & inside])):.3f} m" if (ok & inside).any() else ""), flush=True)
    return out


def _bends(p, step, soft=4.0):
    """Direction and curvature of a closed line."""
    p = np.column_stack([gaussian_filter1d(p[:, k], soft / step, mode="wrap") for k in range(2)])
    d = np.roll(p, -1, 0) - np.roll(p, 1, 0)
    h = np.arctan2(d[:, 1], d[:, 0])
    return h, np.angle(np.exp(1j * (np.roll(h, -1) - np.roll(h, 1)))) / np.hypot(*d.T)


def along(own, ds, other, dg, start, half=36.0, do=.5, curve=.006, turn=.1, strain=.12, passes=3):
    """Metres to add to ``start`` (place on ``other`` of every point of ``own``) so that the bends of two drawings of one circuit lie on each other: the
    cheapest path through all shifts, where curvature and direction should agree and the scale should change little. A slow drift of the direction is allowed: neither drawing is exact."""
    (ha, ka), (hb, kb) = _bends(own, ds), _bends(other, dg)
    o = np.arange(-half, half + do / 2, do)
    i = np.round((start[:, None] + o) / dg).astype(int) % len(other)
    robust = lambda x: x ** 2 / (1 + x ** 2 / 9)  # noqa: E731
    base, e = robust((ka[:, None] - kb[i]) / curve), np.angle(np.exp(1j * (ha[:, None] - hb[i])))
    m, w = base.shape
    jump, more = np.arange(-3, 4), 0
    price = (jump * do / ds / strain) ** 2 * ds / 10
    for _ in range(passes):
        cost, best, back = np.vstack([base + more] * 3), np.zeros(w), np.zeros((3 * m, w), int)       # three laps, the middle one counts: closed
        for t in range(3 * m):
            a = np.full((len(jump), w), np.inf)
            for r, j in enumerate(jump):
                a[r, max(j, 0):w + min(j, 0)] = best[max(-j, 0):w - max(j, 0)] + price[r]
            k = a.argmin(0)
            best, back[t] = a[k, np.arange(w)] + cost[t], jump[k]
        k, way = int(best.argmin()), np.zeros(3 * m, int)
        for t in range(3 * m - 1, -1, -1):
            way[t] = k
            k -= back[t, k]
        way = way[m:2 * m]
        x = e[np.arange(m), way]
        more = robust((e - gaussian_filter1d(median_filter(x, int(150 / ds) | 1, mode="wrap"), 30 / ds, mode="wrap")[:, None]) / turn)
    return gaussian_filter1d(o[way], 8 / ds, mode="wrap")


def onto(road, walls_of, line, models, log=print):
    """For a circuit model that is not exact: where a place of our map lies in it. Along the lap the two are matched by position, then bend by bend (``along``), sideways the
    middle between the walls is put on the middle between the walls. Distances between cars stay true; the walls of the model may be some metres off.
    ``walls_of`` = (places, left, right) of our map; ``line`` = the model's lap in x, y, z. Returns place(s, d), height(s)."""
    from . import street_export, street_map
    from .transform import fit_loops
    flat = np.column_stack([line[:, 0], -line[:, 2], line[:, 1]])                # z up, not mirrored
    tf, _, _ = fit_loops(road.line[:, :2], flat[:, :2], n=2000)
    step = np.r_[0, np.cumsum(np.hypot(*np.diff(np.vstack([flat, flat[:1]])[:, :2], axis=0).T))]
    length = step[-1]
    grid = np.arange(0, length, 1.0)
    q = np.column_stack([np.interp(grid, step, np.r_[flat[:, k], flat[0, k]]) for k in range(3)])
    soft = np.column_stack([gaussian_filter1d(q[:, k], 3, mode="wrap") for k in range(3)])
    th = np.arctan2(*(np.roll(soft, -1, 0) - np.roll(soft, 1, 0))[:, [1, 0]].T)
    s = np.arange(0, road.length, 5.0)
    p = tf.apply(np.column_stack([np.interp(s, road.arc, road.line[:len(road.arc), k]) for k in range(2)]))
    hp = np.arctan2(*(np.roll(p, -1, 0) - np.roll(p, 1, 0))[:, [1, 0]].T)
    guess = s * length / road.length 
    near = cKDTree(soft[:, :2])
    u = np.zeros(len(s))
    for i in range(len(s)):
        k = np.array(near.query_ball_point(p[i], 45))
        turn = (th[k] - hp[i] + np.pi) % (2 * np.pi) - np.pi
        k, turn = k[np.abs(turn) < 2], turn[np.abs(turn) < 2]
        cost = np.sum((soft[k, :2] - p[i]) ** 2, 1) / 6 ** 2 + (turn / .12) ** 2
        u[i] = grid[k[np.argmin(cost)]]
    off = (u - guess + length / 2) % length - length / 2
    off = gaussian_filter1d(median_filter(off, 9, mode="wrap"), 8, mode="wrap")     # right to some ten metres; the bends say the rest
    fine = np.arange(0, road.length, 2.0)
    own = np.column_stack([np.interp(fine, road.arc, road.line[:len(road.arc), k]) for k in range(2)])
    more = along(own, 2.0, q[:, :2], 1.0, (fine * length / road.length + np.interp(fine, s, off, period=road.length)) % length)
    off = off + np.interp(s, fine, more, period=road.length)
    log("bends of the model against the measured ones: matched %.1f m (median), 90 %% %.1f m from the nearest place" % tuple(np.percentile(np.abs(more), [50, 90])), flush=True)
    u = guess + off
    model = street_map.Road(soft, length, np.zeros(len(soft)), np.full(len(soft), 9.0), np.full(len(soft), 9.0))
    rng, tree, pts = np.random.default_rng(0), cKDTree(soft[:, :2]), []
    for k in models:                                                            # points on everything upright near the road
        for m in k["mesh"]:
            if not m["render"] or re.search("Tree|Grass|Flag", k["mat"][m["mat"]]["shader"]):
                continue
            t = m["pos"][m["idx"].reshape(-1, 3)]
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            area = np.linalg.norm(n, axis=1) / 2
            t, area = t[(np.abs(n[:, 1]) < .5 * area * 2)], area[(np.abs(n[:, 1]) < .5 * area * 2)]
            c = t.mean(1)
            w = tree.query(np.column_stack([c[:, 0], -c[:, 2]]))[0] < 25
            t, area = t[w], area[w]
            many = np.minimum(np.ceil(area * 4), 400).astype(int)
            t = np.repeat(t, many, axis=0)
            if len(t):
                a, b = np.sqrt(rng.random(len(t)))[:, None], rng.random(len(t))[:, None]
                x = (1 - a) * t[:, 0] + a * (1 - b) * t[:, 1] + a * b * t[:, 2]
                pts.append(np.column_stack([x[:, 0], -x[:, 2], x[:, 1]]))
    g, left, right = street_export.walls(model, np.vstack(pts))
    G, L0, R0 = walls_of
    at = lambda v, x, per: np.interp(x % per, np.arange(len(v)) * per / len(v), v, period=per)  # noqa: E731
    a, b = (at(v, s, road.length) for v in (L0, R0))
    c, d = (at(v, u, length) for v in (left, right))
    sides = np.column_stack([c - a, d - b])
    shift = np.where(np.isfinite(sides).all(1), sides.mean(1), np.where(np.isfinite(sides[:, 0]), sides[:, 0], sides[:, 1]))
    log("walls known in both on both sides at %.0f %% of the lap; road there wider in the model by %.2f m (median), 10 %% to 90 %%: %s; shift %s" % (
        100 * np.isfinite(sides).all(1).mean(), np.nanmedian(c - d - a + b), np.round(np.nanpercentile(c - d - a + b, [10, 90]), 2), np.round(np.nanpercentile(shift, [1, 50, 99]), 1)), flush=True)
    good = np.isfinite(shift) & (np.abs(shift) < 7)
    shift = gaussian_filter1d(median_filter(np.interp(s, s[good], shift[good], period=road.length), 7, mode="wrap"), 2.5, mode="wrap")
    lo, hi = (np.where(np.isfinite(v), v, w) for v, w in ((d, -99), (c, 99)))

    beyond = []                                         # share of places where the body would touch a wall of the model: the model's error or ours

    def place(S, D):
        S = np.asarray(S, float) % road.length
        x = guess_at(S) + np.interp(S, s, off, period=road.length)
        D = D + np.interp(S, s, shift, period=road.length)              # the same for every car: it lays the model's road on ours. Never one car's own place
        beyond.append((np.mean((D < np.interp(S, s, lo, period=road.length) + .95) | (D > np.interp(S, s, hi, period=road.length) - .95)), len(S)))
        i = x % length
        e = np.column_stack([np.interp(i, grid, soft[:, k], period=length) for k in range(2)])
        h = np.interp(i, grid, np.unwrap(th))
        out = e + D[:, None] * np.column_stack([-np.sin(h), np.cos(h)])
        return np.column_stack([out[:, 0], -out[:, 1]])

    def guess_at(S):
        return S * length / road.length
    place.beyond = beyond

    # the model's walls where the measured ones are: its points move sideways, the cars never do
    def even(v):
        g = np.isfinite(v) & (np.abs(v) < 3)
        return gaussian_filter1d(median_filter(np.interp(s, s[g], v[g], period=road.length), 7, mode="wrap"), 2, mode="wrap")
    mend = lambda v: np.interp(s, s[np.isfinite(v)], v[np.isfinite(v)], period=road.length)  # noqa: E731
    toward = (even(a + shift - c), even(b + shift - d))
    edge = (mend(c), mend(d))
    lo, hi = np.where(np.isfinite(d), d + toward[1], -99), np.where(np.isfinite(c), c + toward[0], 99)      # what ``place`` counts against from now on
    U = np.unwrap(u * 2 * np.pi / length) * length / 2 / np.pi
    tree3 = cKDTree(soft * [1, 1, 2.0])

    def bend(pos):
        """Places of the model's points (x, y up, z) after its walls were put on the measured ones; beyond them the change fades out over 12 m."""
        f = np.column_stack([pos[:, 0], -pos[:, 2], pos[:, 1]]).astype(float)
        away, i = tree3.query(f * [1, 1, 2.0], distance_upper_bound=70)
        k = np.flatnonzero(np.isfinite(away))
        i = i[k]
        n = np.column_stack([-np.sin(th[i]), np.cos(th[i])])
        D = np.sum((f[k, :2] - soft[i, :2]) * n, 1)
        S = np.interp((grid[i] - U[0]) % length + U[0], U, s, period=length) if len(U) else grid[i]
        l, r, dl, dr = (np.interp(S, s, v, period=road.length) for v in (*edge, *toward))
        l, r = np.maximum(l, 1), np.minimum(r, -1)
        w = np.clip((D - r) / (l - r), 0, 1)
        m = (dr * (1 - w) + dl * w) * np.clip(1 - np.maximum(D - l, r - D) / 12, 0, 1)
        out = pos.copy()
        out[k, 0] += (m * n[:, 0]).astype(out.dtype)
        out[k, 2] -= (m * n[:, 1]).astype(out.dtype)
        return out
    place.bend = bend
    log("walls of the model moved by %.2f m (median), 95 %% %.2f" % tuple(np.percentile(np.abs(np.r_[toward]), [50, 95])), flush=True)
    return place, lambda S: np.interp((guess_at(np.asarray(S) % road.length) + np.interp(np.asarray(S) % road.length, s, off, period=road.length)) % length, grid, q[:, 2], period=length)


def surface(image, cell, half, road, walls_of, place, height, ground, out, tile=4096, log=print):
    """The measured road surface (``f1ghost/surface.py``) as a mesh in the model's world: ``road.json``, ``road.bin``, ``tex_road``. Returns level(xz):
    height of that surface, and how deep below it things of the model have to go."""
    from PIL import Image
    from scipy.ndimage import uniform_filter
    (out / "tex_road").mkdir(parents=True, exist_ok=True)
    g, left, right = walls_of
    fill = lambda v, x: np.interp(x, g[np.isfinite(v)], v[np.isfinite(v)], period=road.length)  # noqa: E731
    n, m = image.shape[:2]
    s, d = np.arange(n) * cell, np.arange(m) * cell - half + cell / 2
    seen = (image[..., 0] > 0) & (d[None] < fill(left, s)[:, None] - .02) & (d[None] > fill(right, s)[:, None] + .02)
    # even light: shadows, the tunnel and each camera's exposure go out (what is wider than 3 m), lines and kerbs stay
    lin = (image.astype(np.float32) / 255) ** 2.2
    q, k = 10, seen[:n // 10 * 10].reshape(n // 10, 10, m // 10, 10).mean((1, 3))
    small = (lin[:n // q * q] * seen[:n // q * q, :, None]).reshape(n // q, q, m // q, q, 3).mean((1, 3)) / np.maximum(k, 1e-3)[..., None]
    pale = (k > .5) & (np.ptp(small, 2) < .35 * small.max(2))                  # asphalt, not paint: it says what colour the light had
    lum = np.where(k > .5, small.mean(2), np.nan)
    far = np.nanmedian(lum)
    wide = [uniform_filter(np.where(pale, v, 0), (61, 25), mode=("wrap", "constant")) / np.maximum(uniform_filter(pale.astype(np.float32), (61, 25), mode=("wrap", "constant")), 1e-2)
            for v in (np.nan_to_num(lum), small[..., 0], small[..., 1], small[..., 2])]
    lum = median_filter(np.where(np.isfinite(lum), lum, np.where(wide[0] > 0, wide[0], far)), (7, 7), mode="nearest")
    lum = np.where(wide[0] > .005, np.minimum(lum, 1.25 * wide[0]), lum)              # a kerb is wider than a line: it is not a patch of sun
    tint = np.stack([w / np.maximum(wide[0], .005) for w in wide[1:]], 2)
    tint = np.clip(np.where(wide[0][..., None] > .005, tint, 1), .5, 2)
    big = lambda v: gaussian_filter1d(gaussian_filter1d(np.pad(np.repeat(np.repeat(v, q, 0), q, 1), ((0, n - n // q * q), (0, m - m // q * q)), mode="edge"), 4, axis=0), 4, axis=1)  # noqa: E731
    base = big(np.maximum(lum, .004).astype(np.float32))
    for c in range(3):
        lin[..., c] = np.clip(lin[..., c] * .13 / base / big(tint[..., c].astype(np.float32)), 0, .8)
    rgba = np.dstack([(lin ** (1 / 2.2) * 255).astype(np.uint8), (seen * 255).astype(np.uint8)])
    S, X = np.append(np.arange(0, road.length, 1.0), road.length), np.arange(-half, half + .01, .5)
    P = place(np.repeat(S, len(X)), np.tile(X, len(S)))
    H = ground.at(P, height(np.repeat(S, len(X)))).reshape(len(S), len(X))
    use = np.abs(X) < 3.5                                       # a plane across the road from the model's road; its kerbs stand elsewhere
    level, slope = np.zeros(len(S)), np.zeros(len(S))
    for i, h in enumerate(H[:, use]):
        k = np.isfinite(h)
        level[i], slope[i] = (np.median(h[k]), np.polyfit(X[use][k], h[k], 1)[0]) if k.sum() > 6 else (np.nan, np.nan)
    good = np.isfinite(level)
    level, slope = (gaussian_filter1d(median_filter(np.interp(S, S[good], v[good]), 7, mode="wrap"), 2, mode="wrap") for v in (level, slope))
    Y = level[:, None] + slope[:, None] * X + .03
    parts, blob, at = [], [], 0
    N = np.column_stack([np.zeros(P.shape[0]), np.ones(P.shape[0]), np.zeros(P.shape[0])]).astype("<f4")
    V = np.column_stack([P[:, 0], Y.ravel(), P[:, 1]]).astype("<f4")
    for k, a in enumerate(range(0, n, tile)):
        Image.fromarray(rgba[a:a + tile]).save(out / "tex_road" / f"{k}.webp", quality=92)
        long = min(tile, n - a)
        i = np.arange(max(0, int(np.floor(a * cell))), min(len(S) - 1, int(np.ceil((a + long) * cell))) + 1)
        v = (i[:, None] * len(X) + np.arange(len(X))).ravel()
        uv = np.column_stack([np.tile((X + half) / (2 * half), len(i)), np.repeat((S[i] - a * cell) / (long * cell), len(X))]).astype("<f4")
        q = (np.arange(len(i) - 1)[:, None] * len(X) + np.arange(len(X) - 1)).ravel()
        tri = np.column_stack([q, q + len(X), q + 1, q + 1, q + len(X), q + len(X) + 1]).astype("<u4").ravel()
        for b in (V[v], N[v], uv, tri):
            blob.append(b.tobytes())
        parts.append(dict(tex=f"{k}.webp", at=at, nv=len(v), ni=len(tri)))
        at += len(v) * 32 + len(tri) * 4
    (out / "road.bin").write_bytes(b"".join(blob))
    (out / "road.json").write_text(json.dumps(dict(parts=parts)))
    log(f"road surface: {seen.mean() * 2 * half:.1f} m wide on average, {len(parts)} pieces", flush=True)
    fl, fr = fill(left, S)[:, None] > X[None], fill(right, S)[:, None] < X[None]
    inside = (fl & fr).ravel()
    tree = cKDTree(P[inside])
    return lambda xz: _level(tree, V[inside, 1], xz)


def _level(tree, y, xz):
    e, i = tree.query(xz, k=4, distance_upper_bound=.8)
    ok = np.isfinite(e).all(1)
    i = np.where(np.isfinite(e), i, 0)
    w = 1 / np.maximum(e, .02) ** 2
    return np.where(ok, (y[i] * w).sum(1) / np.where(ok, w.sum(1), 1), np.nan)


class Laid:
    """The measured surface under the wheels, the model's ground where there is none."""

    def __init__(self, level, ground):
        self.level, self.ground = level, ground

    def at(self, xz, hint):
        v = self.level(xz)
        return np.where(np.isfinite(v), v, self.ground.at(xz, hint))


def under(models, level):
    """Flat things of the model (road, its own kerbs) go below the measured surface where that lies."""
    for k in models:
        for m in k["mesh"]:
            v = level(m["pos"][:, [0, 2]])
            i = np.isfinite(v)
            i[i] &= np.abs(m["pos"][i, 1] - v[i]) < .4
            if i.any() and not re.search("Tree|Flag", k["mat"][m["mat"]]["shader"]):
                up = np.abs(m["nor"][:, 1]) > .7
                m["pos"][i & up, 1] = np.minimum(m["pos"][i & up, 1], v[i & up] - .06)


def save_cars(path, C, start, teams, **more):
    n = max(len(c["x"]) for c in C.values())
    A = np.zeros((len(C), n, 10), "<f4")
    for i, c in enumerate(C.values()):
        q = np.column_stack([c[k] for k in ("x", "y", "z", "yaw", "pitch", "roll", "v", "s", "d", "basis")])
        A[i, :len(q)] = q
        A[i, len(q):] = q[-1]
    Path(path).with_suffix(".bin").write_bytes(A.tobytes())
    Path(path).with_suffix(".json").write_text(json.dumps(dict(codes=list(C), frames=n, rate=RATE, start=start, end=[c["end"] for c in C.values()], teams=teams, **more)))


def tv(path):
    """The game's own trackside cameras: place, first and last point of the lap they show, widest and narrowest view."""
    import configparser
    q = configparser.ConfigParser(strict=False)
    q.read_string(Path(path).read_text(errors="replace"))
    f = lambda s, k, d=0: float(q[s].get(k, d))  # noqa: E731
    return [dict(at=[float(v) for v in q[s]["POSITION"].split(",")], a=f(s, "IN_POINT"), b=f(s, "OUT_POINT"), wide=f(s, "MAX_FOV", 30), narrow=f(s, "MIN_FOV", 5)) for s in q.sections() if s.startswith("CAMERA_")]
