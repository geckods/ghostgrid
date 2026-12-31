"""The reconstruction in Assetto Corsa itself: a replay file (.acreplay, version 16) written from the scene's cars (``ghostgrid/scene.py``, i.e. our tables),
and the cameras of the films. One picture is one row of the replay (50 a second): the game moves no car and interpolates nothing.
The layout of the file was read off replays the game had written itself; ``template`` is a short one of the same car and circuit."""
import json
import struct
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from . import local, overlap

GAME = local.path("game") / "copy"           # our own copy of the game; the installed one is only read
FPS = 50
STILL = 20000.0                                          # ms: said to be the length of a row, so that the replay does not run on while a picture is drawn
HUBS = np.array([[.7225, .331, 1.4485], [-.7225, .331, 1.4485], [.7195, .331, -2.053], [-.7195, .331, -2.053]])  # wheel centres in the car model, LF RF LR RR
ORIGIN = np.array([0, .2800, -.4904])                   # the replay's point of the car in its model: with it the game reports every car where the table has it, to 1 mm
RADIUS, BASE = .331, 3.50
WHEEL = -10.6                                            # steering wheel per degree of the front wheels, and to the other side: read off replays of a driven Ferrari


def calm(known, short=.3, brief=1.0, rate=FPS):
    """For the eye only; tables and scenes keep every sample's basis. A car must not flicker between solid and see-through: up to ``short`` s without a place between two known
    ones stay solid (it moves by a car's length or two there), up to ``brief`` s with a place between two unknown ones stay see-through. Also returned: s since the last or to the next known moment."""
    known, depth = known.copy(), np.zeros(known.shape)
    for k in known:
        for value, most in ((False, short), (True, brief)):
            e = np.flatnonzero(np.diff(np.r_[False, (k > 0) == value, False].astype(int)))
            for a, b in zip(e[::2], e[1::2]):
                if a > 0 and b < len(k) and b - a <= most * rate:
                    k[a:b] = 0 if value else 2
    for k, d in zip(known, depth):
        at = np.flatnonzero(k > 0)
        if len(at):
            j = np.arange(len(k))
            i = np.clip(np.searchsorted(at, j), 1, len(at) - 1) if len(at) > 1 else np.zeros(len(k), int)
            d[:] = np.minimum(np.abs(j - at[i]), np.abs(j - at[np.maximum(i - 1, 0)])) / rate
        else:
            d[:] = 9
    return known, depth


class Scene:
    """What scripts/scene.py wrote, at 50 rows a second."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self.info = json.loads((self.folder / "cars.json").read_text())
        self.codes = self.info["codes"]
        F = np.fromfile(self.folder / "cars.bin", "<f4").reshape(len(self.codes), -1, 10).astype(float)
        F[..., 3] = np.unwrap(F[..., 3], axis=1)
        t = self.info["start"] + np.arange(F.shape[1]) / self.info["rate"]
        self.t = np.arange(round((t[-1] - t[0]) * FPS)) / FPS + t[0]
        soft = CubicSpline(t, F[..., :9], axis=1)(self.t)
        # a cubic would swing around a stop or a jump: there the straight line between the two rows
        line = np.stack([[np.interp(self.t, t, F[c, :, k]) for k in range(9)] for c in range(len(F))]).transpose(0, 2, 1)
        self.F = np.where(np.abs(soft - line) < .05, soft, line)
        self.known = F[:, np.clip(np.round((self.t - t[0]) * self.info["rate"]).astype(int), 0, F.shape[1] - 1), 9]
        self.known, self.depth = calm(self.known)
        self.lap = self.info["lap"]

    def row(self, t):
        return int(np.clip(round((t - self.t[0]) * FPS), 0, len(self.t) - 1))

    def impossible(self, own, deep=.3, fade=.25):
        """0..1 for every car and picture: how far a car is left out of the view from ``own``. Where one of the two places is not known and the bodies would be in each other, the
        place is certainly wrong: the car is not drawn in the driver's lap. It fades within ``fade`` s. Two cars with known places are always shown as they are."""
        out, x, h = np.zeros(self.known.shape), self.F[own, :, :3:2], self.F[own, :, 3]
        ahead, left = np.column_stack([np.sin(h), np.cos(h)]), np.column_stack([np.cos(h), -np.sin(h)])
        for c in range(len(self.F)):
            d = self.F[c, :, :3:2] - x
            k = np.flatnonzero((np.hypot(*d.T) < 6.5) & ((self.known[c] == 0) | (self.known[own] == 0)))
            k = k[overlap.depth((d * ahead).sum(1)[k], (d * left).sum(1)[k], 0 * k, (self.F[c, :, 3] - h)[k]) > deep]
            if c != own and len(k):
                j = np.arange(len(h))
                i = np.clip(np.searchsorted(k, j), 0, len(k) - 1)
                out[c] = np.clip(1 - np.minimum(np.abs(j - k[i]), np.abs(j - k[np.maximum(i - 1, 0)])) / (fade * FPS), 0, 1)
        return out

    def rotation(self, c):
        """Turns the car's own axes (x left, y up, z ahead) into the world's."""
        return Rotation.from_euler("YXZ", np.column_stack([self.F[c, :, 3], -self.F[c, :, 4], self.F[c, :, 5]]))


def _angles(r):
    return -r.as_euler("YXZ")


def _parse(b):
    p = 12

    def text():
        nonlocal p
        n = struct.unpack_from("<I", b, p)[0]
        p += 4 + n
        return b[p - n:p].decode()
    head = [text() for _ in range(3)]
    cars, _, frames, things = struct.unpack_from("<4I", b, p)
    p += 16
    track = b[p:p + 4 + 12 * things]
    p += frames * len(track)
    names = [text() for _ in range(5)]
    n, wings = struct.unpack_from("<2I", b, p)
    size = 276 + 4 * wings
    row = np.frombuffer(b, np.uint8, size, p + 28 + (n // 2) * size)
    return dict(head=head, things=things, track=track, names=names, wings=wings, row=row)


def write_replay(path, scene, template, skins, sun=None, model="ks_ferrari_sf15t", weather=None, track=None, things=False):
    """``track``: another circuit than the template's; ``things``: it has the same moving things, otherwise none."""
    T = _parse(Path(template).read_bytes())
    if track:
        T["head"] = [T["head"][0], track, ""]
        if not things:
            T.update(things=0, track=T["track"][:4])
    n, S = len(scene.t), lambda v: struct.pack("<I", len(v.encode())) + v.encode()  # noqa: E731
    out = [struct.pack("<Id", 16, STILL), S(weather or T["head"][0]), S(T["head"][1]), S(T["head"][2]), struct.pack("<4I", len(scene.codes), n, n, T["things"])]
    around = np.tile(np.frombuffer(T["track"], np.uint8), (n, 1))
    if sun is not None:
        around[:, :4] = np.frombuffer(np.array([0, sun], "<f2").tobytes(), np.uint8)
    out.append(around.tobytes())
    half = lambda v: np.ascontiguousarray(np.asarray(v), "<f2").view(np.uint8).reshape(n, -1)  # noqa: E731
    full = lambda v: np.ascontiguousarray(np.asarray(v), "<f4").view(np.uint8).reshape(n, -1)  # noqa: E731
    for c, code in enumerate(scene.codes):
        F, R = scene.F[c], scene.rotation(c)
        v, s = np.maximum(F[:, 6], 0), F[:, 7]
        row = np.tile(T["row"], (n, 1))
        body = F[:, :3] + R.apply(np.tile(ORIGIN, (n, 1)))
        row[:, :12], row[:, 12:18] = full(body), half(_angles(R))
        ahead = np.gradient(F[:, 3], 1 / FPS)
        ahead = np.convolve(np.pad(ahead, 7, mode="edge"), np.ones(15) / 15, "valid")
        steer = np.clip((v - 3) / 7, 0, 1) * np.clip(np.arctan(BASE * ahead / np.maximum(v, 3)), -.35, .35)   # for show: what the bend driven asks for, not a measurement; a creeping car says nothing
        for k in range(4):
            at = full(F[:, :3] + R.apply(np.tile(HUBS[k], (n, 1))))
            hub = R * Rotation.from_euler("Y", steer) if k < 2 else R
            row[:, 20 + 12 * k:32 + 12 * k] = row[:, 92 + 12 * k:104 + 12 * k] = at
            row[:, 68 + 6 * k:74 + 6 * k] = half(_angles(hub))
            row[:, 140 + 6 * k:146 + 6 * k] = half(_angles(hub * Rotation.from_euler("X", (s / RADIUS) % (2 * np.pi))))
        vel = np.gradient(F[:, :3], 1 / FPS, axis=0)
        gear = np.clip(np.searchsorted([0, 27, 38, 48, 58, 67, 76, 84], v, side="right"), 1, 8)
        top = np.array([27, 38, 48, 58, 67, 76, 84, 95.0])[gear - 1]
        row[:, 164:170], row[:, 170:172] = half(vel), half(np.clip(12000 * v / top, 5000, 12000))
        row[:, 172:180] = half(np.tile((v / RADIUS)[:, None], (1, 4)))
        row[:, 180:204] = 0                              # no slip is drawn: we do not know it
        row[:, 212:214] = half(np.degrees(steer) * WHEEL)
        row[:, 216:218] = half(v / RADIUS)
        row[:, 220:224] = np.maximum(scene.t * 1000, 0).astype("<i4").view(np.uint8).reshape(n, 4)
        row[:, 234] = gear + 1
        row[:, 244], row[:, 245] = np.where(np.gradient(v, 1 / FPS) > -1, 200, 0), 0
        out += [S(model), S(code), S(""), S(scene.info["teams"][code]["team"]), S(skins[code]), struct.pack("<2I", n, T["wings"]), bytes(20), row.tobytes()[:-20], bytes(4)]
    order = list(range(1, len(scene.codes))) + [0]
    out.append(struct.pack("<I", 1) + b"".join(struct.pack("<5I", c, 0, 1, 0, 0) for c in order))
    Path(path).write_bytes(b"".join(out))


class Cameras:
    """The views of the films: trackside, chase, onboard and so on. Every one follows a car's drawn place; none is set by hand to a picture."""

    def __init__(self, scene, cuts=None, pitch=-19.5, sets=None):
        self.sets = sets or {}                            # the circuit's trackside cameras by the name of their set (``scene.tv``)
        self.s, self.pitch, self.cuts = scene, np.radians(pitch), cuts or json.loads((scene.folder / "cuts.json").read_text())
        self.ways, self.trail = {}, {}

    def pos(self, c, t):
        return np.array([np.interp(t, self.s.t, self.s.F[c, :, k]) for k in range(3)]).T

    def head(self, c, t):
        y = np.interp(t, self.s.t, self.s.F[c, :, 3])
        return np.array([np.sin(y), 0 * y, np.cos(y)]).T

    def soft_pos(self, c, t, w):
        return self.pos(c, t + np.arange(-4, 5) * w / 4).mean(0)

    def soft_head(self, c, t, w=.5):
        v = self.head(c, t + np.arange(-4, 5) * w / 4).mean(0)
        return v / np.linalg.norm(v)

    def way(self, c, t):
        """Where the car is going, not where it points: a car that spins does not turn the camera with it. Held while it stands or creeps."""
        if c not in self.ways:
            x, n = self.s.F[c, :, :3:2], int(.2 * FPS)
            v = (np.roll(x, -n, 0) - np.roll(x, n, 0)) * FPS / (2 * n)
            v[:n], v[-n:] = v[n], v[-n - 1]
            k = np.flatnonzero(np.hypot(*v.T) > 6)
            h = np.unwrap(np.arctan2(*v[k].T)) if len(k) else self.s.F[c, :1, 3]
            self.ways[c] = gaussian_filter1d(np.interp(np.arange(len(x)), k if len(k) else [0], h), .8 * FPS, mode="nearest")
        y = np.interp(t, self.s.t, self.ways[c])
        return np.array([np.sin(y), 0, np.cos(y)])

    def behind(self, c, t, back):
        """The place ``back`` metres before the car on the way it came: over the road, not behind the wall of a hairpin."""
        if c not in self.trail:
            x = gaussian_filter1d(self.s.F[c, :, :3], .3 * FPS, axis=0, mode="nearest")
            x = np.vstack([x[0] - self.way(c, self.s.t[0]) * 40, x])
            self.trail[c] = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))] + 1e-6 * np.arange(len(x)), x
        run, x = self.trail[c]
        q = np.interp(t + np.arange(-4, 5) * .1, self.s.t, run[1:]) - back
        return np.array([np.interp(q, run, x[:, k]).mean() for k in range(3)])

    def order(self, t):
        return np.argsort(-self.s.F[:, self.s.row(t), 7])

    def film(self, t):
        k = [q for q in self.cuts if q[0] <= t] or self.cuts[:1]
        when, kind, who, *o = k[-1]
        c = int(self.order(when + .01)[min(who, len(self.s.codes)) - 1]) if isinstance(who, (int, float)) else self.s.codes.index(who)
        o = dict(o[0]) if o else {}
        if kind == "feed":                                # the cars it holds are chosen at the cut and stay the same until the next
            o["cars"] = [c] + [int(q) for q in self.order(when + .01)[o["cars"][0] - 1:o["cars"][1]] if q != c] if "cars" in o else [c]
        return self.view(kind, c, t, o)

    def operator(self, at, cars, t, close=8.0, wide=30.0, room=.62):
        """Where a camera that stands at ``at`` points, and how far it is zoomed in, to hold ``cars``; the first is the one that must not leave the picture.
        ``close`` and ``wide``: the least and the most metres of height the picture shows at that car; ``room``: share of the picture's width for the cars."""
        d = np.array([self.pos(c, t) for c in cars]) + [0, .6, 0] - at
        far = np.linalg.norm(d, axis=1)
        yaw, pitch = np.arctan2(d[:, 0], d[:, 2]), np.arcsin(d[:, 1] / far)
        yaw = yaw[0] + (yaw - yaw[0] + np.pi) % (2 * np.pi) - np.pi
        least, most = (2 * np.arctan(q / 2 / far[0]) for q in (close, wide))
        span = min(np.ptp(yaw) / room, 2.4)
        fov = np.clip(2 * np.arctan(np.tan(span / 2) * 9 / 16), max(least, np.radians(1.5)), min(most, np.radians(50)))
        across = np.arctan(np.tan(fov / 2) * 16 / 9)      # half the picture's width
        off = np.clip((yaw.max() + yaw.min()) / 2 - yaw[0], -.45 * across, .45 * across)   # not behind the timing tower
        return np.array([yaw[0] + off, pitch[0] + np.clip((pitch.max() + pitch.min()) / 2 - pitch[0], -.28 * fov, .28 * fov), np.log(fov)])

    def view(self, kind, c, t, o={}):  # noqa: B006
        """Car, place, direction, vertical field of view in degrees."""
        up, f, fov, roll = np.array([0, 1.0, 0]), self.soft_head(c, t), 40, 0.0
        g = lambda k, d: o.get(k, d)  # noqa: E731
        side = np.array([f[2], 0, -f[0]])
        if kind == "chase":
            b = self.soft_pos(c, t, .5)
            at, look, fov = b - f * g("back", 8.5) + side * g("side", 0) + up * g("up", 2.6), b + f * 14 + up * .6, g("fov", 52)
        elif kind == "front":
            b = self.soft_pos(c, t, .5)
            at, look, fov = b + f * g("back", 9) + side * g("side", 1.5) + up * g("up", 1.3), b - f * 12 + up * .7, g("fov", 42)
        elif kind == "onboard":
            at = self.pos(c, t) - self.head(c, t) * .42 + up * 1.22
            look, fov = at + self.soft_head(c, t, .16) * 20 - up * 1.7, 60
        elif kind == "real":                              # the video's own lens and place on the car
            h = self.head(c, t)
            at = self.pos(c, t) - h * .15 + up * 1.035
            look, fov = at + h * 20 + up * 20 * np.tan(np.interp(t, self.s.t, self.s.F[c, :, 4]) + self.pitch), 2 * np.degrees(np.arctan(360 / 718))
        elif kind == "above":                             # high behind the car, along its way: who is where around it
            b = self.soft_pos(c, t, .4)
            at, look, fov = self.behind(c, t, g("back", 12)) + up * g("up", 6.5), b + self.way(c, t) * 5, g("fov", 55)
        elif kind == "heli":
            b, f = self.soft_pos(c, t, 2.5), self.soft_head(c, t, 3)
            side = np.array([f[2], 0, -f[0]])
            at, look, fov = b + f * g("back", -34) + side * g("side", 16) + up * g("up", 26), b + f * g("ahead", 14), g("fov", 46)
        elif kind == "feed":                              # one of the circuit's trackside cameras with somebody at it: cuts say which one
            at = np.array(self.sets[o["set"]][o["camera"]]["at"])
            q = np.array([self.operator(at, o.get("cars", [c]), t + e, **{k: o[k] for k in ("close", "wide", "room") if k in o}) for e in np.linspace(-1.2, 1.2, 25)])
            q[:, 0] = np.unwrap(q[:, 0])
            w = lambda s: (lambda v: v / v.sum())(np.exp(-.5 * (np.linspace(-1.2, 1.2, 25) / s) ** 2))  # noqa: E731
            yaw, pitch, fov = w(.2) @ q[:, 0], w(.3) @ q[:, 1], np.degrees(np.exp(w(.5) @ q[:, 2]))      # the hand on the zoom is slower than the pan
            look = at + 100 * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        elif kind == "broadcast":                         # a real camera of the broadcast, solved from its own pictures (web/broadcast_<race>.json)
            q = np.array(o["path"])                       # yaw, pitch, roll, vertical field of view in degrees, every ``every`` s from ``since`` on; then the place, if the camera travels
            x = np.clip((t - o["since"]) / o["every"], 0, len(q) - 1)
            i = int(np.clip(np.floor(x), 1, max(1, len(q) - 3)))
            k = np.arange(i - 1, min(i + 3, len(q)))      # the cubic through the four values around
            w = np.array([np.prod([(x - b) / (a - b) for b in k if b != a]) for a in k])
            yaw, pitch, roll = np.radians(w @ q[k, :3])
            at = w @ q[k, 4:7] if q.shape[1] > 4 else np.array(o["at"])
            fov = np.exp(w @ np.log(q[k, 3]))
            look = at + 100 * np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), np.cos(yaw) * np.cos(pitch)])
        elif kind == "tv":                                # the circuit's own trackside cameras
            u = (np.interp(t, self.s.t, self.s.F[c, :, 7]) / self.s.lap + self.s.info["first"]) % 1
            k = next((q for q in self.s.info["tv"] if (q["a"] <= u < q["b"] if q["a"] <= q["b"] else u >= q["a"] or u < q["b"])), self.s.info["tv"][0])
            at, look = np.array(k["at"]), self.soft_pos(c, t, .3) + up * .5
            fov = float(np.clip(np.degrees(2 * np.arctan(g("wide", 9) / np.linalg.norm(look - at))), 4, 50))
        else:
            raise ValueError(kind)
        d = look - at
        return dict(car=c, kind=kind, at=at, look=d / np.linalg.norm(d), fov=float(fov), t=float(t), roll=float(roll), hide=list(g("hide", [])))


def liveries(car, teams, codes, log=print):
    """A skin for every driver in the game's own car: red becomes the team's colour, white its second one, the sponsors go."""
    import subprocess
    import tempfile
    from concurrent.futures import ThreadPoolExecutor
    from PIL import Image
    from . import kn5, scene
    car = Path(car)
    tex = kn5.load(car / "Ferrari_SF15T.kn5")["tex"]
    old = car / "skins" / "00_default"
    look = {n: scene.image(tex[n]) for n in ("skin_00.dds", "TCam_DIFF.dds")}
    a = np.array(look["skin_00.dds"])                     # sponsors' names on the wings: plain colour instead
    for x0, y0, x1, y1, c in ((0, 1000, 700, 1330, (215, 12, 0)), (1405, 1110, 1815, 1295, (215, 215, 215))):
        b = a[y0:y1, x0:x1, :3]
        b[b.max(2) > 45] = c
    look["skin_00.dds"] = Image.fromarray(a)
    look.update({n: scene.image((old / n).read_bytes()) for n in ("DRIVER_Suit2.dds", "2016_Suit_DIFF.dds", "HELMET_2012.dds", "2016_Gloves_DIFF.dds", "DRIVER_Gloves.dds")})
    rgb = lambda h: .78 * (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255) ** 1.6 + .01  # noqa: E731    # the game's sun is strong: orange would turn yellow
    step = lambda a, b, v: (lambda u: u * u * (3 - 2 * u))(np.clip((v - a) / (b - a), 0, 1))  # noqa: E731

    def paint(im, one, two):
        a = np.asarray(im.convert("RGBA")).astype(np.float32) / 255
        q, hi, lo = a[..., :3], a[..., :3].max(2), a[..., :3].min(2)
        sat = np.where(hi > .02, (hi - lo) / np.maximum(hi, 1e-3), 0)
        red = step(.35, .6, sat) * step(.12, .25, hi) * (q[..., 0] >= q[..., 2])
        white = (1 - step(.12, .3, sat)) * step(.5, .75, hi)
        o = q * .3 + (hi * .5)[..., None] * .7
        o = o * (1 - white)[..., None] + (hi * white)[..., None] * two
        o = o * (1 - red)[..., None] + (np.clip(.75 + .35 * hi, 0, 1.1) * red)[..., None] * one
        return Image.fromarray((np.clip(np.dstack([o, a[..., 3]]), 0, 1) * 255).astype(np.uint8))

    def save(im, path):
        with tempfile.NamedTemporaryFile(suffix=".png") as f:
            im.save(f, "PNG", compress_level=1)
            f.flush()
            subprocess.run(["convert", "PNG:" + f.name, "-define", "dds:compression=dxt5", "-define", "dds:mipmaps=9", "-define", "dds:cluster-fit=false", "DDS:" + str(path)], check=True)
    jobs, links, seen = [], [], {}
    for code in codes:
        t = teams[code]
        second = seen.setdefault(t["team"], code) != code
        f = car / "skins" / f"f1_{code}"
        f.mkdir(exist_ok=True)
        for n, im in look.items():
            if n == "TCam_DIFF.dds":
                jobs.append((Image.new("RGBA", im.size, (235, 215, 0, 255) if second else (16, 16, 16, 255)), f / n))
            elif n == "HELMET_2012.dds":
                jobs.append((paint(im, np.array([.93, .93, .3]) if second else np.array([.94, .94, .94]), rgb(t["tag"])), f / n))
            elif second:                                  # the same as the first driver's
                links.append((car / "skins" / f"f1_{seen[t['team']]}" / n, f / n))
            else:
                jobs.append((paint(im, rgb(t["body"]), rgb(t["trim"])), f / n))
        jobs.append((Image.new("RGBA", (64, 32), (0, 0, 0, 0)), f / "EXT_Sponsor_DECALS.dds"))
        (f / "ui_skin.json").write_text(json.dumps(dict(skinname=code, drivername=code, country="", team=t["team"], number=str(t["number"]), priority=1)))
        Image.new("RGB", (64, 64), t["body"]).save(f / "livery.png")
    with ThreadPoolExecutor(10) as pool:
        list(pool.map(lambda j: save(*j), jobs))
    for a, b in links:
        b.write_bytes(a.read_bytes())
    log(f"{len(codes)} liveries, {len(jobs)} textures", flush=True)


def tube(points, radius, around=10, along=48):
    """A bent bar as a mesh: places, normals, texture places, triangles."""
    s = np.linspace(0, 1, len(points))
    c = CubicSpline(s, np.array(points, float), axis=0)
    u = np.linspace(0, 1, along)
    P, T = c(u), c(u, 1)
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    A = np.cross(T, [0, 1.0, 0])
    A /= np.maximum(np.linalg.norm(A, axis=1, keepdims=True), 1e-6)
    B = np.cross(A, T)
    a = np.linspace(0, 2 * np.pi, around + 1)
    N = np.cos(a)[None, :, None] * A[:, None] + np.sin(a)[None, :, None] * B[:, None]
    V = P[:, None] + radius * N
    i = (np.arange(along - 1)[:, None] * (around + 1) + np.arange(around)).ravel()
    w = around + 1
    tri = np.column_stack([i, i + 1, i + w, i + 1, i + w + 1, i + w]).ravel()
    return V.reshape(-1, 3), N.reshape(-1, 3), np.zeros((V.shape[0] * V.shape[1], 2)), tri


def halo(path):
    """The bar around the driver's head that the game's 2015 car does not have, where the video shows it."""
    from . import kn5
    ring = [[.27, .72, -.3], [.29, .8, -.02], [.27, .83, .3], [.15, .83, .56], [0, .82, .66], [-.15, .83, .56], [-.27, .83, .3], [-.29, .8, -.02], [-.27, .72, -.3]]
    post = [[0, .82, .66], [0, .7, .8], [0, .5, .95]]
    kn5.write(path, {}, [dict(name="f1_halo", shader="ksPerPixel", prop=dict(ksAmbient=.12, ksDiffuse=.12, ksSpecular=.35, ksSpecularEXP=30, ksEmissive=0, ksAlphaRef=0), tex=dict(txDiffuse="black.png"))],
              [dict(name="f1_halo_ring", mat=0, mesh=tube(ring, .027)), dict(name="f1_halo_post", mat=0, mesh=tube(post, .02, along=16))], solid=dict(black=(24, 26, 30, 255)))


class Words:
    """Order, clock, names above the cars. Drawn on the finished picture; the camera is known, so the names sit where the cars are."""

    def __init__(self, scene, plain=False, size=(1920, 1080), walls=False, note="Drawn in Assetto Corsa. Positions measured from the onboard videos. See-through car: place not known at that moment."):
        from PIL import ImageFont
        self.s, self.plain, self.size, self.note = scene, plain, size, note
        f = lambda n, b=True: ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if b else "") + ".ttf", n)  # noqa: E731
        self.driven = cKDTree(scene.F[:, ::5, :3:2].reshape(-1, 2)) if walls else None
        self.big, self.mid, self.small, self.tiny, self.tag = f(23), f(19), f(17, False), f(15, False), f(17)

    def seen(self, v):
        """Where the cars are on the picture: x, y, distance ahead of the camera."""
        i, (w, h) = self.s.row(v["t"]), self.size
        z = v["look"]
        x = np.cross(z, [0, 1.0, 0])
        x /= np.linalg.norm(x)
        d = self.s.F[:, i, :3] + [0, 1.3, 0] - v["at"]
        k = h / 2 / np.tan(np.radians(v["fov"]) / 2)
        far = d @ z
        return np.column_stack([w / 2 + k * (d @ x) / np.maximum(far, .1), h / 2 - k * (d @ np.cross(x, z)) / np.maximum(far, .1), far])

    def hidden(self, v, c, wide=7.0):
        """Between walls a car is only in sight if the straight line to it stays over road somebody drove on: no names above houses."""
        if self.driven is None or v["kind"] not in ("onboard", "real"):
            return False
        a, b = np.asarray(v["at"])[[0, 2]], self.s.F[c, self.s.row(v["t"]), :3:2]
        return bool(self.driven.query(a + np.linspace(0, 1, 2 + int(np.hypot(*(b - a)) / 4))[:, None] * (b - a))[0].max() > wide)

    def draw(self, im, v, own):
        from PIL import ImageDraw
        s, i, t = self.s, self.s.row(v["t"]), v["t"]
        d = ImageDraw.Draw(im, "RGBA")
        q, taken = self.seen(v), []
        dist = np.linalg.norm(s.F[:, i, :3] - v["at"], axis=1)
        reach = 420 * 40 / v["fov"]
        for c in np.argsort(dist) if v["kind"] not in ("feed", "broadcast") else ():      # television shows no names above the cars
            x, y, far = q[c]
            if far < 1 or dist[c] > reach or (c == own and (v["kind"] in ("onboard", "real") or dist[c] < 4)) or not (-20 < x < self.size[0] + 20 and 0 < y < self.size[1] + 40):
                continue
            if self.hidden(v, c) or c in v.get("gone", ()):
                continue
            if any(abs(a - x) < 78 and abs(b - y) < 32 for a, b in taken):
                continue
            taken.append((x, y))
            T = s.info["teams"][s.codes[c]]
            d.rounded_rectangle((x - 34, y - 30, x + 34, y - 4), 5, fill=(10, 12, 16, 205))
            d.rectangle((x - 29, y - 26, x - 25, y - 8), fill=T["tag"])
            d.text((x + 3, y - 17), s.codes[c], font=self.tag, fill=(255, 255, 255, 255 if s.known[c, i] else 130), anchor="mm")
        if v["kind"] in ("onboard", "real") and not s.known[own, i]:    # its own car cannot be drawn see-through from inside: say it
            say = f"{s.codes[own]}'s own place is not measured at this moment"
            w = d.textlength(say, font=self.big)
            d.rounded_rectangle((self.size[0] / 2 - w / 2 - 16, 74, self.size[0] / 2 + w / 2 + 16, 116), 8, fill=(150, 30, 20, 215))
            d.text((self.size[0] / 2, 95), say, font=self.big, fill="white", anchor="mm")
        if self.plain:
            return im
        if v["kind"] == "broadcast":                      # nothing in front of the cars that the broadcast does not have there: a clock where it shows the lap
            d.rectangle((91, 44, 335, 178), fill=(10, 12, 16, 205))
            d.text((213, 86), "LAP 1", font=self.big, fill="white", anchor="mm")
            d.text((213, 134), f"{t:.1f} s", font=self.big, fill=(200, 206, 212), anchor="mm")
            d.rounded_rectangle((60, self.size[1] - 40, 84 + d.textlength(self.note, font=self.tiny), self.size[1] - 12), 8, fill=(10, 12, 16, 150))
            d.text((72, self.size[1] - 26), self.note, font=self.tiny, fill=(255, 255, 255, 215), anchor="lm")
            return im
        n = len(s.codes)
        d.rounded_rectangle((36, 36, 266, 98 + n * 31), 12, fill=(10, 12, 16, 200))
        d.text((54, 66), "LAP 1", font=self.big, fill="white", anchor="lm")
        d.text((250, 66), "grid" if t < 0 else f"{t:.1f} s", font=self.mid, fill="white", anchor="rm")
        order = np.argsort(-s.F[:, i, 7])
        lead = s.F[order[0], i, 7]
        for k, c in enumerate(order):
            y, T, on = 108 + k * 31, s.info["teams"][s.codes[c]], s.known[c, i] > 0
            if c == own:
                d.rectangle((42, y - 15, 260, y + 15), fill=(255, 255, 255, 42))
            d.text((78, y), str(k + 1), font=self.small, fill=(154, 163, 173), anchor="rm")
            d.rectangle((86, y - 11, 92, y + 11), fill=T["tag"])
            d.text((102, y), s.codes[c], font=self.mid, fill="white" if on else (123, 130, 138), anchor="lm")
            d.text((250, y), "" if k == 0 else f"+{lead - s.F[c, i, 7]:.0f} m", font=self.small, fill=(200, 206, 212) if on else (123, 130, 138), anchor="rm")
        w, h = self.size
        d.rounded_rectangle((w - 330, h - 90, w - 36, h - 34), 12, fill=(10, 12, 16, 200))
        d.rectangle((w - 316, h - 78, w - 308, h - 46), fill=s.info["teams"][s.codes[own]]["tag"])
        d.text((w - 296, h - 62), s.codes[own], font=self.big, fill="white", anchor="lm")
        d.text((w - 52, h - 62), f"{max(0, s.F[own, i, 6] * 3.6):.0f} km/h", font=self.big, fill="white", anchor="rm")
        d.rounded_rectangle((288, h - 62, 300 + d.textlength(self.note, font=self.tiny) + 12, h - 34), 8, fill=(10, 12, 16, 150))
        d.text((300, h - 48), self.note, font=self.tiny, fill=(255, 255, 255, 215), anchor="lm")
        return im


def road_model(scene_folder, out, pictures="tex_road"):
    """The measured road (``scene.surface``) as a model of the game."""
    import subprocess
    from concurrent.futures import ThreadPoolExecutor
    from . import kn5
    road = json.loads((scene_folder / "road.json").read_text())
    blob, names = (scene_folder / "road.bin").read_bytes(), [p["tex"] for p in road["parts"]]
    dds = lambda n: out / n.replace(".webp", ".dds")  # noqa: E731

    def convert(n):
        subprocess.run(["convert", str(scene_folder / pictures / n), "-define", "dds:compression=dxt5", "-define", "dds:mipmaps=8", "-define", "dds:cluster-fit=false", str(dds(n))], check=True)
        return dds(n).read_bytes()
    with ThreadPoolExecutor(6) as pool:
        tex = {f"road_{n}": b for n, b in zip(names, pool.map(convert, names))}
    mats, meshes = [], []
    for i, p in enumerate(road["parts"]):
        a, n = p["at"], p["nv"]
        V = [np.frombuffer(blob, "<f4", n * k, a + n * o).reshape(n, k) for k, o in ((3, 0), (3, 12), (2, 24))]
        tri = np.frombuffer(blob, "<u4", p["ni"], a + n * 32)
        mats.append(dict(name=f"measured_road_{i}", shader="ksPerPixelAT", atest=1, prop=dict(ksAmbient=.17, ksDiffuse=.13, ksSpecular=.02, ksSpecularEXP=5, ksEmissive=0, ksAlphaRef=.5), tex=dict(txDiffuse=f"road_{names[i]}")))
        for k in range(0, len(tri), 60000):
            u, j = np.unique(tri[k:k + 60000], return_inverse=True)
            meshes.append(dict(name=f"measured_road_{i}_{k}", mat=i, mesh=(*(v[u] for v in V), j.reshape(-1)), shadow=0))
    kn5.write(out / "measured_road.kn5", tex, mats, meshes)
    for n in names:
        dds(n).unlink()
    return len(meshes)


def track(source, files, models, scene_folder, out, log=print):
    """The game's circuit with its walls on the measured ones and the measured road laid on it: everything ``scripts/scene.py`` did to ``models``, written as a circuit of the game."""
    import shutil
    from . import kn5
    source, out = Path(source), Path(out)
    shutil.copytree(source, out, dirs_exist_ok=True, copy_function=lambda a, b: None if Path(b).exists() and Path(a).name not in files else shutil.copyfile(a, b))
    for f, m in zip(files, models):
        kn5.patch(source / f, out / f, m["mesh"])
    n = road_model(scene_folder, out)
    ini = (source / "models.ini").read_text(errors="replace").replace("\r\n", "\n")
    k = ini.count("[MODEL_")
    (out / "models.ini").write_text(f"[MODEL_{k}]\nFILE=measured_road.kn5\nPOSITION=0,0,0\nROTATION=0,0,0\n\n" + ini)
    log("circuit for the game:", out.name, n, "pieces of road", flush=True)
