"""One table per car, ten samples a second, from the poses of ``street.py``. Same rule as for the paint method: measured (a recognised picture
within 0.13 s), inferred (between two recognised pictures at most 1 s apart) or gap with its reason. Nothing is made up."""
import csv
import json
from functools import partial
from pathlib import Path
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter

from . import street_map, street_steady, street_unfold
from .onboard_merge import CAMERA_LEFT

RATE, NEAR, BRIDGE = 10, .13, 1.01   # pictures are 0.2 s apart and clocks move by a few ms: a gap of one second stays one second
BEFORE = -5                        # s: tables begin here where the grid was looked at; what is before t = 0 goes into start.csv
REACT = .25                        # s: nobody is moving yet so long after the lights went out (drivers need about 0.2 s, then the car has to)
LEAST = 25                         # recognised points a picture needs
SECOND = .5                        # weight of a point found at the second look only (street_again): those places scatter about twice as much
FIELDS = ("t_s", "lap", "s_m", "dist_m", "lateral_offset_m", "basis", "sigma_m", "to_left_wall_m", "to_right_wall_m", "heading_rad", "speed_mps", "points", "nearest_car", "nearest_along_m", "gap_reason", "camera")
SHARED = Path(__file__).resolve().parents[1] / "data" / "cameras.json"
CAMERAS = ("top", "side", "visor", "rear", "other_car", "own_motion")      # other_car: not its own camera, see street_seen; own_motion: chained from picture to picture, see street_spin
TALL = (.20, .25, .30, .20)         # m: how far the height of each camera may be from its own median ...
FLAT, OFF = 4.0, .08                # ... and per metre further than FLAT from the line: the road's surface is only known on the road, not on the run-off beside it


def walls(road, cloud, step=2.0, reach=5.0, length=None):
    """Nearest upright surface left and right of the reference line, m, from the map's own points 0.2 to 1.2 m above the road. NaN: too few points."""
    X = cloud[road.tree.query(cloud[:, :2])[0] < 16]
    s, d, h = road.project(X)
    ok = (h > .2) & (h < 1.2)
    s, d, out = s[ok], d[ok], []
    L = length or road.length
    grid = np.arange(0, L, step)
    for sign in (1, -1):
        w = np.full(len(grid), np.nan)
        for i, g in enumerate(grid):
            x = np.sort(sign * d[(np.abs((s - g + L / 2) % L - L / 2) < reach) & (sign * d > .8)])
            if len(x) < 6:
                continue
            n = np.searchsorted(x, x + .5) - np.arange(len(x))
            k = np.flatnonzero(n >= max(5, .3 * n.max()))
            if len(k):
                w[i] = np.median(x[k[0]:k[0] + n[k[0]]])
        good = np.isfinite(w)
        if not good.any():
            out.append(w)
            continue
        m = median_filter(np.interp(grid, grid[good], w[good], period=L), 7, mode="wrap")
        m[~good | (np.abs(w - m) > .6)] = np.nan
        out.append(sign * m)
    return grid, out[0], out[1]


def _nearest(at, x, v):
    """The value of the sample next to ``at``; unlike a straight line between two it keeps what is not known."""
    i = np.clip(np.searchsorted(x, at), 1, len(x) - 1)
    return v[np.where(at - x[i - 1] < x[i] - at, i - 1, i)]


def sigma(points):
    """Sideways, m. From cars seen 6 to 22 m ahead, two thirds of the differences, split evenly between the two cars. The detector's own
    error is still in it, so this is an upper limit."""
    return np.hypot(.11, 6.5 / np.maximum(points, 1))


def load(folder, code, late=np.zeros_like):
    again = folder.with_name(folder.name + "_again")    # second looks first: where a picture is in both, the first one listed is kept
    more = [np.column_stack([r[:, :17], np.full(len(r), -2.0), r[:, 18:]])[r[:, 14] >= LEAST] for r in (np.load(p)["rows"] for p in sorted(again.glob(f"{code}_?????.npz")))]
    parts = more + [np.load(p)["rows"] for p in sorted(folder.glob(f"{code}_?????.npz"))]
    parts = [p if p.shape[1] > 18 else np.column_stack([p, np.where(p[:, 14] > 0, 0, -1)]) for p in parts if len(p)]
    if not parts:
        return None
    r = np.vstack(parts)
    r[:, 0] += late(r[:, 0])
    r[r[:, 18] >= 5, 18] = 0                            # a car's own lens above the driver is still the top camera
    return r[np.unique(np.round(r[:, 0], 3), return_index=True)[1]]


def place(r, road, length, ground=None):
    """Recognised pictures that are also possible (height, heading). Columns t, s (unwrapped), d, heading against the line, points, height, camera.
    ``ground``: another road surface for the height, when the car is not on ``road`` (pit lane)."""
    q = r[r[:, 14] >= LEAST]
    if len(q) < 8:
        return np.zeros((0, 7))
    cam = q[:, 18].astype(int)
    # one camera at a time: a picture solved with another lens than its neighbours is a false fit
    e = np.searchsorted(q[:, 0], [q[:, 0] - 1.5, q[:, 0] + 1.5])
    n = np.array([np.r_[0, np.cumsum(cam == k)] for k in range(len(CAMERAS))])
    share = (n[cam, e[1]] - n[cam, e[0]]) / np.maximum(e[1] - e[0], 1)
    s, d, h = road.project(q[:, 2:5])
    if ground is not None:
        h = ground.project(q[:, 2:5])[2]
    f = q[:, 5:14].reshape(-1, 3, 3)[:, 2] * np.where(cam == 3, -1, 1)[:, None]
    yaw = np.arctan2(f[:, 1], f[:, 0]) - road.heading(s)
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi
    ok = (share > .5) & (np.abs(yaw) < 1.2)
    for k in range(4):
        w = cam == k
        if w.any():
            ok[w] &= np.abs(h[w] - np.median(h[w])) < TALL[k] + OFF * np.maximum(0, np.abs(d[w]) - FLAT)
    s = s + np.round((q[:, 16] - s) / length) * length   # the rough place says which lap; it is good to a few tens of metres
    return np.column_stack([q[:, 0], s, d, yaw, q[:, 14] * np.where(q[:, 17] == -2, SECOND, 1), h, cam])[ok]


def middle(A, offsets, ahead=(0, 0, 0, 0)):
    """From the camera to the car's middle, and along the car to where the top camera would be (``ahead``: m to add). The visor turns with
    the head, so there the direction of travel gives the car's heading."""
    A = A.copy()
    for k in range(len(CAMERAS)):
        w = np.flatnonzero(A[:, 6] == k)
        if not len(w):
            continue
        if k == 2:
            a, b = np.maximum(w - 1, 0), np.minimum(w + 1, len(A) - 1)
            ds, dd, dt = A[b, 1] - A[a, 1], A[b, 2] - A[a, 2], A[b, 0] - A[a, 0]
            A[w, 3] = np.where((ds > 1) & (dt < 1), np.arctan2(dd, np.maximum(ds, 1)), 0)
        A[w, 2] -= offsets[k] * np.cos(A[w, 3])
        A[w, 1] += ahead[k]
    return A


def switches(A, reach=1.2, wait=1.6):
    """At every change of camera: (from, to, t, s, jump of the sideways place in m), both sides carried to the middle by straight lines."""
    out = []
    for i in np.flatnonzero(np.diff(A[:, 6]) != 0):
        a, b = A[max(0, i - 8):i + 1], A[i + 1:i + 10]
        a, b = a[(a[:, 6] == A[i, 6]) & (a[:, 0] > A[i, 0] - reach)], b[(b[:, 6] == A[i + 1, 6]) & (b[:, 0] < A[i + 1, 0] + reach)]
        if len(a) < 4 or len(b) < 4 or b[0, 0] - a[-1, 0] > wait:
            continue
        m = (a[-1, 0] + b[0, 0]) / 2
        out.append((A[i, 6], A[i + 1, 6], m, A[i, 1], np.polyval(np.polyfit(b[:, 0] - m, b[:, 2], 1), 0) - np.polyval(np.polyfit(a[:, 0] - m, a[:, 2], 1), 0)))
    return np.array(out).reshape(-1, 5)


def offsets(circuit, code):
    """Metres left of the car's middle of each camera (the fixed one, and what the cars behind said about the others), metres to add along
    the car, and the uncertainty of the offset. They belong to the cars, so they are the same for every circuit: ``data/cameras.json``, unless the session
    has an ``offsets.json`` of its own. A camera that is not in the file gives no sideways place."""
    p = circuit.work / "offsets.json"
    known = json.loads((p if p.exists() else SHARED).read_text())
    get = lambda k, d: known.get(code, {}).get(k, known.get("all", {}).get(k, d))  # noqa: E731
    return [CAMERA_LEFT] + [get(k, np.nan) for k in CAMERAS[1:]], [0.] + [get(k + "_ahead", 0.) for k in CAMERAS[1:]], np.array([0.] + [get(k + "_sigma", 0.) for k in CAMERAS[1:]])


def clean(A):
    """Drops pictures out of line with their neighbours: up to four on each side, within 0.9 s, a curve through at least five, a line through four."""
    if len(A) < 8:
        return A
    keep = np.ones(len(A), bool)
    around = np.array([-4, -3, -2, -1, 1, 2, 3, 4])
    for _ in range(3):
        B = A[keep]
        j = np.arange(len(B))[:, None] + around
        there = (j >= 0) & (j < len(B))
        j = np.clip(j, 0, len(B) - 1)
        x = B[j, 0] - B[:, :1]
        there &= np.abs(x) < .9
        n, bad = there.sum(1), np.zeros(len(B), bool)
        P = np.stack([np.ones_like(x), x, np.where(n[:, None] >= 5, x * x, 0)], 2) * there[:, :, None]
        M = P.transpose(0, 2, 1) @ P
        M[n < 5, 2, 2] = 1                              # no curve
        M[n < 4] = np.eye(3)
        for c, tol in ((1, 1.5), (2, .35)):
            y = B[j, c] - B[:, c:c + 1]
            p = np.linalg.solve(M, (P * y[:, :, None]).sum(1)[:, :, None])[:, :, 0]
            e = np.where(there, np.abs((P * p[:, None]).sum(2) - y), np.nan)
            e[n < 4] = 0
            bad |= (n >= 4) & (np.abs(p[:, 0]) > np.maximum(tol, 5 * np.nanmedian(e, 1)))
        if not bad.any():
            break
        keep[np.flatnonzero(keep)[bad]] = False
    return A[keep]


def lap_shape(s, e, v, length, cells=120, rounds=6):
    """What the feed's place is off by, ``e`` at places ``s`` (unwrapped) and speeds ``v``, is mostly the same on every lap, as its line of the lap is not the map's. That part
    as a function of place and speed: the median over the car's laps, each with its own level, and the feed's delay times how much slower than usual the car is there."""
    lap, k = np.unique(np.floor(s / length).astype(int), return_inverse=True)[1], (s % length / length * cells).astype(int) % cells

    def middle(x):
        m = np.array([np.median(x[k == i]) if (k == i).any() else np.nan for i in range(cells)])
        return np.interp(np.arange(cells), np.flatnonzero(np.isfinite(m)), m[np.isfinite(m)], period=cells)
    p, late, usual = np.zeros(cells), 0.0, middle(v)
    dv = v - usual[k]
    odd = np.abs(dv) > 5
    for _ in range(rounds):
        r = e - p[k] - late * dv
        level = np.array([np.median(r[lap == i]) for i in range(lap.max() + 1)])
        p = gaussian_filter1d(middle(e - late * dv - level[lap]), 1.0, mode="wrap")
        if odd.sum() > 200:
            late = float(np.clip(np.median(((e - p[k] - level[lap]) / np.where(odd, dv, 1))[odd]), -1, 1))
    at = lambda x, y: np.interp(x % length / length * cells - .5, np.arange(cells), y, period=cells)  # noqa: E731
    return lambda x, w: at(x, p) + late * (w - at(x, usual))


def carried(t, rough, A, at_pictures, length, near=100):
    """Places for times ``t`` from the feed's ``rough`` ones, corrected by pictures ``A`` (t, place, ...), where the feed says ``at_pictures``: the part of the error that comes
    back every lap by place, the rest straight between pictures, and beyond the first and last one as it was in the ``near`` pictures there (the very last
    ones, seen in passing between two cameras, can be false ones)."""
    e = A[:, 1] - at_pictures
    ok = np.isfinite(e)
    if ok.sum() < 500 or np.ptp(A[ok, 1]) < 3 * length:                  # too few laps to tell the two parts apart
        return rough + np.interp(t, A[ok, 0], e[ok])
    T, e, s = A[ok, 0], e[ok], A[ok, 1]
    q = np.isfinite(rough)
    v = np.interp(t, t[q], gaussian_filter1d(np.gradient(rough[q], t[q]), 3)) if q.sum() > 9 else np.zeros(len(t))
    w = np.interp(T, t, v)
    f = lap_shape(s, e, w, length)
    rest = e - f(s, w)
    level = np.interp(t, T, rest)
    level = np.where(t > T[-1], np.median(rest[-near:]), np.where(t < T[0], np.median(rest[:near]), level))
    x = rough + level
    for _ in range(5):                                                   # the shape is by the true place
        x = rough + level + f(np.where(np.isfinite(x), x, 0), v)
    return x


def farther(s, d, known, slack=1.5, back=60, cost=10):
    """Known samples that cannot be: a car does not get farther sideways than it drove (``slack`` m of noise). Of samples that contradict each other the longest row that fits together stays.
    ``cost``: that many samples have to speak for a jump before it is believed. Only bites at walking pace: false matches after a spin put a standing car 12 m further."""
    k = np.flatnonzero(known & np.isfinite(s) & np.isfinite(d))
    out = np.zeros(len(s), bool)
    if len(k) < 3:
        return out
    way = np.cumsum(np.abs(np.diff(np.where(np.isfinite(s), s, 0), prepend=0)))[k]
    y, best, last = d[k], np.ones(len(k)), np.full(len(k), -1)
    for i in range(1, len(k)):
        j = np.arange(i - 1, max(i - 1 - back, -1), -1)
        g = best[j] - cost * (np.abs(y[i] - y[j]) > slack + way[i] - way[j])
        q = int(np.argmax(g))
        best[i], last[i] = 1 + g[q], j[q]
    i, keep = int(np.argmax(best)), np.zeros(len(k), bool)
    while i >= 0:
        keep[i], i = True, last[i]
    out[k[~keep]] = True
    return out


def turned(t, known, yaw, speed, angle=.6, pace=15.0, lost=.5):
    """Known samples after a spin: a car last seen ``angle`` rad across the road and then lost may stand backwards, and the map knows the road in one direction only: what is
    recognised there is a false match (SAI in Monaco, "seen" facing the tunnel while the video looks back at the marshals). They count again once the car drives ``pace`` m/s."""
    k, out = np.flatnonzero(known), np.zeros(len(t), bool)
    for a, b in zip(k[:-1], k[1:]):
        if abs(yaw[a]) > angle and t[b] - t[a] > lost and speed[a:b + 1].min() < pace and not out[a]:
            fast = np.flatnonzero(speed[b:] > pace)
            out[b:b + fast[0] if len(fast) else len(t)] = True
    return out & known


def slots(circuit, tabs, step=8.0):
    """{car: place on the grid} for cars no picture shows there. Known: the order on the grid (the feed's), and that slots are ``step`` m apart (the rules; the measured ones are).
    The ladder is laid through the cars that are seen. A car that started from the pit lane or late has no such place."""
    from . import fetch
    from .session import Session, epoch
    see, number = Session(circuit.key), {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}
    first = {}
    for r in sorted(fetch.get(f"position?session_key={circuit.key}"), key=lambda r: r["date"]):
        if epoch(r["date"]) - see.t0 < circuit.lights_t:
            first[r["driver_number"]] = r["position"]
    known, lost = [], []
    for c, r in tabs.items():
        w = (r["t"] < circuit.lights_t) & (r["basis"] == "measured")
        p = first.get(number[c])
        if p is None:
            continue
        if w.sum() >= 10:
            known.append((p, float(np.median(r["s"][w]))))
        elif not w.any():
            lost.append((c, p))
    if len(known) < 6 or not lost:
        return {}
    p, s = np.array(known, float).T
    a = float(np.median(s + step * p))
    if np.median(np.abs(s + step * p - a)) > step / 2:
        return {}
    out = {}
    for c, q in lost:
        t, v = street_steady.channel(circuit.key, number[c])
        w = (t > circuit.lights_t - 4) & (t < circuit.lights_t - .5)
        if circuit.place(c, circuit.lights_t + 3) > -300 and w.any() and np.median(v[w]) < 3:       # driving then: through the pit lane
            out[c] = a - step * q
    return out


def standing(A, lights):
    """On the grid a car has one place: the median of its pictures in the last 5 s before the lights go out (single pictures scatter by a metre or two)."""
    w = (A[:, 0] > lights - 5) & (A[:, 0] < lights + .1)
    if w.sum() < 5 or np.median(np.abs(A[w, 1] - np.median(A[w, 1]))) > 3:
        return A[A[:, 0] >= lights + .1]               # too few to tell a place from a false one
    A = A[(A[:, 0] >= lights - 5)]
    w = A[:, 0] < lights + .1
    A[w, 1:4] = np.median(A[w, 1:4], 0)
    last = np.flatnonzero(w)[-1]                        # still there until somebody can have reacted; ``table`` calls that inferred
    held = A[last].copy()
    held[0] = lights + REACT
    if np.abs(A[:, 0] - held[0]).min() < NEAR:          # a picture of its own is better
        return A
    A = np.vstack([A, held])
    return A[np.argsort(A[:, 0], kind="stable")]


def table(args):
    """One car as columns, from ``begin`` to ``stop`` (s)."""
    circuit, code, folder, begin, stop = args
    road, raw, whole = street_map.Road.load(circuit.work / "road.npz"), street_map.frame(circuit.work), street_unfold.load(circuit.work)
    late = partial(circuit.late, code)

    def put(q, ground=None):
        """Places on the map's own line, and from there on the whole one; none in a joint of the map."""
        q = q.copy()
        q[:, 16] *= raw.length / road.length
        A = place(q, raw, raw.length, ground)
        if whole is not None and len(A):
            A = A[~whole.inside(A[:, 1])]
            A[:, 1] = whole(A[:, 1])
        for a, b in circuit.facts.get("map_joints", []) if len(A) else []:      # a single one, in a map that is whole otherwise
            A = A[(A[:, 1] % road.length < a) | (A[:, 1] % road.length > b)]
        return A
    r = load(folder, code, late)
    if r is None:
        return code, None
    grid = load(folder.parent / (folder.name + "_grid"), code, late)      # the seconds before t = 0
    if grid is not None and len(grid):
        r = np.vstack([grid[grid[:, 0] < r[0, 0] - .05], r]) if len(r) else grid
    rough_at = lambda q: circuit.place(code, q[:, 0]) * road.length / circuit.length  # noqa: E731    today's lap count, not the one stored with the picture
    r[:, 16] = rough_at(r)
    A = put(r)
    r3 = load(folder.parent / (folder.name + "_rear"), code, late)
    if r3 is not None and len(r3):                      # pictures of the camera that looks back
        r3 = r3.copy()
        r3[:, 16] = rough_at(r3)
        r3[r3[:, 18] >= 3, 18] = 3
        B = put(r3)
        i = np.clip(np.searchsorted(A[:, 0], B[:, 0]), 1, max(len(A) - 1, 1))
        lone = np.minimum(np.abs(A[i, 0] - B[:, 0]), np.abs(A[i - 1, 0] - B[:, 0])) > .1 if len(A) > 1 else np.ones(len(B), bool)
        A = np.vstack([A, B[lone]])
        A = A[np.argsort(A[:, 0], kind="stable")]
        r = np.vstack([r, r3[r3[:, 14] > 0]])
        r = r[np.lexsort((-r[:, 14], np.round(r[:, 0], 2)))]
        r = r[np.unique(np.round(r[:, 0], 2), return_index=True)[1]]
    tunnel = circuit.work / "tunnel" / "road.npz"
    high = float(np.median(A[A[:, 6] == 0, 5])) if (A[:, 6] == 0).any() else np.nan
    if tunnel.exists():                                 # the weak stretch comes from its own map, where that has been run
        from .street_patch import Piece
        piece, r2 = Piece(tunnel), load(folder.parent / (folder.name + "_tunnel"), code, late)
        if r2 is not None and len(r2):
            r2[:, 16] = rough_at(r2)
            B = place(r2, piece, road.length)
            inside = lambda s: (s % road.length > piece.weak[0] + 20) & (s % road.length < piece.weak[1] - 20)  # noqa: E731
            at = np.searchsorted(r2[:, 0], A[:, 0])
            near = np.minimum(np.abs(r2[np.clip(at, 0, len(r2) - 1), 0] - A[:, 0]), np.abs(r2[np.clip(at - 1, 0, len(r2) - 1), 0] - A[:, 0])) < .5
            A = np.vstack([A[~(inside(A[:, 1]) & near)], B[inside(B[:, 1])]])
            A = A[np.argsort(A[:, 0], kind="stable")]
            A = A[np.r_[True, np.diff(A[:, 0]) > .005]] if len(A) else A
            r = np.vstack([r, r2])
            r = r[np.lexsort((-r[:, 14], np.round(r[:, 0], 2)))]
            r = r[np.unique(np.round(r[:, 0], 2), return_index=True)[1]]
        weak = piece.weak
    else:
        weak = (0, 0)
    lane = circuit.work / "pit" / "road.npz"
    r2 = load(folder.parent / (folder.name + "_pit"), code, late) if lane.exists() else None
    if r2 is not None and len(r2):
        from .street_patch import Piece
        from .street_regimes import pits
        ground = Piece(lane)
        r2[:, 16] = rough_at(r2)
        B = put(r2, ground)
        for a, b in pits(circuit.key).get(code, []):
            w = (B[:, 0] > a - 1) & (B[:, 0] < b + 2)
            A = np.vstack([A[(A[:, 0] < a - 1) | (A[:, 0] > b + 2)], B[w]])
        A = A[np.argsort(A[:, 0], kind="stable")]
        r = np.vstack([r, r2[r2[:, 14] > 0]])
        r = r[np.lexsort((-r[:, 14], np.round(r[:, 0], 2)))]
        r = r[np.unique(np.round(r[:, 0], 2), return_index=True)[1]]
    own = offsets(circuit, code)
    A = middle(A, *own[:2])
    A = clean(A[np.isfinite(A[:, 2])])                  # a camera whose distance from the middle is not known gives no sideways place
    A = standing(A, circuit.lights_t)
    end = min(max([circuit.end(code), *(q.get("until", q["to"]) for q in circuit.facts.get("spins", []) if q["car"] == code)]), stop)      # its own pictures go on after the feed has let it go
    t = np.arange(round(begin * RATE), np.ceil(end * RATE - 1e-6)) / RATE
    n = len(t)
    val, basis, reason = np.full((n, 4), np.nan), np.full(n, "gap", object), np.full(n, "", object)
    cam = np.full(n, -1)
    rough = circuit.place(code, t) * road.length / circuit.length
    if len(A) > 8:
        j = np.searchsorted(A[:, 0], t)
        a, b = np.clip(j - 1, 0, len(A) - 1), np.clip(j, 0, len(A) - 1)
        inside, gap = (j > 0) & (j < len(A)), A[b, 0] - A[a, 0]
        near = np.minimum(np.where(j > 0, np.abs(t - A[a, 0]), 9), np.where(j < len(A), np.abs(A[b, 0] - t), 9))
        u = np.where(gap > 0, (t - A[a, 0]) / np.maximum(gap, 1e-9), 0)
        got = A[a, 1:5] * (1 - u)[:, None] + A[b, 1:5] * u[:, None]
        meas = inside & (near <= NEAR) & (gap <= .5)
        inf = inside & ~meas & (gap <= BRIDGE)
        val[meas | inf] = got[meas | inf]
        cam[meas | inf] = A[np.where(u < .5, a, b), 6][meas | inf]
        basis[meas], basis[inf] = "measured", "inferred"
        k = np.flatnonzero(A[:, 0] == circuit.lights_t + REACT)
        if len(k) and k[0] > 0:                         # standing after the last picture of the grid: known without a picture
            basis[meas & (t > A[k[0] - 1, 0] + NEAR) & (t < A[k[0], 0] + NEAR) & ~((k[0] + 1 < len(A)) & (np.abs(t - A[min(k[0] + 1, len(A) - 1), 0]) <= NEAR))] = "inferred"
        spread = np.where(inf, .25 * gap, 0)
    else:
        spread = np.zeros(n)
    none = basis == "gap"
    i = np.clip(np.searchsorted(r[:, 0], t), 0, len(r) - 1)
    i0 = np.maximum(i - 1, 0)
    i = np.where(np.abs(r[i0, 0] - t) < np.abs(r[i, 0] - t), i0, i)
    seen = np.abs(r[i, 0] - t) < .21
    view = np.maximum(r[i, 17], -1).astype(int) if r.shape[1] > 17 else np.full(n, -1)
    words = {-1: "not_consistent", 0: "not_recognised", 1: "rear_camera", 2: "helmet_camera", 3: "other_picture"}
    reason[none] = np.where(seen, np.array([words[v] for v in view], object), "no_picture_processed")[none]
    if len(A) > 8:                                      # in a gap: the driven distance, moved to fit the recognised pictures around it
        rough = carried(t, rough, A, rough_at(A), road.length)
    s = np.where(none, rough, val[:, 0])
    v = np.gradient(s, t) if n > 2 else np.zeros(n)
    v[none | np.roll(none, 1) | np.roll(none, -1)] = np.nan
    sig = np.where(none, np.nan, np.hypot(sigma(val[:, 3]) * np.where((s % road.length > weak[0]) & (s % road.length < weak[1]), 2, 1), np.hypot(spread, own[2][np.maximum(cam, 0)])))
    return code, dict(t=t, s=s, d=val[:, 1], cam=cam, yaw=val[:, 2], points=val[:, 3], basis=basis, reason=reason, sigma=sig, v=v, height=high,
                      pictures=len(r), used=len(A))


def start(tabs, out):
    """``start.csv``: the same for the seconds before t = 0, where the pictures of the grid were processed (``street.py grid``)."""
    with (out / "start.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(("car", "t_s", "dist_m", "lateral_offset_m", "heading_rad", "basis", "sigma_m"))
        for c, r in tabs.items():
            for q in np.flatnonzero(r["t"] < -.01):
                w.writerow((c, f"{r['t'][q]:.1f}", f"{r['s'][q]:.2f}", *("" if not np.isfinite(x) else f"{x:.{p}f}" for x, p in ((r["d"][q], 3), (r["yaw"][q], 4))), r["basis"][q], "" if not np.isfinite(r["sigma"][q]) else f"{r['sigma'][q]:.2f}"))


def write(circuit, folder, out, stop=1e9, workers=8, steady=True, log=print):
    """``steady``: places along the road tied to the speed channel (``street_steady``). Not for learning the clocks, which look at the same channel. (Learning them without the
    cameras that look back was tried: Monaco 35 s of cars in each other instead of 26.5, J .7047 instead of .7073.)"""
    out.mkdir(parents=True, exist_ok=True)
    grid = (folder.parent / (folder.name + "_grid")).is_dir()
    with Pool(workers) as pool:
        tabs = {c: v for c, v in pool.imap(table, [(circuit, c, folder, BEFORE if grid else 0, stop) for c in circuit.codes]) if v is not None}
        road = street_map.Road.load(circuit.work / "road.npz")
        at = slots(circuit, tabs) if steady and grid else {}
        if at:
            log("on the grid by their starting position, m:", {c: round(x, 1) for c, x in at.items()}, flush=True)
        done = street_steady.steady(circuit, tabs, road.length, pool, at) if steady else None
    other, spaced = {}, None
    if steady:                                          # distances between cars, then cars without a place, both from the pictures of the car behind
        from . import street_pairs, street_seen, street_spin
        street_spin.lay(circuit, tabs, road, back=False)        # already here, for what these cars see of others
        weak = (0, 0)
        if (circuit.work / "tunnel" / "road.npz").exists():
            from .street_patch import Piece
            weak = Piece(circuit.work / "tunnel" / "road.npz").weak
        folders = [circuit.net] + [circuit.work.parent / k for k in ("seen", "pairs", "moments")]
        spaced = street_pairs.settle(circuit, tabs, road, folders, weak)
        other = street_seen.fill(circuit, tabs, road, folders, weak)       # once only: repeated, cars without a place creep onto others, up to 90 m
        log("distances seen by the car behind:", spaced, flush=True)
        log("seen by the car behind, s:", other, flush=True)
    if steady:
        from .session import Session
        wrong, number = {}, {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}
        for c, r in tabs.items():
            f = street_steady.channel(circuit.key, number[c], circuit.facts.get("speed_dies", {}).get(c))
            w = turned(r["t"], r["basis"] != "gap", np.nan_to_num(r["yaw"]), np.interp(r["t"] + .35, *f)) if len(f[0]) > 100 else np.zeros(len(r["t"]), bool)
            w |= farther(r["s"], r["d"], (r["basis"] != "gap") & ~w)
            r["basis"][w], r["reason"][w] = "gap", "not_consistent"
            for k in ("d", "yaw", "sigma"):
                r[k][w] = np.nan
            wrong[c] = int(w.sum())
        log("spinning cars followed in their own pictures, samples:", street_spin.lay(circuit, tabs, road), flush=True)
        log("after a spin or farther sideways than driven, samples dropped:", wrong, flush=True)
    if grid:
        start(tabs, out)
        tabs = {c: {k: x[v["t"] > -.01] if isinstance(x, np.ndarray) else x for k, x in v.items()} for c, v in tabs.items()}
    g, wl, wr = walls(street_map.frame(circuit.work), np.load(circuit.work / "cloud.npz")["xyz"])
    whole = street_unfold.load(circuit.work)
    if whole is not None:                                                # to the whole line; in a joint no wall is known
        k, even = ~whole.inside(g), np.arange(0, road.length, g[1] - g[0])
        to = whole(g[k])
        near = np.abs(to[np.clip(np.searchsorted(to, even), 0, len(to) - 1)] - even) < 2 * (g[1] - g[0])
        wl, wr = (np.where(near, _nearest(even, to, w[k]), np.nan) for w in (wl, wr))
        g = even
    tunnel = circuit.work / "tunnel"
    if (tunnel / "road.npz").exists():
        from .street_patch import Piece
        piece = Piece(tunnel / "road.npz")
        _, a, b = walls(piece, np.load(tunnel / "cloud.npz")["xyz"], length=road.length)
        k = (g > piece.weak[0]) & (g < piece.weak[1])
        wl[k], wr[k] = a[k], b[k]
    L, n = road.length, max(len(v["t"]) for v in tabs.values())
    S = np.array([np.r_[v["s"], np.full(n - len(v["s"]), np.nan)] for v in tabs.values()])
    names, manifest = list(tabs), {}
    f = lambda v, p: "" if not np.isfinite(v) else f"{v:.{p}f}"  # noqa: E731
    at = lambda w, s: w[np.round((s % L) / (g[1] - g[0])).astype(int) % len(w)]  # noqa: E731
    for i, (c, r) in enumerate(tabs.items()):
        m = len(r["t"])
        if done and m > 2:
            v = np.gradient(r["s"], r["t"])
            r["v"] = np.where(np.isfinite(r["v"]), v, np.nan)
        gap = (S[:, :m] - r["s"] + L / 2) % L - L / 2
        gap[i] = np.nan
        k = np.where(np.isfinite(gap), np.abs(gap), 1e9).argmin(0)
        gap, r["other"] = gap[k, np.arange(m)], np.array(names)[k]
        r["gap"], r["lap"] = gap, np.maximum(1, np.floor(r["s"] / L).astype(int) + 1)
        r["left"], r["right"] = at(wl, r["s"]) - r["d"], r["d"] - at(wr, r["s"])
        with (out / f"{c}.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(FIELDS)
            for q in range(m):
                w.writerow((f"{r['t'][q]:.1f}", r["lap"][q], f"{r['s'][q] % L:.2f}", f"{r['s'][q]:.2f}", f(r["d"][q], 3), r["basis"][q], f(r["sigma"][q], 2), f(r["left"][q], 2), f(r["right"][q], 2),
                            f(r["yaw"][q], 4), f(r["v"][q], 1), f(r["points"][q], 0), r["other"][q], f(gap[q], 1), r["reason"][q], CAMERAS[r["cam"][q]] if r["cam"][q] >= 0 else ""))
        why, cnt = np.unique(r["reason"][r["reason"] != ""], return_counts=True)
        manifest[c] = dict(samples=m, camera_height_m=round(r["height"], 3), **{b: round(float(np.mean(r["basis"] == b)), 4) for b in ("measured", "inferred", "gap")},
                           gap_reasons={str(a): round(float(b / m), 4) for a, b in zip(why, cnt)})
    old = out / "manifest.json"
    keep = {k: v for k, v in (json.loads(old.read_text()).items() if old.exists() else []) if k in ("version", "commit")}  # written by scripts/dataset_state.py --stamp
    (out / "manifest.json").write_text(json.dumps(dict(keep, session=circuit.key, circuit=circuit.name, rate_hz=RATE, lap_m=L, along_the_road=done, distances_between_cars=spaced, seen_by_other_cars_s=other, reference="lateral_offset_m is left of the path of the map's main car", cars=manifest), indent=1))
    np.savez(out / "walls.npz", s=g, left=wl, right=wr)
    log({b: round(float(np.mean(np.concatenate([v["basis"] for v in tabs.values()]) == b)), 4) for b in ("measured", "inferred", "gap")}, "walls known:", np.isfinite(wl).mean().round(2), np.isfinite(wr).mean().round(2), flush=True)
    return tabs


__all__ = ["write", "start", "walls", "table"]
