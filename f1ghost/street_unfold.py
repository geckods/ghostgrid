"""A picture map can be broken: pieces that are right in themselves, joined with a step sideways that no car can drive. Every car then jumps at the same places,
bends the wrong way there, and the lap is longer than it is. The timing feed has a line of the same circuit without steps, but nothing about where on the road
a car is. So: the shape of the map's line (the path one car drove) is kept inside the pieces; the joints are found where that path bends as no car can; the
pieces are carried on the feed's line. A place in the tables is then (along, beside that path) as before, but on a road that is whole; inside a joint there is no place."""
from pathlib import Path

import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from scipy.spatial import cKDTree

from .street_map import Road, sim3, write

BEND = .035                   # 1/m: a path that bends this much more or less than the feed's line there is a joint (Baku's sharpest bend: .066)
GROW, JOIN = 5, 12            # m: a joint reaches this much further; two joints this near are one
SLIDE = .02                   # m a metre: how well the map knows the shape inside a piece
LEAN, FAR = .008, 2.0         # 1/m: usual change of direction against the feed's line from metre to metre in a joint; m: how far the driven path is from the feed's line
STEP, ALONG = .01, 2.0        # m a metre, m: the same along the road


def _solve(n, rows, rhs, weights):
    """Least squares on a ring; ``rows``: [(offsets, factors)], one equation of each kind per sample. By normal equations, dense in the band, ring closed by overlap."""
    over = min(400, n)                                   # the ring: a piece of its beginning is repeated at its end and the other way round
    k = np.arange(-over, n + over) % n
    m, width = len(k), max(max(o) for o, _ in rows) + 1
    band, b = np.zeros((width, m)), np.zeros(m)
    for (o, f), y, w in zip(rows, rhs, weights):
        i = np.arange(m - max(o))
        y, w = y[k][i], w[k][i]
        for p, fp in zip(o, f):
            np.add.at(b, i + p, w * fp * y)
            for q, fq in zip(o, f):
                if q >= p:
                    np.add.at(band, (width - 1 - (q - p), i + q), w * fp * fq)
    band[-1] += 1e-12
    return solveh_banded(band, b)[over:over + n]


def _heading(p, soft):
    q = gaussian_filter1d(p, soft, axis=0, mode="wrap")
    d = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    return np.unwrap(np.arctan2(d[:, 1], d[:, 0]))


def _turn(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def unfold(road, feed):
    """``feed``: points of the feed's line, one a metre, round the lap. Returns (Road without joints, dict(s=places on the old line, new=the same on the new one,
    joint=samples inside a joint, and numbers for the notes))."""
    M, n = road.line, road.n
    B = feed[np.round(np.arange(n) / n * len(feed)).astype(int) % len(feed)]
    w, tree = None, cKDTree(feed)
    z0 = np.column_stack([B, np.zeros(n)])
    for _ in range(80):                                  # the map laid on the feed's line: one shift, turn and scale
        s, R, t = sim3(np.column_stack([M[:, :2], np.zeros(n)]), z0, w)
        Z = (s * np.column_stack([M[:, :2], np.zeros(n)]) @ R.T + t)[:, :2]
        e, i = tree.query(Z)
        z0, w = np.column_stack([feed[i], np.zeros(n)]), 1 / (1 + (e / 3) ** 2)
    N = len(feed)
    hf = _heading(feed, 2)
    hm = _heading(Z, 1)
    nrm = np.column_stack([-np.sin(hf), np.cos(hf)])
    # nearest place of the feed's line that keeps the order: a window around a running place
    at, j = np.zeros(n), int(i[0])
    for a in range(n):
        o = np.arange(j - 4, j + 7) % N
        j = int(o[np.argmin(((feed[o] - Z[a]) ** 2).sum(1))])
        at[a] = j + np.clip((Z[a] - feed[j]) @ [np.cos(hf[j]), np.sin(hf[j])], -.6, .6)
    at = np.unwrap(at / N * 2 * np.pi) / (2 * np.pi) * N
    on = np.round(at).astype(int) % N
    side = ((Z - feed[on]) * nrm[on]).sum(1)
    bend_m = np.angle(np.exp(1j * (np.roll(hm, -1) - np.roll(hm, 1)))) / 2 * road.n / road.length
    bend_f = np.angle(np.exp(1j * (np.roll(hf, -1) - np.roll(hf, 1)))) / 2
    odd = np.abs(bend_m - gaussian_filter1d(bend_f, 3, mode="wrap")[on]) > BEND
    joint = maximum_filter1d(odd.astype(float), 2 * GROW + 1, mode="wrap")
    joint = minimum_filter1d(maximum_filter1d(joint, JOIN, mode="wrap"), JOIN, mode="wrap") > .5
    good = (~joint & ~np.roll(joint, -1)).astype(float)
    k = np.flatnonzero(~joint)                           # in a joint the map's path may even go back: evenly from one end to the other
    at = np.maximum.accumulate(np.interp(np.arange(n), np.r_[k, k[0] + n], np.r_[at[k], at[k[0]] + N]))
    # beside the feed's line: as the map says from metre to metre inside a piece, smoothly across a joint, never far away
    one = np.roll(side, -1) - side
    y = _solve(n, [((0, 1), (-1, 1)), ((0, 1, 2), (1, -2, 1)), ((0,), (1,))], [one, 0 * side, 0 * side],
               [good / SLIDE ** 2, np.where(good > 0, .02, 1) / LEAN ** 2, np.full(n, 1 / FAR ** 2 / 10)])
    # along: a metre of the map is a metre of the path inside a piece (on the feed's line that is more or less, by how far inside the bend the path is); a joint takes what is left
    bend, lean = gaussian_filter1d(bend_f, 3, mode="wrap"), (np.roll(y, -1) - np.roll(y, 1)) / 2
    unit = road.length / n * s
    for _ in range(3):
        k = np.round(at).astype(int) % N
        step = unit * np.cos(np.arctan(np.clip(lean, -1, 1))) / np.clip(1 - bend[k] * y, .5, 1.6)
        ramp = at[0] + N * np.arange(n) / n                 # what goes round the ring is the difference to an even run
        fit = _solve(n, [((0, 1), (-1, 1)), ((0,), (1,)), ((0, 1, 2), (1, -2, 1))], [step - N / n, np.interp(np.arange(n), np.flatnonzero(~joint), (at - ramp)[~joint]), 0 * at],
                     [good / STEP ** 2, np.where(joint, 0, 1 / ALONG ** 2 / 30), np.where(good > 0, 0, 1 / STEP ** 2)])
        on_line = ramp + fit
    at = np.maximum.accumulate(on_line)
    path = lambda u, d: np.column_stack([np.interp(u % N, np.arange(N + 1), np.append(v, v[0])) for v in (feed[:, 0], feed[:, 1])]) + d[:, None] * nrm[np.round(u).astype(int) % N]  # noqa: E731
    C = gaussian_filter1d(path(at, y), 1.5, axis=0, mode="wrap")
    ds = np.hypot(*(np.roll(C, -1, 0) - C).T) / s
    new, total = np.r_[0, np.cumsum(ds)[:-1]], float(ds.sum())
    # the new line at even steps, back in the map's own metres and height
    m = int(round(total))
    g = np.arange(m) * total / m
    ring = lambda v: np.interp(g, np.r_[new, total], np.r_[v, v[0]])  # noqa: E731
    back = (np.column_stack([C, np.zeros(n)]) - t) @ R / s
    line = np.column_stack([ring(back[:, 0]), ring(back[:, 1]), ring(gaussian_filter1d(M[:, 2], 4, mode="wrap"))])
    line[:, :2] = gaussian_filter1d(line[:, :2], 1.5, axis=0, mode="wrap")
    whole = Road(line, total, ring(road.up), ring(road.left), ring(road.right))
    h = np.degrees(np.abs(_turn(hm - hf[on])))
    note = dict(scale=round(float(s), 4), beside_feed_median_m=round(float(np.median(np.abs(side))), 2), joints=int(np.sum(joint & ~np.roll(joint, 1))), joint_share=round(float(joint.mean()), 3),
                lap_before_m=round(road.length, 1), lap_m=round(total, 1), heading_median_deg=round(float(np.median(h)), 1))
    return whole, dict(s=road.arc, new=new, joint=joint, length=np.array(road.length), side=side, beside=y, note=note)


class Unfold:
    """From places on the broken line to places on the whole one."""

    def __init__(self, path):
        z = np.load(path, allow_pickle=True)
        self.s, self.new, self.joint, self.old = z["s"], z["new"], z["joint"], float(z["length"])
        self.length = float(z["lap"])

    def __call__(self, s):
        s = np.asarray(s, float)
        lap = np.floor(s / self.old)
        return lap * self.length + np.interp(s - lap * self.old, np.r_[self.s, self.old], np.r_[self.new, self.length])

    def rows(self, image, cell):
        """A picture of the road with one row every ``cell`` m of the broken line, on the whole one; joints stay empty."""
        at = np.arange(0, self.length, cell)
        old = np.interp(at, np.r_[self.new, self.length], np.r_[self.s, self.old])
        out = image[np.clip(np.round(old / cell).astype(int), 0, len(image) - 1)]
        out[self.inside(old)] = 0
        return out

    def inside(self, s):
        return self.joint[np.floor(np.asarray(s, float) % self.old / self.old * len(self.joint)).astype(int) % len(self.joint)]


def run(circuit):
    """Makes the circuit's line whole: ``road_broken.npz`` keeps what the pictures were solved against, ``road.npz`` is the new one, ``unfold.npz`` leads from one to the other."""
    from .pipeline import load_track
    old, new, track = circuit.work / "road_broken.npz", circuit.work / "road.npz", load_track(circuit.key)
    if not old.exists():
        old.write_bytes(new.read_bytes())
    u = np.arange(0, track.length, 1.0)
    road, z = unfold(Road.load(old), np.asarray(track.point_at(u, 0 * u))[:, :2])
    write(new, line=road.line, length=road.length, up=road.up, left=road.left, right=road.right)
    np.savez(circuit.work / "unfold.npz", lap=road.length, **{k: v for k, v in z.items() if k != "note"})
    return z["note"]


def load(work):
    """None where the map was never broken."""
    p = Path(work) / "unfold.npz"
    return Unfold(p) if p.exists() else None
