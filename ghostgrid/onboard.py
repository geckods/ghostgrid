"""Pose of an onboard camera relative to the painted track edges, one video frame at a time.

The camera is rigid on the car. For each frame we find ``(s, d, yaw, pitch, roll)`` of the
camera over the road by lining the two painted white lines of a 3-D line map up with the
asphalt-to-white steps seen in the picture. ``d`` is the sideways position.
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter1d

CX, CY = 912.0, 517.5      # centre of the active picture (x 6..1818, y 9..1026)
MIN_WHITE = 165            # min(R,G,B) of sunlit paint; gravel, asphalt, kerb red and blue paint are below
W, H = 1818, 800           # rows below 800 are all car
CAR_POLY = [(0, 745), (140, 730), (145, 640), (235, 585), (368, 585), (378, 520), (425, 415), (470, 398),
            (625, 398), (690, 470), (900, 432), (955, 430), (955, 305), (990, 305), (990, 430), (1250, 440),
            (1270, 415), (1330, 398), (1480, 396), (1560, 460), (1600, 580), (1818, 575), (1818, 800), (0, 800)]
BOXES = [(135, 55, 280, 110), (1505, 55, 1730, 110), (1725, 482, 1800, 556), (0, 0, 14, 800), (0, 0, 1818, 14),
         (1808, 0, 1818, 800)]


def car_mask():
    """True where the picture shows the car itself or a logo."""
    from PIL import Image, ImageDraw
    im = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(im)
    draw.polygon(CAR_POLY, fill=1)
    for b in BOXES:
        draw.rectangle(b, fill=1)
    return np.array(im, bool)


@dataclass
class Camera:
    f: float = 920.0
    k1: float = 0.0
    h: float = 1.03
    pitch: float = 0.36   # rad, nose down positive
    roll: float = 0.0


class LineMap:
    """Painted edges every metre: inner and outer lateral position and height."""

    def __init__(self, track, left, right, scale=1.0, extra=None):
        self.track, self.n = track, len(left)
        fill = lambda v: np.interp(np.arange(self.n), np.flatnonzero(~np.isnan(v)), v[~np.isnan(v)])  # noqa: E731
        self.valid = {1: ~np.isnan(left[:, 0]), -1: ~np.isnan(right[:, 0])}
        self.edge = {}
        lines = [(1, left), (-1, right)]
        if extra is not None:  # a painted line inside the track (pit entry), code 2
            self.valid[2] = ~np.isnan(extra[:, 0])
            lines.append((2, extra))
        self.sides = tuple(k for k, _ in lines)
        for side, a in lines:
            self.edge[side] = np.column_stack([fill(a[:, 0]), fill(a[:, 1]), fill(a[:, 2]) / scale])
        xy = gaussian_filter1d(track.xy, 2, axis=0, mode="wrap")
        tan = np.roll(xy, -1, 0) - np.roll(xy, 1, 0)
        self._h = np.unwrap(np.arctan2(tan[:, 1], tan[:, 0]))
        self._arc = track.arc[:-1]
        self.turn = self._h[-1] - self._h[0]
        self.turn = 2 * np.pi * np.round(self.turn / (2 * np.pi))
        self.zs = {k: gaussian_filter1d(v[:, 2], 2, mode="wrap") for k, v in self.edge.items()}

    def at(self, side, s, col):
        s = np.asarray(s, float) % self.track.length
        v = self.zs[side] if col == 2 else self.edge[side][:, col]
        i = np.minimum(s.astype(int), self.n - 1)  # rows are exactly 1 m apart
        return v[i] + (s - i) * (v[(i + 1) % self.n] - v[i])

    def ok(self, side, s):
        return self.valid[side][np.minimum((np.asarray(s) % self.track.length).astype(int), self.n - 1)]

    def ground_z(self, s, d):
        dl, dr = self.at(1, s, 0), self.at(-1, s, 0)
        zl, zr = self.at(1, s, 2), self.at(-1, s, 2)
        return zr + (zl - zr) * (d - dr) / (dl - dr)

    def world(self, s, d):
        p = self.track.point_at(np.atleast_1d(s), np.atleast_1d(np.asarray(d, float)))
        return np.column_stack([p, self.ground_z(np.atleast_1d(s), np.atleast_1d(d))])

    def edge_points(self, side, s, col=0):
        d = self.at(side, s, col)
        p = self.track.point_at(s, d)
        return np.column_stack([p, self.at(side, s, 2)])

    def road_frame(self, s, d):
        """Origin, and unit forward / left / up of the road surface at (s, d)."""
        ha = np.interp(s % self.track.length, self._arc, self._h)
        t2, n2 = np.array([np.cos(ha), np.sin(ha)]), np.array([-np.sin(ha), np.cos(ha)])
        o = self.world(s, d)[0]
        slope = (self.ground_z(s + 4, d) - self.ground_z(s - 2, d)) / 6.0
        dl, dr = self.at(1, s, 0), self.at(-1, s, 0)
        camber = (self.at(1, s, 2) - self.at(-1, s, 2)) / (dl - dr)
        fwd = np.r_[t2, slope]; fwd /= np.linalg.norm(fwd)
        left = np.r_[n2, camber]; left -= fwd * (left @ fwd); left /= np.linalg.norm(left)
        return o, fwd, left, np.cross(fwd, left)


def pose_axes(lmap, cam, x):
    s, d, yaw, dp, dr = x
    o, fw, lf, up = lmap.road_frame(s, d)
    c, si = np.cos(yaw), np.sin(yaw)
    f1, l1 = c * fw + si * lf, -si * fw + c * lf
    p = cam.pitch + dp
    f2, u2 = np.cos(p) * f1 - np.sin(p) * up, np.sin(p) * f1 + np.cos(p) * up
    r = cam.roll + dr
    l3, u3 = np.cos(r) * l1 + np.sin(r) * u2, -np.sin(r) * l1 + np.cos(r) * u2
    return o + cam.h * up, f2, l3, u3


def project(cam, axes, pts):
    c, f, l, u = axes
    v = pts - c
    z = v @ f
    zz = np.where(z > 0.3, z, np.nan)
    a, b = -(v @ l) / zz, -(v @ u) / zz
    k = 1 + cam.k1 * (a * a + b * b)
    return np.column_stack([CX + cam.f * k * a, CY + cam.f * k * b]), z


def samples(s, ahead=(0.6, 70.0), n=70):
    return s + np.geomspace(ahead[0] + 2, ahead[1] + 2, n) - 2


def observe(img, mask, cam, lmap, x, search, sides=None, min_step=22.0):
    """Find the asphalt-to-white step near each predicted edge point.

    Returns arrays ``side, s, normal(2), offset_px, sigma_px, step, white``.
    """
    axes = pose_axes(lmap, cam, x)
    out = []
    ss = samples(x[0])
    for side in sides or lmap.sides:
        inner, z = project(cam, axes, lmap.edge_points(side, ss, 0))
        outer, _ = project(cam, axes, lmap.edge_points(side, ss, 1))
        nxt, _ = project(cam, axes, lmap.edge_points(side, ss + 0.3, 0))
        tan = nxt - inner
        ln = np.hypot(*tan.T)
        nrm = np.column_stack([-tan[:, 1], tan[:, 0]]) / ln[:, None]
        w = np.sum((outer - inner) * nrm, 1)
        nrm *= np.sign(w)[:, None]
        w = np.abs(w)
        gapx = np.hypot(*np.gradient(inner, axis=0).T)
        share = np.clip(np.nan_to_num(gapx) / 10.0, 0.05, 1.0)  # crowded far points count for less
        good = (lmap.ok(side, ss) & (z > 0.5) & (w > 1.6) & (inner[:, 0] > 14) & (inner[:, 0] < W - 12)
                & (inner[:, 1] > 60) & (inner[:, 1] < H - 5))
        idx = np.flatnonzero(good)
        if len(idx):
            out.append(_edges(img, mask, side, ss[idx], inner[idx], nrm[idx], w[idx], share[idx], search, min_step))
    return np.vstack(out) if out else np.zeros((0, 9))


def _edges(img, mask, side, ss, p, nrm, w, share, search, min_step):
    wi = np.clip(np.round(w * 0.55).astype(int), 2, 14)
    pad = 16
    o = np.arange(-search - pad, search + pad + 1)
    xi = np.round(p[:, :1] + o * nrm[:, :1]).astype(int)
    yi = np.round(p[:, 1:] + o * nrm[:, 1:]).astype(int)
    out_of = (xi < 0) | (xi >= W) | (yi < 0) | (yi >= H)
    xi, yi = np.clip(xi, 0, W - 1), np.clip(yi, 0, H - 1)
    bad = out_of | mask[yi, xi]
    v = img[yi, xi].astype(float)
    zero = np.zeros((len(p), 1))
    cs, cb = np.hstack([zero, np.cumsum(v, 1)]), np.hstack([zero, np.cumsum(bad, 1)])
    j = np.arange(pad, len(o) - pad)
    hi, lo = j + wi[:, None], j - wi[:, None]
    take = np.take_along_axis
    white = (take(cs, hi, 1) - cs[:, j]) / wi[:, None]
    dark = (cs[:, j] - take(cs, lo, 1)) / wi[:, None]
    step = np.where(white > MIN_WHITE, white - dark, -1.0)
    step[(take(cb, hi, 1) - take(cb, lo, 1)) > 0] = -1
    top = step.max(1)
    # local maxima that are a real share of the best one; the painted edge is the innermost
    peak = np.zeros_like(step, bool)
    peak[:, 1:-1] = (step[:, 1:-1] >= step[:, :-2]) & (step[:, 1:-1] > step[:, 2:])
    peak &= step >= np.maximum(min_step, 0.33 * top)[:, None]
    k = np.argmax(peak, 1)
    r = np.flatnonzero(peak.any(1))
    k = k[r]
    return np.column_stack([np.full(len(r), side), ss[r], nrm[r], o[j[k]] - 0.5,
                            np.hypot(1.5, 0.08 * w[r] / 0.245), step[r, k], white[r, k], share[r]])


def solve(cam, lmap, x, obs, prior, prior_sigma, col=0, iters=4, scale=2.5):
    """Robust Gauss-Newton on point-to-line distances. Returns ``x, cov, residual_sigmas, weights``."""
    x = np.array(x, float)
    x0 = x.copy()
    prior, ps = np.asarray(prior, float), np.asarray(prior_sigma, float)
    side, ss, nrm, off, sig = obs[:, 0], obs[:, 1], obs[:, 2:4], obs[:, 4], obs[:, 5]
    pts = np.zeros((len(ss), 3))
    for k in np.unique(side):
        pts[side == k] = lmap.edge_points(int(k), ss[side == k])
    base, _ = project(cam, pose_axes(lmap, cam, x0), pts)
    target = np.sum(base * nrm, 1) + off
    eps = np.array([0.05, 0.01, 1e-4, 1e-4, 1e-4])

    def pred(y):
        return np.sum(project(cam, pose_axes(lmap, cam, y), pts)[0] * nrm, 1)

    for _ in range(iters):
        p0 = pred(x)
        r = (target - p0) / sig
        J = np.column_stack([(pred(x + e) - p0) / h for e, h in zip(np.diag(eps), eps)]) / sig[:, None]
        bad = np.isnan(r) | np.isnan(J).any(1)
        r[bad], J[bad] = 0, 0
        w = obs[:, 8] / (1 + (r / scale) ** 2) ** 2
        w[bad] = 0
        A = (J * w[:, None]).T @ J + np.diag(1 / ps ** 2)
        g = (J * w[:, None]).T @ r + (prior - x) / ps ** 2
        x = x + np.linalg.solve(A, g)
    r = (target - pred(x)) / sig
    return x, np.linalg.inv(A), r, w / obs[:, 8]


def fit_frame(img, mask, cam, lmap, x, prior_sigma, searches=(45, 20, 10), sides=None):
    prior = np.array(x, float)
    x = prior.copy()
    obs = None
    for q in searches:
        obs = observe(img, mask, cam, lmap, x, q, sides)
        if len(obs) < 6:
            return x, None, obs, None, None
        x, cov, r, w = solve(cam, lmap, x, obs, prior, prior_sigma)
    return x, cov, obs, r, w
