"""2-D similarity transforms (rotation, uniform scale, translation, optional mirror)."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Similarity:
    scale: float
    rotation: np.ndarray  # 2x2 orthogonal matrix; det < 0 means mirrored
    translation: np.ndarray

    def apply(self, pts):
        return self.scale * np.asarray(pts, float) @ self.rotation.T + self.translation

    @property
    def mirrored(self):
        return bool(np.linalg.det(self.rotation) < 0)

    @property
    def angle_deg(self):
        return float(np.degrees(np.arctan2(self.rotation[1, 0], self.rotation[0, 0])))


def fit_similarity(src, dst, allow_mirror=True):
    """Least-squares transform taking paired points ``src`` onto ``dst`` (Umeyama)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sing, vt = np.linalg.svd(b.T @ a / len(src))
    fix = np.eye(2)
    if not allow_mirror and np.linalg.det(u @ vt) < 0:
        fix[1, 1] = -1
    rot = u @ fix @ vt
    scale = float(np.sum(sing * np.diag(fix)) / np.mean(np.sum(a * a, axis=1)))
    return Similarity(scale, rot, mu_d - scale * rot @ mu_s)


def resample_loop(xy, n):
    """``n`` points equally spaced by arc length around a closed polyline."""
    closed = np.vstack([xy, xy[:1]])
    arc = np.r_[0, np.cumsum(np.hypot(*np.diff(closed, axis=0).T))]
    at = np.arange(n) * arc[-1] / n
    return np.column_stack([np.interp(at, arc, closed[:, i]) for i in range(2)])


def fit_loops(src, dst, n=1000):
    """Fit closed loop ``src`` onto ``dst`` when start point and direction are unknown.

    Returns ``(transform, rms_residual, reversed_direction)``.
    """
    a, b = resample_loop(src, n), resample_loop(dst, n)
    best = None
    for reverse in (False, True):
        ref = b[::-1] if reverse else b
        for shift in range(n):
            target = np.roll(ref, -shift, axis=0)
            tf = fit_similarity(a, target)
            rms = float(np.sqrt(np.mean(np.sum((tf.apply(a) - target) ** 2, axis=1))))
            if best is None or rms < best[1]:
                best = (tf, rms, reverse)
    return best
