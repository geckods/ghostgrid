"""Fit a closed reference line to the position cloud of every car.

The result is the *median driven line*, not the geometric middle of the asphalt.
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from .transform import resample_loop

SPACING = 2.0   # metres between centreline vertices
BIN = 5.0       # metres of track per median bin
REJECT = 8.0    # metres; points further from the line than this are outliers


class Track:
    """A closed polyline with s (distance along) / d (signed offset, + is left)."""

    def __init__(self, xy, spacing=SPACING):
        xy = np.asarray(xy, float)
        length = np.sum(np.hypot(*np.diff(np.vstack([xy, xy[:1]]), axis=0).T))
        self.xy = resample_loop(xy, max(8, int(round(length / spacing))))
        seg = np.roll(self.xy, -1, axis=0) - self.xy
        self.seg = seg
        self.seg_len = np.hypot(*seg.T)
        self.arc = np.r_[0, np.cumsum(self.seg_len)]
        self.length = float(self.arc[-1])
        self._tree = cKDTree(self.xy)

    def project(self, pts):
        pts = np.asarray(pts, float)
        _, near = self._tree.query(pts)
        n = len(self.xy)
        cand = []
        for i in ((near - 1) % n, near):  # segments either side of nearest vertex
            rel = pts - self.xy[i]
            u = np.clip(np.sum(rel * self.seg[i], 1) / self.seg_len[i] ** 2, 0, 1)
            off = rel - u[:, None] * self.seg[i]
            cross = self.seg[i, 0] * off[:, 1] - self.seg[i, 1] * off[:, 0]
            dist = np.hypot(*off.T)
            cand.append((dist, self.arc[i] + u * self.seg_len[i], np.where(cross < 0, -dist, dist)))
        first = cand[0][0] <= cand[1][0]
        s = np.where(first, cand[0][1], cand[1][1]) % self.length
        d = np.where(first, cand[0][2], cand[1][2])
        return s, d

    def point_at(self, s, d=0.0):
        s = np.asarray(s, float) % self.length
        i = np.clip(np.searchsorted(self.arc, s, side="right") - 1, 0, len(self.xy) - 1)
        tan = self.seg[i] / self.seg_len[i][..., None]
        normal = np.stack([-tan[..., 1], tan[..., 0]], axis=-1)
        along = (s - self.arc[i])[..., None]
        return self.xy[i] + tan * along + normal * np.asarray(d, float)[..., None]

    def rotated_to(self, s0):
        """Same line with its origin moved to distance ``s0``."""
        n = len(self.xy)
        at = (s0 + np.arange(n) * self.length / n) % self.length
        return Track(self.point_at(at), spacing=self.length / n)

    def clearance(self, min_arc=200.0):
        """Smallest straight-line distance between parts of the lap > ``min_arc`` apart."""
        pairs = self._tree.query_pairs(150.0, output_type="ndarray")
        if not len(pairs):
            return 150.0
        gap = np.abs(self.arc[pairs[:, 0]] - self.arc[pairs[:, 1]])
        far = pairs[np.minimum(gap, self.length - gap) > min_arc]
        if not len(far):
            return 150.0
        return float(np.min(np.hypot(*(self.xy[far[:, 0]] - self.xy[far[:, 1]]).T)))


def fit_centerline(points, seed, iterations=5, reject=REJECT):
    """Refine ``seed`` (an ordered rough lap) towards the median of ``points``.

    Returns ``(Track, stats)``.
    """
    track = Track(seed)
    for it in range(iterations):
        s, d = track.project(points)
        limit = max(reject, 30.0 / (it + 1))  # start loose, tighten
        keep = np.abs(d) <= limit
        nbins = int(round(track.length / BIN))
        which = np.minimum((s[keep] / track.length * nbins).astype(int), nbins - 1)
        order = np.argsort(which)
        groups = np.split(d[keep][order], np.searchsorted(which[order], np.arange(1, nbins)))
        med = np.array([np.median(g) if len(g) else np.nan for g in groups])
        centres = (np.arange(nbins) + 0.5) * track.length / nbins
        ok = ~np.isnan(med)
        arc = track.arc[:-1]
        shift = np.interp(arc, centres[ok], med[ok], period=track.length)
        moved = track.point_at(arc, shift)
        track = Track(gaussian_filter1d(moved, sigma=2.0, axis=0, mode="wrap"))

    s, d = track.project(points)
    keep = np.abs(d) <= reject
    res = np.abs(d[keep])
    nbins = int(round(track.length / BIN))
    counts = np.bincount(np.minimum((s[keep] / track.length * nbins).astype(int), nbins - 1),
                         minlength=nbins)
    stats = dict(samples=int(len(points)), used=int(keep.sum()), rejected=int((~keep).sum()),
                 reject_threshold_m=reject, rms_m=float(np.sqrt(np.mean(res ** 2))),
                 median_abs_m=float(np.median(res)), p95_abs_m=float(np.percentile(res, 95)),
                 min_samples_per_5m=int(counts.min()), length_m=track.length,
                 clearance_m=track.clearance())
    return track, stats
