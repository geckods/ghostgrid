"""Height of the game's road surface between the painted lines, relative to a straight line across the road.

The first method treated the road as flat between the lines. The camera is only 1.04 m up, so 3 cm of
height at a line 8 m away moves the measured distance by 0.23 m.
"""
import numpy as np

from .ac_files import AC_TRACK, load_inverse
from .line_map import read_meshes
from .line_map import load as load_lines
from .pipeline import load_track
from .session import output_dir

ROAD = "asph_dark"
U = np.linspace(0, 1, 13)       # 0 = right line, 1 = left line
STEP = 2                        # m between sections


def sections(key):
    """Road height minus the straight line between the two painted lines: ``(s, U)`` array in metres."""
    track, inverse, lines = load_track(key), load_inverse(key), load_lines(key)
    grid = np.arange(0, int(track.length), STEP)
    seg = [[] for _ in grid]
    for v, tri in read_meshes(AC_TRACK.parent / "ks_red_bull_ring.kn5", {ROAD}):
        s, d = track.project(inverse(v[:, [0, 2]]))
        near = (np.abs(d[tri]).max(1) < 25) & (np.ptp(s[tri], axis=1) < 60)
        for t in tri[near]:
            ts, td, tz = s[t], d[t], v[t, 1]
            for k in range(int(np.ceil(ts.min() / STEP)), min(int(np.floor(ts.max() / STEP)), len(grid) - 1) + 1):
                hit = []
                for a, c in ((0, 1), (1, 2), (2, 0)):
                    if (ts[a] - k * STEP) * (ts[c] - k * STEP) < 0:
                        u = (k * STEP - ts[a]) / (ts[c] - ts[a])
                        hit.append((td[a] + u * (td[c] - td[a]), tz[a] + u * (tz[c] - tz[a])))
                if len(hit) == 2:
                    seg[k].append(sorted(hit))
    out = np.full((len(grid), len(U)), np.nan)
    left, right = lines.edge[1][grid, 0], lines.edge[-1][grid, 0]
    scale = 1.0014475                                   # game metres per feed metre, as in line_map.load
    for k, row in enumerate(seg):
        d = right[k] + U * (left[k] - right[k])
        for (d0, z0), (d1, z1) in row:
            q = (d >= d0 - .02) & (d <= d1 + .02)
            if d1 > d0:
                out[k, q] = z0 + (z1 - z0) * (d[q] - d0) / (d1 - d0)
    out /= scale
    return grid, out - (out[:, :1] + (out[:, -1:] - out[:, :1]) * U)


def load(key):
    path = output_dir(key) / "road_shape.npz"
    if not path.exists():
        s, z = sections(key)
        np.savez(path, s=s, z=z)
    q = np.load(path)
    return q["s"], q["z"]
