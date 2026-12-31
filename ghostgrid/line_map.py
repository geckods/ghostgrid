"""3-D map of the painted white lines, read (read-only) from the Assetto Corsa track model.

Everything is expressed in the timeline's own frame: ``s`` along the fitted feed line and ``d``
to its left, in metres. The lines are Kunos's model of the circuit, not a survey of 2026.
"""
import struct
from pathlib import Path

import numpy as np

from .ac_files import AC_TRACK, load_inverse, track_edges
from .onboard import LineMap
from .pipeline import load_track
from .session import output_dir

LINE_MATERIAL = "whiteline"
PIT_ENTRY = (3440, 3641)   # m; the pit-entry line runs inside the track edges here


def read_meshes(path, materials):
    """``[(vertices, triangles)]`` in world coordinates for meshes using one of ``materials``."""
    b, p = Path(path).read_bytes(), 6

    def i32():
        nonlocal p
        p += 4
        return struct.unpack_from("<i", b, p - 4)[0]

    def text():
        nonlocal p
        n = i32()
        p += n
        return b[p - n:p].decode("utf8", "replace")

    version = i32()
    if version > 5:
        i32()
    for _ in range(i32()):            # textures
        i32(), text()
        size = i32()
        p += size
    names = []
    for _ in range(i32()):            # materials
        names.append(text())
        text()
        p += 2 + (4 if version > 4 else 0)
        for _ in range(i32()):
            text()
            p += 40
        for _ in range(i32()):
            text(), i32(), text()
    out = []

    def node(parent):
        nonlocal p
        kind, _ = i32(), text()
        children = i32()
        p += 1
        if kind == 1:
            m = np.frombuffer(b, "<f4", 16, p).reshape(4, 4).astype(float)
            p += 64
            parent = m @ parent
        elif kind in (2, 3):
            p += 3
            if kind == 3:
                for _ in range(i32()):
                    text()
                    p += 64
            count, stride = i32(), 44 if kind == 2 else 76
            v = np.frombuffer(b, np.uint8, count * stride, p).reshape(count, stride)[:, :12]
            v = v.copy().view("<f4").reshape(-1, 3).astype(float)
            p += count * stride
            n = i32()
            tri = np.frombuffer(b, "<u2", n, p).reshape(-1, 3).astype(int)
            p += 2 * n
            material = names[i32()]
            p += 12 + (17 if kind == 2 else 0)
            if material in materials:
                out.append(((np.c_[v, np.ones(len(v))] @ parent)[:, :3], tri))
        for _ in range(children):
            node(parent)

    node(np.eye(4))
    return out


def cross_sections(meshes, project, n, reach=25.0):
    """For every whole metre of ``s``: ``[(d_low, d_high, z_low, z_high)]`` of each painted strip."""
    strips = [[] for _ in range(n)]
    for v, tri in meshes:
        s, d = project(v[:, [0, 2]])
        near = (np.abs(d[tri]).max(1) < reach) & (np.ptp(s[tri], axis=1) < 50)
        for t in tri[near]:
            ts, td, tz = s[t], d[t], v[t, 1]
            for k in range(int(np.ceil(ts.min())), min(int(np.floor(ts.max())), n - 1) + 1):
                hit = []
                for a, c in ((0, 1), (1, 2), (2, 0)):
                    if (ts[a] - k) * (ts[c] - k) < 0 or (ts[a] == k) != (ts[c] == k):
                        u = (k - ts[a]) / (ts[c] - ts[a])
                        hit.append((td[a] + u * (td[c] - td[a]), tz[a] + u * (tz[c] - tz[a])))
                if len(hit) >= 2:
                    hit.sort()
                    strips[k].append((hit[0][0], hit[-1][0], hit[0][1], hit[-1][1]))
    out = []
    for row in strips:
        merged = []
        for a in sorted(row):
            if merged and a[0] <= merged[-1][1] + 0.03:
                if a[1] > merged[-1][1]:
                    merged[-1] = (merged[-1][0], a[1], merged[-1][2], a[3])
            else:
                merged.append(a)
        out.append([x for x in merged if 0.04 < x[1] - x[0] < 0.6])
    return out


def build(key):
    """Left, right and pit-entry lines as ``(n, 3)`` arrays: inner d, outer d, height."""
    track, inverse = load_track(key), load_inverse(key)
    n = int(track.length)
    meshes = read_meshes(AC_TRACK.parent / "ks_red_bull_ring.kn5", {LINE_MATERIAL})
    strips = cross_sections(meshes, lambda q: track.project(inverse(q)), n)
    grid, el, er = track_edges(key, track)
    el, er = (np.interp(np.arange(n), grid, e, period=track.length) for e in (el, er))
    left, right, extra = (np.full((n, 3), np.nan) for _ in range(3))
    for k in range(n):
        mid = (el[k] + er[k]) / 2
        for sign, edge, out in ((1, el[k], left), (-1, er[k], right)):
            c = [x for x in strips[k] if (x[0] + x[1] - 2 * mid) * sign > 0 and abs((x[0] + x[1]) / 2 - edge) < 3.5]
            if c:
                x = min(c, key=lambda x: abs((x[0] + x[1]) / 2 - edge))
                out[k] = (x[0], x[1], x[2]) if sign > 0 else (x[1], x[0], x[3])
    for k in range(*PIT_ENTRY):
        c = [x for x in strips[k] if x[0] > right[k, 0] + 0.6 and x[1] < left[k, 0] - 0.6]
        if c:
            extra[k] = c[0][:3]
    np.savez(output_dir(key) / "line_map.npz", left=left, right=right, extra=extra)
    return left, right, extra


def load(key):
    path = output_dir(key) / "line_map.npz"
    if not path.exists():
        build(key)
    z = np.load(path)
    return LineMap(load_track(key), z["left"], z["right"], scale=1.0014475, extra=z["extra"])
