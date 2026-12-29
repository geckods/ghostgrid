"""Read-only parsing of Assetto Corsa track files (community-documented layouts).

``fast_lane.ai``: int32 version, count, lapTime, sampleCount; count * (float x, y, z,
length; int32 id); int32 extra_count; extra_count * 18 floats, of which columns 5 and 6
are the distances to the left and right track edge.
"""
import glob
import json
import struct
from pathlib import Path

import numpy as np

from .session import output_dir
from .transform import Similarity

AC_TRACK = Path("/mnt/data/SteamLibrary/steamapps/common/assettocorsa/content/tracks/"
                "ks_red_bull_ring/layout_gp")
STEP = 2.0  # metres between rows of the edge table


def read_spline(path):
    """``(version, points, length, left_width, right_width)``."""
    raw = Path(path).read_bytes()
    version, count = struct.unpack("<2i", raw[:8])
    rec = np.frombuffer(raw[16:16 + 20 * count], dtype=[("p", "<f4", 3), ("len", "<f4"), ("id", "<i4")])
    if np.any(np.diff(rec["len"]) < 0):
        raise ValueError(f"unexpected .ai layout in {path}")
    at = 16 + 20 * count
    extra = struct.unpack("<i", raw[at:at + 4])[0]
    left = right = None
    if extra == count:
        table = np.frombuffer(raw[at + 4:at + 4 + 72 * count], "<f4").reshape(count, 18)
        left, right = table[:, 5].astype(float), table[:, 6].astype(float)
    return version, rec["p"].astype(float), float(rec["len"][-1]), left, right


def load_inverse(key):
    """Function mapping AC world x/z to the OpenF1 frame (needs scripts/ac_align.py output)."""
    path = output_dir(key) / "ac_transform.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python3 scripts/ac_align.py first")
    data = json.loads(path.read_text())
    tf = Similarity(data["scale"], np.array(data["rotation"]), np.array(data["translation"]))
    return lambda pts: (np.asarray(pts, float) - tf.translation) @ tf.rotation / tf.scale


def track_edges(key, track, ac_track=AC_TRACK):
    """Offsets of the left and right asphalt edge from our line, every ``STEP`` metres."""
    inverse = load_inverse(key)
    _, pts, _, left, right = read_spline(Path(ac_track) / "ai" / "fast_lane.ai")
    line = inverse(pts[:, [0, 2]])
    tan = np.roll(line, -1, axis=0) - np.roll(line, 1, axis=0)
    tan /= np.hypot(*tan.T)[:, None]
    normal = np.column_stack([-tan[:, 1], tan[:, 0]])
    grid = np.arange(0, track.length, STEP)
    out = []
    for pts2 in (line + normal * left[:, None], line - normal * right[:, None]):
        s, d = track.project(pts2)
        order = np.argsort(s)
        out.append(np.interp(grid, s[order], d[order], period=track.length))
    return grid, out[0], out[1]


def grid_slots(key, track, ac_track=AC_TRACK):
    """``(s, offset)`` of each start slot, s negative behind the line. Read from the KN5 nodes."""
    inverse = load_inverse(key)
    for path in sorted(glob.glob(str(Path(ac_track).parent / "*.kn5"))):
        raw = Path(path).read_bytes()
        found = []
        for i in range(40):
            name = b"AC_START_%d" % i
            at = raw.find(struct.pack("<i", len(name)) + name)
            if at < 0:
                break
            at += 4 + len(name) + 5  # name, child count, active flag
            found.append(np.frombuffer(raw[at:at + 64], "<f4")[[12, 14]])
        if found:
            s, d = track.project(inverse(np.array(found)))
            return (s + track.length / 2) % track.length - track.length / 2, d
    return None
