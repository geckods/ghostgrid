"""Frames and clock of the per-driver onboard channels (one full-race file per car).

Every channel carries the same SMPTE time-of-day timecode, but the cameras reach it with different
delays (0.34 s between the extremes), so each channel is timed from the frame its start lights go out.
"""
import bisect
import json
import mmap
import re
import struct
import subprocess
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from . import fetch, line_map
from . import onboard_track as ot
from .onboard import Camera, H, W, car_mask
from .onboard_check import _calib_cost
from .pipeline import load_timeline
from .session import Session

SOURCE = fetch.DATA_ROOT / "video" / "austria_2026"
WORK = fetch.DATA_ROOT / "multi"
FPS = 50
TC0 = 12 * 3600 + 55 * 60 + 24 / 50           # timecode of the first frame of every channel, s of day
LIGHTS_T = -2.30                               # timeline t_s of lights-out (NOR: 10.95 s - 13.25 s of the first clip)
_START = re.compile(rb"\x00\x00\x00[\x01-\x40]\x06\x01|\x00\x00\x00[\x10-\x40]\x67\x4d", re.S)
_TYPES = {0x65, 0x41, 0x61, 0x01, 0x06, 0x67, 0x27, 0x68, 0x28, 0x09, 0x25, 0x21, 0x05, 0x26, 0x46}


def payload(m):
    """Where the video data starts. It moves when a finished download gets its header put in front."""
    p = 0
    while p < len(m) - 16:
        n, kind = struct.unpack(">I", m[p:p + 4])[0], m[p + 4:p + 8]
        if kind == b"mdat":
            return p + (16 if n == 1 else 8)
        if n < 8:
            break
        p += n
    raise RuntimeError("no video data found: file is probably being rewritten")


def cut(code, first, last, dst):
    """Copy frames [first, last) to a raw H.264 file, starting at the next key frame.

    Reads the mp4's data directly, so it also works while the file is still being downloaded.
    Returns the number of the first frame written, or None if those frames are not on disk yet.
    """
    index = WORK / "index" / f"{code}.json"        # [[frame, byte after payload start], ...] at some key frames
    index.parent.mkdir(parents=True, exist_ok=True)
    keys = json.loads(index.read_text()) if index.exists() else [[0, 0]]
    with open(SOURCE / f"{code}.mp4", "rb") as fh:
        size = fh.seek(0, 2)
        m = mmap.mmap(fh.fileno(), size, access=mmap.ACCESS_READ)
        base = payload(m)

        def walk(frame, p, stop):
            """Yield (frame, is_header, start, end) of each video unit."""
            while p < size - 8 and frame <= stop:
                n, t = struct.unpack(">I", m[p:p + 4])[0], m[p + 4]
                if 0 < n < 3_000_000 and t in _TYPES and p + 4 + n <= size:
                    if t == 6 and m[p + 5] == 1:
                        frame += 1
                    yield frame, t & 31 == 7, p + 4, p + 4 + n
                    p += 4 + n
                else:
                    q = _START.search(m, p + 1)
                    if not q:
                        return
                    p = q.start()

        at = keys[bisect.bisect(keys, [first, 1 << 62]) - 1]
        if at[1] and m[base + at[1] + 4] & 31 != 7:
            raise RuntimeError(f"{code}: the file has changed since its index was made")
        begun, out, frame = None, None, -1
        try:
            for frame, header, a, b in walk(at[0], base + at[1], last):
                if header and frame > keys[-1][0] + 500:
                    keys.append([frame, a - 4 - base])
                if begun is None and header and frame >= first:
                    begun, out = frame, open(dst, "wb")
                if begun is not None and frame <= last:
                    out.write(b"\0\0\0\1" + m[a:b])
        finally:
            if out:
                out.close()
    index.write_text(json.dumps(keys))
    return begun if begun is not None and frame >= last else None


def extract(code, first, last, name, every=2, log=print):
    """min(R,G,B) frames in the geometry of the first clip (1818x1032 picture), saved with their times."""
    folder = WORK / "frames"
    folder.mkdir(parents=True, exist_ok=True)
    done = folder / f"{code}_{name}.json"
    if done.exists():
        return json.loads(done.read_text())
    raw = folder / f"{code}_{name}.264"
    begun = cut(code, first, last, raw)
    if begun is None:
        raw.unlink(missing_ok=True)
        return None
    count = (last - begun) // every
    out = np.lib.format.open_memmap(folder / f"{code}_{name}.npy", "w+", np.uint8, (count, H, W))
    far = np.zeros((count, 70, 909), np.uint8)
    vf = f"select='not(mod(n,{every}))',scale=1812:1017,pad={W}:1032:6:9,crop={W}:{H}:0:0"
    with subprocess.Popen(["ffmpeg", "-v", "error", "-threads", "3", "-i", str(raw), "-vf", vf, "-vsync", "passthrough", "-f",
                           "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        for i in range(count):
            b = proc.stdout.read(H * W * 3)
            if len(b) < H * W * 3:
                count = i
                break
            f = np.frombuffer(b, np.uint8).reshape(H, W, 3)
            out[i], far[i] = f.min(2), f[90:160, ::2, 1]
        proc.kill()
    raw.unlink()
    np.save(folder / f"{code}_{name}_far.npy", far[:count])
    info = dict(code=code, begun=begun, every=every, count=count)
    done.write_text(json.dumps(info))
    log(info)
    return info


def extract_lap(key, code, lap, log=print):
    """Pictures of one flying lap, one second longer at both ends."""
    t, dist, _ = load_timeline(key, code)
    ok = ~np.isnan(dist)
    a, b = np.interp([(lap - 1) * line_map.load(key).track.length, lap * line_map.load(key).track.length], dist[ok], t[ok])
    f = lambda q: int(lights(code) + (q - LIGHTS_T) * FPS)  # noqa: E731
    return extract(code, f(a - 1) - 50, f(b + 1), f"lap{lap}", log=log)


def frame_clock(info):
    """Frame numbers of the channel for each stored picture."""
    return info["begun"] + info["every"] * np.arange(info["count"])


def load_frames(code, name):
    info = json.loads((WORK / "frames" / f"{code}_{name}.json").read_text())
    return info, np.load(WORK / "frames" / f"{code}_{name}.npy", mmap_mode="r")


class ChannelClip(ot.Clip):
    """A driver channel in the shape the tracker expects. ``pts`` is timeline time, so sync is 0."""

    def __init__(self, key, code, name="lap1", camera=None, yaw0=None, start=None, line=None):
        info, self.img = load_frames(code, name)
        self.key, self.code, self.info = key, code, info
        saved = calibrations().get(code, {})
        self.camera = camera or Camera(**saved["camera"]) if camera or saved else ot.CAMERA
        self.yaw0 = yaw0 if yaw0 is not None else saved.get("yaw0", ot.YAW0)
        self.mask, self.map = car_mask(), line or line_map.load(key)
        self.pts = (frame_clock(info) - lights(code)) / FPS + LIGHTS_T
        self.first = int(np.searchsorted(self.pts, -2.5 if start is None and name == "lap1" else start or -1e9))
        t, dist, _ = load_timeline(key, code)
        ok = ~np.isnan(dist)
        t, dist = t[ok], dist[ok]
        rt, xyz = Session(key).location(number(key, code))
        early = (rt > -8) & (rt < t[0])
        length = self.map.track.length
        rs = (self.map.track.project(xyz[early][:, :2])[0] + length / 2) % length - length / 2
        self.t, self.dist = np.r_[rt[early], t], np.r_[rs, dist]
        self.s = np.interp(self.pts, self.t, self.dist)
        n = np.arange(len(self.pts))
        a, b = np.maximum(n - 2, 0), np.minimum(n + 2, len(n) - 1)
        self.v = np.maximum(self.s[b] - self.s[a], 0) / (self.pts[b] - self.pts[a])


def lights(code):
    return json.loads((WORK / "lights.json").read_text())[code]


def find_lights(code, first=25060, last=25660, log=print):
    """Frame in which the start lights go out: saturated red pixels above the road that vanish at once (+-1 frame).

    The window opens while the first of the five lights are on: earlier, nothing is lit yet.
    """
    raw = WORK / f"{code}_lights.264"
    begun = cut(code, first, last, raw)
    if begun is None:
        raise RuntimeError(f"{code}: the start is not on disk yet")
    b = subprocess.run(["ffmpeg", "-v", "quiet", "-threads", "4", "-i", str(raw), "-vf", "crop=700:170:560:20", "-vsync", "passthrough",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE).stdout
    raw.unlink()
    a = np.frombuffer(b, np.uint8).reshape(-1, 170, 700, 3).astype(np.int16)
    red = a[..., 0] - np.maximum(a[..., 1], a[..., 2]) > 110
    lit = red[:5].mean(0) > .8
    n = np.array([(r & lit).sum() for r in red], float)
    step = [n[k - 3:k].mean() - n[k + 1:k + 4].mean() for k in range(4, len(n) - 4)]
    k = int(np.argmax(step)) + 4
    log(f"{code}: lights out in frame {begun + k} ({max(step):.0f} red pixels vanish)")
    return begun + k


def calibrations():
    path = WORK / "cameras.json"
    return json.loads(path.read_text()) if path.exists() else {}


def number(key, code):
    return next(d["driver_number"] for d in Session(key).drivers if d["name_acronym"] == code)


def heading_bias(clip, path, span=0.5):
    """Median of camera yaw minus the direction the fitted positions actually move in."""
    f = np.array(sorted(path))
    x, t = np.array([path[i]["x"] for i in f]), clip.pts[f]
    j = np.searchsorted(t, t + span)
    k = np.flatnonzero(j < len(t))
    j = j[k]
    ok = (t[j] - t[k] < span * 1.3) & (clip.v[f[k]] > 15)
    k, j = k[ok], j[ok]
    csum = np.r_[0, np.cumsum(np.diff(t) * (x[1:, 2] + x[:-1, 2]) / 2)]
    yaw = (csum[j] - csum[k]) / (t[j] - t[k])
    return float(np.median(yaw - (x[j, 1] - x[k, 1]) / (clip.v[f[k]] * (t[j] - t[k]))))


def calibrate(clip, path, frames=112, evaluations=60, log=print):
    """Height, pitch and roll of this car's camera (lens as measured on the first clip)."""
    rows = [dict(frame=i, x=path[i]["x"].tolist()) for i in sorted(path)
            if min(path[i]["n"][1], path[i]["n"][-1]) >= ot.MIN_SIDE and clip.v[i] > 15]
    rows = rows[::max(1, len(rows) // frames)]
    ot._init(clip)
    c, found = clip.camera, []
    first = np.array([c.h, c.pitch * 10, c.roll * 10])
    simplex = np.vstack([first, first + np.diag([.04, .08, .05])])
    with Pool(ot.WORKERS) as pool:
        for part in (rows[::2], rows[1::2]):
            def cost(q):
                cam = (c.f, c.k1, q[0], q[1] / 10, q[2] / 10)
                return sum(pool.map(_calib_cost, [(r, cam) for r in part], chunksize=4))
            r = minimize(cost, first, method="Nelder-Mead", options=dict(maxfev=evaluations, initial_simplex=simplex))
            found.append(r.x)
    a, b = found
    log(f"{clip.code} {len(rows)} frames, two halves: height {a[0]:.3f} / {b[0]:.3f}  pitch {a[1] / 10:.4f} / {b[1] / 10:.4f}"
        f"  roll {a[2] / 10:.4f} / {b[2] / 10:.4f}")
    m = (a + b) / 2
    return Camera(c.f, c.k1, float(m[0]), float(m[1] / 10), float(m[2] / 10)), np.abs(a - b) / [1, 10, 10]


def chains(clip, res, least=8):
    """The best path keeps one chain without a hole over 2 s. Add the best chains before and after it."""
    path = ot.best_path(clip, res) if res else {}
    if len(path) < least:
        return {}
    lo, hi = min(path), max(path)
    path.update(chains(clip, {i: h for i, h in res.items() if i < lo}, least))
    path.update(chains(clip, {i: h for i, h in res.items() if i > hi}, least))
    return path


def result(clip, path):
    return [dict(frame=int(i), t=round(float(clip.pts[i]), 3), s_feed=round(float(clip.s[i]), 2), v=round(float(clip.v[i]), 1),
                 x=np.round(path[i]["x"], 5).tolist(), sd=np.round(path[i]["sd"], 5).tolist(), score=round(path[i]["score"], 2),
                 n={str(k): round(v, 1) for k, v in path[i]["n"].items()}) for i in sorted(path)]


def run_car(key, code, step=4, dense=False, recalibrate=True, name="lap1", tag="", line=None, log=print):
    clip = ChannelClip(key, code, name, line=line)
    path, res = ot.track(clip, step, dense and not recalibrate, log)
    if recalibrate:
        cam, half = calibrate(clip, path, log=log)
        all_ = calibrations()
        all_[code] = dict(camera=vars(cam), yaw0=round(heading_bias(clip, path), 5), halves_differ=np.round(half, 4).tolist())
        (WORK / "cameras.json").write_text(json.dumps(all_, indent=1))
        clip = ChannelClip(key, code, name, line=line)
        path, res = ot.track(clip, step, dense, log)
    path = chains(clip, res)
    rows = result(clip, path)
    (WORK / f"track_{code}_{name}{tag}.json").write_text(json.dumps(rows))
    ds = np.median([r["x"][0] - r["s_feed"] for r in rows])
    log(f"{code}: {len(rows)} poses, camera {vars(clip.camera)}, yaw0 {clip.yaw0:.4f}, along-track vs feed {ds:+.1f} m")
    return rows


def stills(code, times, name="lap1"):
    """Colour pictures at timeline times (snapped to stored frames), same geometry as the tracker's."""
    folder = WORK / "stills"
    folder.mkdir(exist_ok=True)
    info = json.loads((WORK / "frames" / f"{code}_{name}.json").read_text())
    idx = np.round(((np.asarray(times) - LIGHTS_T) * FPS + lights(code) - info["begun"]) / info["every"]).astype(int)
    raw = folder / f"{code}.264"
    if cut(code, info["begun"], info["begun"] + int(idx.max() + 2) * info["every"], raw) != info["begun"]:
        raise RuntimeError("cut did not start on the same key frame as the stored pictures")
    pick = "+".join(f"eq(n,{i * info['every']})" for i in idx)
    vf = f"select='{pick}',scale=1812:1017,pad={W}:1032:6:9,crop={W}:{H}:0:0"
    subprocess.run(["ffmpeg", "-y", "-v", "quiet", "-threads", "4", "-i", str(raw), "-vf", vf, "-vsync", "passthrough",
                    str(folder / f"{code}_part%03d.png")], check=True)
    raw.unlink()
    out = []
    for k, i in enumerate(sorted(set(idx.tolist())), 1):
        path = folder / f"{code}_{i:04d}.png"
        (folder / f"{code}_part{k:03d}.png").rename(path)
        out.append((i, path))
    return out
