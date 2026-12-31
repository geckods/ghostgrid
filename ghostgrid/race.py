"""Every car, the whole race: candidate poses for each picture (slow, needs the video), kept on disk so that
choosing among them (``race_solve``) can be improved and repeated without decoding anything again."""
import fcntl
import json
import os
import struct
import subprocess
import time
from multiprocessing import Pool, current_process
from pathlib import Path

import numpy as np

from . import channels as ch
from . import line_map
from .fast import OUT, PARTS, Fitter, min_rgb
from .onboard import Camera, H, W, car_mask
from .onboard_track import CAMERA, YAW0
from .pipeline import load_timeline
from .session import Session

RACE = ch.WORK / "race"
LINE_FIX = Path(__file__).resolve().parents[1] / "data" / "line_fix.npz"
KEY = 11315                     # the paint method is a method for one circuit (its white lines, the game's line map): it stays with its session
CARS = ("NOR VER PIA HAD ANT BOR GAS LEC HAM RUS LAW LIN HUL BEA COL OCO ALB ALO STR SAI PER BOT").split()
EVERY = 4                       # video frames per picture: 12.5 pictures a second
CHUNK = 100.0                   # s of race per job
FEED_LATE = 0.25                # s: the feed shows where a car was this long ago (measured: best fit of the paint, 7 cars, 12 laps)
PIT_LINE_WRONG = (3480, 3566)   # m: the game's pit-entry line does not follow the 2026 paint here
KEEP = 8                        # candidates kept per picture
SIGMA = np.array([4.0, 1.5, .06, .009, .009])
# what a run may vary (environment variable GHOSTGRID_OPT, json): brightness paint needs, extra along-track starts in bends (m)
GPU = int(os.environ.get("GHOSTGRID_GPU", 0))      # so many of the workers decode and scale on an NVIDIA card (four times less CPU; it manages about 700 pictures/s in all)
OPT = dict(white=165.0, along=[], **{}) | json.loads(os.environ.get("GHOSTGRID_OPT", "{}"))
X, SC, EX = PARTS["x"], PARTS["score"], PARTS["explained"]


class Feed:
    """The car's place along the track from the timing feed, on the timeline clock."""

    def __init__(self, key, code, lmap):
        t, dist, _ = load_timeline(key, code)
        ok = ~np.isnan(dist)
        t, dist = t[ok], dist[ok]
        rt, xyz = Session(key).location(ch.number(key, code))
        early = (rt > -8) & (rt < t[0])
        length = lmap.track.length
        rs = (lmap.track.project(xyz[early][:, :2])[0] + length / 2) % length - length / 2
        self.t, self.dist = np.r_[rt[early], t], np.r_[rs, dist]
        self.end = float(self.t[-1])

    def at(self, t):
        t = np.asarray(t, float) + FEED_LATE
        s = np.interp(t, self.t, self.dist)
        v = np.maximum(np.interp(t + .08, self.t, self.dist) - np.interp(t - .08, self.t, self.dist), 0) / .16
        return s, v


def race_map(key, fix=None):
    """The game's line map, with the corrections learned from the videos (``bundle.py``) if ``fix`` names a file of them."""
    lmap = line_map.load(key)
    fix = fix or os.environ.get("GHOSTGRID_MAP", "data")          # "data": the corrections in the repository; "none": the game's map
    if fix != "none":
        from .bundle import corrected
        with np.load(LINE_FIX if fix == "data" else RACE / f"{fix}.npz") as z:
            lmap = corrected(lmap, {1: z["left"], -1: z["right"], 2: z["pit"]})
    if 2 in lmap.valid:
        lmap.valid[2] = lmap.valid[2].copy()
        lmap.valid[2][slice(*PIT_LINE_WRONG)] = False
    return lmap


def frame_of(code, t):
    return ch.lights(code) + (np.asarray(t) - ch.LIGHTS_T) * ch.FPS


def offsets(code):
    """Byte offset of every video frame in the mp4, from its index (so that a stretch can be read in one go)."""
    path = ch.WORK / "index" / f"{code}_offsets.npy"
    if path.exists():
        return np.load(path)
    with open(ch.SOURCE / f"{code}.mp4", "rb") as fh:
        size, p = fh.seek(0, 2), 0
        while p < size:                                     # top level: find moov
            fh.seek(p)
            n, kind = struct.unpack(">I4s", fh.read(8))
            n = struct.unpack(">Q", fh.read(8))[0] if n == 1 else n
            if kind == b"moov":
                fh.seek(p)
                moov = fh.read(n)
                break
            p += n
    video = moov[moov.find(b"vmhd"):]                       # tables of the video track follow its header
    table = lambda name, kind, skip: np.frombuffer(video, kind, struct.unpack(">I", video[(a := video.find(name)) + skip:a + skip + 4])[0], a + skip + 4)  # noqa: E731
    a = video.find(b"stsz")
    sizes = np.frombuffer(video, ">u4", struct.unpack(">I", video[a + 12:a + 16])[0], a + 16).astype(np.int64)
    wide = 0 <= video.find(b"co64")
    chunk = table(b"co64" if wide else b"stco", ">u8" if wide else ">u4", 8).astype(np.int64)
    a = video.find(b"stsc")
    stsc = np.frombuffer(video, ">u4", 3 * struct.unpack(">I", video[a + 8:a + 12])[0], a + 12).reshape(-1, 3).astype(int)
    per = np.repeat(stsc[:, 1], np.diff(np.r_[stsc[:, 0] - 1, len(chunk)]))
    first = np.r_[0, np.cumsum(per)[:-1]]
    owner = np.repeat(np.arange(len(chunk)), per)
    run = np.r_[0, np.cumsum(sizes)[:-1]]
    out = chunk[owner] + run - run[first[owner]]
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, out)
    return out


def preload(code, first, last):
    """Read the bytes of frames [first, last) into the page cache, one process at a time: the videos are on a
    spinning disk, which is ten times slower when many decoders read from it at once."""
    o = offsets(code)
    a, b = o[max(int(first) - 150, 0)], o[min(int(last) + 60, len(o) - 1)]
    with open(ch.WORK / "disk.lock", "w") as lock, open(ch.SOURCE / f"{code}.mp4", "rb", buffering=0) as fh:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fh.seek(a)
        while a < b:
            n = len(fh.read(min(1 << 23, b - a)))
            if not n:
                break
            a += n


def stream(code, first, count, every=EVERY, threads=1):
    """min(R,G,B) pictures: frames first, first + every, ... of one channel."""
    if count > 50:
        preload(code, first, first + every * count)
    who = current_process()._identity
    gpu = count > 50 and (who[0] - 1 if who else 0) % os.cpu_count() < GPU
    size_ = "scale_cuda=1812:1017:interp_algo=bicubic,hwdownload,format=nv12" if gpu else "scale=1812:1017"
    vf = f"select='not(mod(n,{every}))',{size_},crop=1812:791:0:0,pad={W}:{H}:6:9"
    cmd = ["ffmpeg", "-v", "error", "-threads", str(threads), *(("-hwaccel", "cuda", "-hwaccel_output_format", "cuda") if gpu else ()),
           "-ss", f"{(first + .5) / ch.FPS:.4f}", "-i", str(ch.SOURCE / f"{code}.mp4"),
           "-frames:v", str(count), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = W * H * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as proc:
        try:
            for _ in range(count):
                b = proc.stdout.read(size)
                if len(b) < size:
                    break
                yield min_rgb(b).reshape(H, W)
        finally:
            proc.kill()


def bend(lmap, s):
    a = np.interp([(s - 8) % lmap.track.length, (s + 25) % lmap.track.length], lmap._arc, lmap._h)
    return abs((a[1] - a[0] + np.pi) % (2 * np.pi) - np.pi) / 33


def prune(rows, keep=KEEP):
    out = []
    for r in rows[np.argsort(-rows[:, SC])]:
        if all(abs(r[2] - q[2]) > .12 or abs(r[3] - q[3]) > .03 for q in out):
            out.append(r)
        if len(out) == keep:
            break
    return np.array(out).reshape(-1, OUT)


def usable(rows, left, right, room=1.6, yaw=.5):
    return rows[(rows[:, 0] == 1) & (rows[:, EX] >= 4) & (np.abs(rows[:, 3]) < yaw) & (rows[:, 7] < .8)
                & (rows[:, 2] > right - room) & (rows[:, 2] < left + room)]


def candidates(fit, lmap, img, s, v, dt, before, yaw0, min_white=None, s_before=0.0, wide=True):
    """Pose guesses for one picture: from a grid over the road, and from the last picture's guesses moved on."""
    min_white = min_white or OPT["white"]
    left, right = float(lmap.at(1, s, 0)), float(lmap.at(-1, s, 0))
    tight = bend(lmap, s) > .006
    yaws = (-.3, -.18, -.06, .06, .18, .3) if tight else (-.08, 0, .08)
    starts = [[s, d, y, 0, 0] for d in np.arange(right + .2, left + .3, 1.6) for y in yaws]
    rows = [usable(fit.fit(img, starts, SIGMA * [1, 1, 2 if tight else 1, 1, 1], (36, 18, 9), min_white=min_white), left, right)]
    if tight or bend(lmap, s + 30) > .006:
        for a in OPT["along"]:
            lo, hi = float(lmap.at(-1, s + a, 0)), float(lmap.at(1, s + a, 0))
            go = [[s + a, d, y, 0, 0] for d in np.arange(lo + .5, hi, 2.) for y in yaws[::2 if tight else 1]]
            rows.append(usable(fit.fit(img, go, SIGMA * [.8, 1, 1.5, 1, 1], (36, 18, 9), min_white=min_white), left, right))
    if len(before):
        b = before[:4, X]
        go = np.column_stack([s + .9 * (b[:, 0] - s_before), b[:, 1] + v * np.sin(b[:, 2] - yaw0) * dt, b[:, 2], .7 * b[:, 3:5]])
        go = np.vstack([go + [0, 0, q, 0, 0] for q in (-.04, .04)])
        rows.append(usable(fit.fit(img, go, SIGMA * [1, .7, 1, 1, 1], (16, 9), means=go * [1, 1, 1, 0, 0], min_white=min_white), left, right))
    out = prune(np.vstack(rows))
    lost = not len(out) or out[0, SC] < 5
    if lost and wide:           # off the road or turned round: look everywhere
        yaws = np.arange(-3, 3.01, .3) if v < 45 else np.arange(-.9, .91, .2)
        starts = [[s, d, y, 0, 0] for d in np.arange(right - 12, left + 12.1, 2.4) for y in yaws]
        far = usable(fit.fit(img, starts, SIGMA * [1, 1, 2, 1, 1], (36, 18, 9), min_white=min_white), left, right, 14, 3.2)
        out = prune(np.vstack([out, far]))
    return out, lost


def setup(key, code):
    lmap = race_map(key)
    saved = ch.calibrations().get(code, {})
    cam = Camera(**saved["camera"]) if saved else CAMERA
    return lmap, cam, saved.get("yaw0", YAW0)


def job(args):
    """One car, one stretch of the race. Writes ``<tag>/<CODE>_<start>.npz``; skipped if it exists."""
    key, code, t0, tag, every = args
    out = RACE / tag / f"{code}_{int(t0):05d}.npz"
    if out.exists():
        return None
    began = time.time()
    lmap, cam, yaw0 = setup(key, code)
    fit, feed = Fitter(lmap, cam, car_mask()), Feed(key, code, lmap)
    f0 = int(np.ceil(frame_of(code, t0) / every)) * every          # same pictures whatever the chunk length
    f1 = frame_of(code, min(t0 + CHUNK, feed.end))
    count = int(np.ceil((f1 - f0) / every))
    if count <= 0:
        return None
    t = (f0 + every * np.arange(count) - ch.lights(code)) / ch.FPS + ch.LIGHTS_T
    s, v = feed.at(t)
    rows, which, lost, bright, before, n = [], [], np.zeros(count, bool), np.zeros(count, np.uint8), np.zeros((0, OUT)), 0
    for n, img in enumerate(stream(code, f0, count, every)):
        before, lost[n] = candidates(fit, lmap, img, s[n], v[n], every / ch.FPS, before, yaw0, s_before=s[max(n - 1, 0)])
        bright[n] = np.median(img[200:560:8, 200:1600:8])
        rows.append(before.astype(np.float32))
        which.append(np.full(len(before), n, np.int32))
    done = len(rows)
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, t=t[:done], s=s[:done], v=v[:done], lost=lost[:done], bright=bright[:done], which=np.concatenate(which),
                        rows=np.vstack(rows), camera=np.array([cam.f, cam.k1, cam.h, cam.pitch, cam.roll, yaw0]))
    tmp.rename(out)
    return f"{code} {t0:.0f}: {done}/{count} pictures, {np.mean(~lost[:done]):.0%} found, {time.time() - began:.0f} s"


def jobs(key, tag, every=EVERY, cars=CARS, start=-3.0, stop=1e9):
    """All stretches in race order, all cars side by side: stopping at any time leaves complete laps for every car."""
    lmap = line_map.load(key)
    ends = {c: Feed(key, c, lmap).end for c in cars}
    k = [(t, i, c) for i, c in enumerate(cars) for t in np.arange(start, min(ends[c], stop), CHUNK)]
    return [(key, c, float(t), tag, every) for t, _, c in sorted(k)]


def run(key, tag, workers=14, log=print, **kw):
    (RACE / tag).mkdir(parents=True, exist_ok=True)
    todo = jobs(key, tag, **kw)
    log(f"{len(todo)} stretches")
    with Pool(workers) as pool:
        for k, m in enumerate(pool.imap_unordered(_safe, todo)):
            if m:
                log(f"{time.strftime('%H:%M:%S')} {k + 1}/{len(todo)} {m}", flush=True)
    (RACE / tag / "DONE").write_text(time.strftime("%F %T"))


def _safe(a):
    try:
        return job(a)
    except Exception as e:                                  # one bad stretch must not end the night
        return f"FAILED {a[1]} {a[2]:.0f}: {e!r}"
