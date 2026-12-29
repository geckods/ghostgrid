"""Follow the onboard camera through the whole video: several pose guesses per frame, then the
sequence of guesses that is best explained by the paint AND by how a car can move."""
import json
import os
import subprocess
from multiprocessing import Pool

import numpy as np

from . import fetch, line_map
from .onboard import H, W, Camera, car_mask, fit_frame, observe, pose_axes, project, samples
from .pipeline import load_timeline
from .session import Session, output_dir

VIDEO = fetch.DATA_ROOT / "video" / "norris_lap1_austria2026.mp4"
DRIVER, NUMBER = "NOR", 1
SYNC = 13.25          # s: video time minus timeline t_s. From yaw correlation; confirmed by paint
YAW0 = 0.0026         # rad: camera heading minus direction of travel (median over the lap)
CAMERA = Camera(f=926.0, k1=0.0043, h=1.039, pitch=0.3552, roll=0.0064)  # scripts/onboard.py calibrate
PRIOR = np.array([4.0, 1.5, 0.06, 0.009, 0.009])  # s, d (about the start value), yaw, pitch, roll
FIRST = 300           # frame; the car is parked on the grid before this
WORKERS = max(1, min(14, (os.cpu_count() or 2) - 2))
MIN_SIDE = 4.0        # weighted edge points a line needs before it counts as seen


def video_times():
    """Time of every frame that decodes (the clip's last packet does not)."""
    path = VIDEO.parent / "frame_times.txt"
    if not path.exists():
        raw = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
                              "frame=best_effort_timestamp_time", "-of", "csv=p=0", str(VIDEO)],
                             stdout=subprocess.PIPE, check=True).stdout.decode()
        path.write_text("\n".join(raw.replace(",", "").split()))
    return np.loadtxt(path)


def frames(n):
    """Memory-mapped min(R,G,B) of the top 800 rows of every frame (paint is white, kerb red is not)."""
    path = VIDEO.parent.parent / "work" / "minrgb.npy"
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        tmp = path.with_suffix(".part.npy")
        out = np.lib.format.open_memmap(tmp, "w+", np.uint8, (n, H, W))
        cmd = ["ffmpeg", "-v", "error", "-i", str(VIDEO), "-vsync", "passthrough", "-vf", f"crop={W}:{H}:0:0",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
            for i in range(n):
                out[i] = np.frombuffer(proc.stdout.read(H * W * 3), np.uint8).reshape(H, W, 3).min(2)
        out.flush()
        tmp.rename(path)
    return np.load(path, mmap_mode="r")


class Clip:
    def __init__(self, key, sync=SYNC, camera=CAMERA, shift=0.0):
        self.key, self.camera = key, camera
        self.first, self.yaw0 = FIRST, YAW0
        self.pts = video_times()
        self.img, self.mask = frames(len(self.pts)), car_mask()
        self.map = line_map.load(key)
        t, dist, _ = load_timeline(key, DRIVER)
        ok = ~np.isnan(dist)
        t, dist = t[ok], dist[ok]
        # the timeline starts 1.3 s after the car moves: use the raw samples before it
        rt, xyz = Session(key).location(NUMBER)
        early = (rt > -8) & (rt < t[0])
        length = self.map.track.length
        rs = (self.map.track.project(xyz[early][:, :2])[0] + length / 2) % length - length / 2
        self.t, self.dist = np.r_[rt[early], t], np.r_[rs, dist]
        self.s = np.interp(self.pts - sync, self.t, self.dist) + shift
        n = np.arange(len(self.pts))
        a, b = np.maximum(n - 4, 0), np.minimum(n + 4, len(n) - 1)
        self.v = np.maximum(self.s[b] - self.s[a], 0) / (self.pts[b] - self.pts[a])

    def edges(self, s):
        return float(self.map.at(1, s, 0)), float(self.map.at(-1, s, 0))

    def bend(self, i):
        lm, length = self.map, self.map.track.length
        a = np.interp([(self.s[i] - 8) % length, (self.s[i] + 25) % length], lm._arc, lm._h)
        return abs((a[1] - a[0] + np.pi) % (2 * np.pi) - np.pi) / 33

    def score(self, i, x):
        """Edge points the pose explains, minus a charge for those it predicts but are not there."""
        obs = observe(self.img[i], self.mask, self.camera, self.map, x, 9)
        if not len(obs):
            return -9.0, 0.0
        axes, ss, missing = pose_axes(self.map, self.camera, x), samples(x[0]), 0.0
        fit = obs[:, 8] / (1 + (obs[:, 4] / obs[:, 5] / 1.5) ** 2) ** 2 * np.clip(obs[:, 6] / 60, 0.3, 1)
        fit = np.where(self.paint_inside(i, axes, obs), -0.5 * obs[:, 8], fit)
        for side in self.map.sides:
            p, z = project(self.camera, axes, self.map.edge_points(side, ss))
            share = np.clip(np.nan_to_num(np.hypot(*np.gradient(p, axis=0).T)) / 10, 0.05, 1)
            q = np.clip(np.nan_to_num(p), 0, [W - 1, H - 1]).astype(int)
            seen = np.sum(share * (np.isfinite(p).all(1) & self.map.ok(side, ss) & (z < 45) & (p[:, 0] > 14)
                                    & (p[:, 0] < W - 12) & (p[:, 1] > 60) & (p[:, 1] < H - 5)
                                    & ~self.mask[q[:, 1], q[:, 0]]))
            # other cars hide the edges often, the pit-entry line hardly ever
            missing += (1.0 if side == 2 else 0.1) * max(seen - fit[obs[:, 0] == side].sum(), 0)
        return float(fit.sum() - missing), float(fit.sum())

    def paint_inside(self, i, axes, obs, white=195):
        """True where the road just inside a supposed track edge is itself painted: then it is not the edge.
        Painted means nearly as bright as the line itself: sunlit asphalt can be brighter than ``white``."""
        bad = np.zeros(len(obs), bool)
        for side in (1, -1):
            q = np.flatnonzero(obs[:, 0] == side)
            if not len(q):
                continue
            base = self.map.at(side, obs[q, 1], 0)
            lit = np.zeros(len(q))
            for inset in (0.3, 0.45, 0.6):
                pt = self.map.world(obs[q, 1], base - side * inset)
                xy, z = project(self.camera, axes, pt)
                xy = xy + obs[q, 2:4] * obs[q, 4:5]
                ok = np.isfinite(xy).all(1) & (xy[:, 0] > 0) & (xy[:, 0] < W - 1) & (xy[:, 1] > 0) & (xy[:, 1] < H - 1)
                k = np.nan_to_num(xy).clip(0, [W - 1, H - 1]).astype(int)
                lit += ok & ~self.mask[k[:, 1], k[:, 0]] & (self.img[i][k[:, 1], k[:, 0]] > np.maximum(white, obs[q, 7] - .4 * obs[q, 6]))
            bad[q] = lit >= 2
        return bad

    def guesses(self, i, starts, prior, searches):
        out = []
        for x0 in starts:
            x, cov, obs, r, w = fit_frame(self.img[i], self.mask, self.camera, self.map, x0, prior, searches)
            if cov is None or abs(x[2]) > 0.5 or cov[1, 1] > 0.64:
                continue
            left, right = self.edges(x[0])
            if not right - 1.6 < x[1] < left + 1.6:
                continue
            sc, explained = self.score(i, x)
            if explained >= 4:
                n = {k: float(obs[(w > 0.3) & (obs[:, 0] == k), 8].sum()) for k in (1, -1, 2)}
                out.append(dict(score=sc, x=x, sd=np.sqrt(np.diag(cov)), n=n))
        return out

    def coarse(self, i):
        left, right = self.edges(self.s[i])
        tight = self.bend(i) > 0.006
        yaws = (-.3, -.18, -.06, .06, .18, .3) if tight else (-.08, 0, .08)
        starts = [[self.s[i], d, y, 0, 0] for d in np.arange(right + .2, left + .3, 1.6) for y in yaws]
        return i, prune(self.guesses(i, starts, PRIOR * [1, 1, 2 if tight else 1, 1, 1], (36, 18, 9)))

    def near(self, job):
        i, starts, old = job
        return i, prune(old + self.guesses(i, starts, PRIOR * [1, .7, 1, 1, 1], (16, 9)))


def prune(cands, keep=8):
    out = []
    for h in sorted(cands, key=lambda h: -h["score"]):
        if all(abs(h["x"][1] - q["x"][1]) > .12 or abs(h["x"][2] - q["x"][2]) > .03 for q in out):
            out.append(h)
        if len(out) == keep:
            break
    return out


def best_path(clip, res, window=2.0):
    """Highest-scoring sequence (frames may be skipped) under dd/dt = V sin(yaw - YAW0)."""
    node = [(i, h) for i in sorted(res) for h in res[i]]
    f = np.array([i for i, _ in node])
    x, sc = np.array([h["x"] for _, h in node]), np.array([h["score"] for _, h in node])
    t, v, ds = clip.pts[f], clip.v[f], x[:, 0] - clip.s[f]
    order = {i: n for n, i in enumerate(sorted(res))}
    n = np.array([order[i] for i in f])
    total, back = sc.copy(), np.full(len(f), -1)
    for k in range(len(f)):
        a, b = np.searchsorted(t, t[k] - window), np.searchsorted(f, f[k])
        if b <= a:
            continue
        j = np.arange(a, b)
        dt = np.maximum(t[k] - t[j], 1e-3)
        vm = (v[k] + v[j]) / 2
        move = vm * np.sin((x[k, 2] + x[j, 2]) / 2 - clip.yaw0) * dt
        e = (((x[k, 1] - x[j, 1] - move) / np.hypot(.25, 1.5 * dt + .02 * vm * dt)) ** 2
             + ((x[k, 2] - x[j, 2]) / (.03 + .35 * dt)) ** 2 + .5 * ((ds[k] - ds[j]) / (1.5 + 6 * dt)) ** 2)
        c = total[j] + sc[k] - 3 * np.minimum(e, 60) - (n[k] - n[j] - 1)
        q = int(np.argmax(c))
        if c[q] > total[k]:
            total[k], back[k] = c[q], j[q]
    path, k = {}, int(np.argmax(total))
    while k >= 0:
        path[int(f[k])] = node[k][1]
        k = back[k]
    return path


def _starts(clip, res, path, i, step):
    keys = np.array(sorted(path))
    out = []
    for q in list(keys[keys < i][-1:]) + list(keys[keys > i][:1]):
        y, dt = path[q]["x"], clip.pts[i] - clip.pts[q]
        if abs(dt) < 1.0:
            d = y[1] + clip.v[i] * np.sin(y[2] - clip.yaw0) * dt
            out += [[clip.s[i] + .7 * (y[0] - clip.s[q]), d, y[2] + j, .7 * y[3], .7 * y[4]] for j in (-.04, .04)]
    for q in (i - step, i + step):
        for h in res.get(q, [])[:2]:
            y = h["x"]
            out.append([clip.s[i] + y[0] - clip.s[q], y[1] + clip.v[i] * np.sin(y[2] - clip.yaw0)
                        * (clip.pts[i] - clip.pts[q]), *y[2:]])
    return out


def track(clip, step=4, dense=True, log=print):
    """``(path, candidates)``: every ``step``-th frame searched from scratch, the rest from neighbours."""
    _init(clip)
    last = len(clip.pts)
    with Pool(WORKERS) as pool:
        idx = list(range(clip.first, last, step))
        res = dict(pool.imap_unordered(_coarse, idx, chunksize=2))
        for _ in range(2):
            path = best_path(clip, res)
            jobs = [(i, _starts(clip, res, path, i, step), res[i]) for i in idx]
            res.update(pool.imap_unordered(_near, jobs, chunksize=4))
        path = best_path(clip, res)
        log(f"  sparse pass: {len(path)} of {len(idx)} frames on the path")
        if dense:
            jobs = [(i, _starts(clip, res, path, i, 1), []) for i in range(clip.first, last) if i not in res]
            for i, h in pool.imap_unordered(_near, jobs, chunksize=8):
                res[i] = h
            path = best_path(clip, res)
            log(f"  all frames: {len(path)} of {last - clip.first} on the path")
    return path, res


_clip = None


def _init(clip):
    global _clip
    _clip = clip


def _coarse(i):
    return _clip.coarse(i)


def _near(job):
    return _clip.near(job)


def save(clip, path, res, name="onboard_frames.json"):
    rows = []
    for i in range(clip.first, len(clip.pts)):
        row = dict(frame=i, video_s=round(float(clip.pts[i]), 4), s_feed=round(float(clip.s[i]), 2))
        h = path.get(i)
        if h:
            row.update(x=[round(float(v), 5) for v in h["x"]], sd=[round(float(v), 5) for v in h["sd"]],
                       score=round(h["score"], 2), n_left=round(h["n"][1], 1), n_right=round(h["n"][-1], 1),
                       n_pit=round(h["n"][2], 1))
        else:
            row["gap"] = "no_line_fit" if not res.get(i) else "inconsistent_with_motion"
        rows.append(row)
    (output_dir(clip.key) / name).write_text(json.dumps(rows))
    return rows


def run_track(key):
    clip = Clip(key)
    path, res = track(clip)
    save(clip, path, res)


def near_edges(clip, i, x, reach=(1.5, 10.0), search=34):
    """Distance from the camera to each visible line, read off the paint nearest the car.

    The pose fit has to bend the map's line shape onto the picture; where 2026 paint differs from
    the map that shape is wrong. This uses only paint within ``reach`` metres ahead and moves the
    map's distance by the gap seen there. Returns ``{side: (metres, points)}``.
    """
    x = np.asarray(x, float)
    axes = pose_axes(clip.map, clip.camera, x)
    left, right = clip.edges(x[0])
    out = {}
    for side in (1, -1):
        obs = observe(clip.img[i], clip.mask, clip.camera, clip.map, x, search, sides=(side,))
        if not len(obs):
            continue
        inner, z = project(clip.camera, axes, clip.map.edge_points(side, obs[:, 1], 0))
        outer, _ = project(clip.camera, axes, clip.map.edge_points(side, obs[:, 1], 1))
        width = np.abs(clip.map.at(side, obs[:, 1], 1) - clip.map.at(side, obs[:, 1], 0))
        scale = np.abs(np.sum((outer - inner) * obs[:, 2:4], 1)) / width     # pixels per metre
        use = (z > reach[0]) & (z < reach[1])
        if use.sum() < 3:
            continue
        gap = obs[use, 4] / scale[use]
        mid = np.median(gap)
        if np.median(np.abs(gap - mid)) > 0.35:                # points do not agree on one line
            continue
        out[side] = (float((left - x[1] if side > 0 else x[1] - right) + mid), int(use.sum()))
    return out
