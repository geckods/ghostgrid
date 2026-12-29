"""Correct the game's painted-line map with paint seen by several cars, and test it on a car that was left out."""
import copy
import json
from multiprocessing import Pool

import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import channels as ch
from . import onboard_track as ot
from .onboard import fit_frame, observe, pose_axes, project

BIN = 2.0          # m of track per bin
MIN_PX = 12.0      # picture pixels per metre of road width a paint point must have to be used
ONE = np.array([1.0, 2.0, .08, .004, .004])     # freedom of a one-line refit (as in onboard_check)
FREE = np.array([2.0, 1.5, .06, .009, .009])

_clips, _line = {}, None


def _measure(job):
    """Refit one picture on map ``_line``; paint offsets in metres (outward +) and the left/right disagreement."""
    src, i, x0 = job
    clip = _clips[src]
    img = clip.img[i]
    x, cov, obs, res, w = fit_frame(img, clip.mask, clip.camera, _line, x0, FREE, (16, 9))
    if cov is None:
        return src, i, None
    keep = observe(img, clip.mask, clip.camera, _line, x, 16, sides=(1, -1))
    axes = pose_axes(_line, clip.camera, x)
    pts = np.zeros((0, 4))
    if len(keep):
        clip.map = _line
        bad = clip.paint_inside(i, axes, keep)
        rows = []
        for side in (1, -1):
            o = keep[(keep[:, 0] == side) & ~bad]
            if not len(o):
                continue
            a, _ = project(clip.camera, axes, _line.edge_points(side, o[:, 1], 0))
            b, _ = project(clip.camera, axes, _line.edge_points(side, o[:, 1], 1))
            width = np.abs(_line.at(side, o[:, 1], 1) - _line.at(side, o[:, 1], 0))
            ppm = np.abs(np.sum((b - a) * o[:, 2:4], 1)) / width
            ok = ppm > MIN_PX
            rows.append(np.column_stack([np.full(ok.sum(), side), o[ok, 1], o[ok, 4] / ppm[ok], ppm[ok]]))
        if rows:
            pts = np.vstack(rows)
    one = {}
    if min(obs[(obs[:, 0] == k) & (w > .3), 8].sum() for k in (1, -1)) >= ot.MIN_SIDE:
        for side in (1, -1):
            y, c, *_ = fit_frame(img, clip.mask, clip.camera, _line, x * [1, 1, 1, 0, 0], ONE, (16, 9), sides=(side,))
            if c is not None:
                one[side] = y[1]
    both = one[1] - one[-1] if len(one) == 2 else None
    fit = float(np.sum(obs[:, 8] * (np.abs(res) < 2)))
    return src, i, dict(x=x, s=float(x[0]), pts=pts, split=both, explained=fit)


def measure(jobs, line):
    global _line
    _line = line
    with Pool(ot.WORKERS) as pool:
        return [r for r in pool.imap_unordered(_measure, jobs, chunksize=8) if r[2] is not None]


def profiles(results, length):
    """Median outward paint offset per source, side and 2 m bin: ``{side: {src: array}}``."""
    n = int(length // BIN) + 1
    out = {1: {}, -1: {}}
    by = {}
    for src, _, r in results:
        by.setdefault(src, []).append(r["pts"])
    for src, p in by.items():
        p = np.vstack(p)
        for side in (1, -1):
            q = p[p[:, 0] == side]
            k = ((q[:, 1] % length) // BIN).astype(int)
            v = np.full(n, np.nan)
            order = np.argsort(k)
            for g in np.split(order, np.flatnonzero(np.diff(k[order])) + 1):
                if len(g) >= 3:
                    v[k[g[0]]] = np.median(q[g, 2])
            out[side][src] = v
    return out


def corrected(line, prof, skip=(), least=2, smooth=2.0, limit=0.6):
    """Map with each line moved by the median offset of at least ``least`` cars (none of them in ``skip``)."""
    new = copy.deepcopy(line)
    moved = {}
    for side in (1, -1):
        cars = {}
        for (code, name), v in prof[side].items():
            if code not in skip:
                cars.setdefault(code, []).append(v)
        with np.errstate(all="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                per = np.array([np.nanmedian(v, axis=0) for v in cars.values()])
                mid = np.nanmedian(per, 0)
        have = np.sum(~np.isnan(per), 0) >= least
        val = np.where(have, np.clip(np.nan_to_num(mid), -limit, limit), 0.0)
        e = gaussian_filter1d(val, smooth, mode="wrap") / np.maximum(gaussian_filter1d(have.astype(float), smooth, mode="wrap"), .5)
        shift = np.interp(np.arange(line.n), (np.arange(len(e)) + .5) * BIN, e)
        for col in (0, 1):
            new.edge[side][:, col] += side * shift
        moved[side] = shift
    return new, moved


def quality(results, code, frames=None):
    r = {i: v for (c, _), i, v in results if c == code}
    r = {i: v for i, v in r.items() if frames is None or i in frames}
    split = np.array([v["split"] for v in r.values() if v["split"] is not None])
    res = np.abs(np.concatenate([v["pts"][:, 2] for v in r.values()]))
    return dict(pictures=len(r), both=len(split), split_median=round(float(np.median(np.abs(split))), 3),
                split_p90=round(float(np.percentile(np.abs(split), 90)), 3), split_bias=round(float(np.median(split)), 3),
                paint_offset_median=round(float(np.median(res)), 3), paint_offset_p90=round(float(np.percentile(res, 90)), 3),
                explained=round(float(np.sum([v["explained"] for v in r.values()]))))


def agreement(prof, log=print, smooth=2):
    """Do the offsets repeat between cars at the same place? Correlation per pair of sources."""
    out = []
    for side in (1, -1):
        src = sorted(prof[side])
        for a in range(len(src)):
            for b in range(a + 1, len(src)):
                if src[a][0] == src[b][0]:
                    continue
                u, v = prof[side][src[a]], prof[side][src[b]]
                ok = ~np.isnan(u) & ~np.isnan(v)
                if ok.sum() > 60:
                    c = np.corrcoef(np.clip(u[ok], -1, 1), np.clip(v[ok], -1, 1))[0, 1]
                    sh = np.corrcoef(np.clip(u[ok], -1, 1), np.roll(np.clip(v[ok], -1, 1), 37))[0, 1]
                    out.append((side, src[a], src[b], int(ok.sum()), c, sh))
    c = np.array([o[4] for o in out]); z = np.array([o[5] for o in out])
    log(f"{len(out)} car pairs/sides: correlation of paint offset at the same place median {np.median(c):.2f} "
        f"(range {c.min():.2f} to {c.max():.2f}); shifted by 74 m, as a control: {np.median(z):+.2f}")
    return out


def run(key, sources, held="NOR", rounds=3, log=print):
    """Learn the map from every source except ``held``; report ``held`` before and after."""
    global _clips
    _clips = {(c, n): ch.ChannelClip(key, c, n) for c, n in sources}
    line = next(iter(_clips.values())).map
    jobs = []
    for (c, n), clip in _clips.items():
        rows = json.loads((ch.WORK / f"track_{c}_{n}.json").read_text())
        at = {round(float(t), 3): i for i, t in enumerate(clip.pts)}
        jobs += [((c, n), r["frame"], np.array(r["x"])) for r in rows if r["v"] > 8 and r["frame"] in range(len(at) + 1)]
    log(f"{len(jobs)} pictures from {len(sources)} car-laps; map learned without {held}")
    total = {1: 0.0, -1: 0.0}
    for k in range(rounds + 1):
        res = measure(jobs, line)
        q = quality(res, held)
        log(f"round {k} {held} (left out): {q}")
        prof = profiles(res, line.track.length)
        if k == 0:
            pairs = agreement(prof, log)
            first = q
        if k < rounds:
            line, moved = corrected(line, prof, skip=(held,))
            total = {s: total[s] + moved[s] for s in total}
            pose = {(src, i): r["x"] for src, i, r in res}
            jobs = [(src, i, pose[src, i]) for src, i, _ in jobs if (src, i) in pose]
    for s, n in ((1, "left"), (-1, "right")):
        a = np.abs(total[s])
        log(f"{n} line moved: median {np.median(a[a > 0]):.2f}, 90 % {np.percentile(a[a > 0], 90):.2f}, largest {a.max():.2f} m")
    return line, total, dict(before=first, after=q, pairs=pairs, res=res)
