"""Numbers to judge a whole-race run by: how much is placed, and how well two different cars' cameras agree."""
import json
from multiprocessing import Pool

import numpy as np

from . import race
from . import race_solve as rs
from .onboard_merge import CAMERA_LEFT
from .sightings import FOLDER, REAR

KEY = race.KEY
SEEN = .3                  # smoother weight above which a picture counts as having placed the car
BULGE = .34                # m: a tyre's outer edge is seen at its rearmost point, this much nearer than the axle
MAX_SD = .5                # m: more uncertain than this is not called measured


def track(args):
    """Smoothed track of one car: t, s, d, yaw, roll, sd of d, weight; plus how many pictures there were."""
    tag, code, start, stop, kw = args
    c = rs.load(tag, code, start, stop)
    if c is None:
        return code, None
    pick = rs.chain(c, lmap=race.race_map(KEY), **{k: v for k, v in kw.items() if k in ("link", "window", "brk", "out")})
    pick = pick[rs.runs(c["t"][c["which"][pick]])]
    t, m, sd, w = rs.smooth(c, pick, **{k: v for k, v in kw.items() if k in ("paint", "rounds")})
    pic = c["which"][pick]
    n = c["rows"][pick][:, 13:16]
    out = dict(t=t, s=m[:, 0] + c["s"][pic], ds=m[:, 0], d=m[:, 1], yaw=m[:, 2], pitch=m[:, 3], roll=m[:, 4], sd=sd[:, 1], sds=sd[:, 0], w=w,
                      v=c["v"][pic], raw=c["rows"][pick][:, 2], score=c["rows"][pick][:, 11], n=n, all_t=c["t"], all_s=c["s"], all_v=c["v"], lost=c["lost"])
    out["rear"] = np.zeros(len(t), bool)
    away = other_view(c["t"], c["lost"])
    bad = away[np.clip(np.searchsorted(c["t"], t - .01), 0, len(away) - 1)]
    out = {k: v if k.startswith("all_") or k == "lost" else v[~bad] for k, v in out.items()}
    out["all_away"] = away
    return code, with_rear(code, out, start, stop)


def other_view(t, lost, width=20.0, share=.7):
    """True in long stretches where the front-camera model finds next to nothing: the channel shows the rear camera or the one in
    the helmet. The few answers in there are chance fits."""
    n = max(int(width / np.median(np.diff(t))), 1)
    return np.convolve(np.pad(lost.astype(float), n, mode="edge"), np.ones(n) / n, "same")[n:-n] > share


def with_rear(code, front, start, stop):
    """The front camera's track with the stretches where the channel shows the rear camera put in."""
    from . import race_rear
    b = race_rear.turned(code, start, stop) if any((race.RACE / race_rear.FOLDER).glob(f"{code}_*.npz")) else None
    if b is None:
        return front
    b["rear"] = np.ones(len(b["t"]), bool)
    cut = np.flatnonzero(np.diff(b["t"]) > 1.0) + 1
    keep = np.ones(len(front["t"]), bool)
    for r in np.split(b["t"], cut):
        keep &= (front["t"] < r[0]) | (front["t"] > r[-1])
    names = [k for k in front if not k.startswith("all_") and k != "lost"]
    order = np.argsort(np.r_[front["t"][keep], b["t"]])
    return {**front, **{k: np.concatenate([front[k][keep], b[k]])[order] for k in names}}


def tracks(tag, start=-1e9, stop=1e9, workers=8, cars=race.CARS, **kw):
    with Pool(workers) as pool:
        return {c: r for c, r in pool.imap_unordered(track, [(tag, c, start, stop, kw) for c in cars]) if r is not None}


def at(tr, t, reach=.13):
    """Pose at time t between placed pictures at most ``reach`` away on both sides; None if there are none."""
    ok = tr["good"] if "good" in tr else tr.setdefault("good", (tr["w"] >= SEEN) & (tr["sd"] < MAX_SD))
    ts = tr.setdefault("tg", tr["t"][ok])
    j = np.searchsorted(ts, t)
    if j == 0 or j == len(ts) or t - ts[j - 1] > reach or ts[j] - t > reach:
        return None
    u = (t - ts[j - 1]) / max(ts[j] - ts[j - 1], 1e-6)
    if "G" not in tr:
        tr["G"] = np.column_stack([tr[k][ok] for k in ("s", "d", "yaw", "sd", "v")])
    return tr["G"][j - 1] * (1 - u) + tr["G"][j] * u


def compare(key, tr, rows, least=0.0):
    """Every automatic sighting against the seen car's own track: rows of (camera, seen, t, distance, along diff, sideways diff, s, z sd)."""
    lmap = race.race_map(key)
    L, out = lmap.track.length, []
    for code, ahead, t, gap, z, left, sc, *_ in rows:
        if code not in tr or sc < least:
            continue
        b = at(tr[code], t)
        if b is None or tr[code]["rear"][min(np.searchsorted(tr[code]["t"], t), len(tr[code]["t"]) - 1)]:
            continue                                      # not placed, or the picture looks backwards
        ha = np.interp(b[0] % L, lmap._arc, lmap._h) + b[2]
        o = lmap.track.point_at(b[0], b[1])
        p = o + (z + BULGE) * np.array([np.cos(ha), np.sin(ha)]) + left * np.array([-np.sin(ha), np.cos(ha)])
        s, d = (float(q[0]) for q in lmap.track.project(p[None]))
        if not float(lmap.at(-1, s, 0)) - 2.5 < d < float(lmap.at(1, s, 0)) + 2.5:
            continue                                      # beside the road: a billboard, not a car
        best = None
        if any(a != code and at(tr[a], t) is None and tr[a]["all_t"][0] <= t <= tr[a]["all_t"][-1]
               and abs((s + REAR - np.interp(t, tr[a]["all_t"], tr[a]["all_s"]) + L / 2) % L - L / 2) < 9 for a in tr):
            continue                                      # an unplaced car is near: whose tyres these are is not certain
        for a in tr:                                      # the car seen is the one that is nearest there (within 9 m along)
            x = at(tr[a], t) if a != code else None
            if x is None:
                continue
            along = (s - (x[0] - REAR) + L / 2) % L - L / 2
            side = d - (x[1] - CAMERA_LEFT - REAR * np.sin(x[2]))
            if abs(along) < 9 and (best is None or np.hypot(along / 4, side) < np.hypot(best[1] / 4, best[2])):
                best = (a, along, side, x[3])
        if best:
            out.append((code, best[0], t, z, best[1], best[2], b[0] % L, float(np.hypot(b[3], best[3]))))
    return out


def coverage(tr, step=.1):
    """Share of the time from lights-out to the end of the car's race that is placed, per car."""
    out = {}
    for c, r in tr.items():
        ok = (r["w"] >= SEEN) & (r["sd"] < MAX_SD)
        ts, g = r["t"][ok], np.arange(max(0, r["all_t"][0]), r["all_t"][-1], step)
        j = np.searchsorted(ts, g)
        near = np.minimum(np.abs(ts[np.clip(j, 0, len(ts) - 1)] - g), np.abs(ts[np.clip(j - 1, 0, len(ts) - 1)] - g))
        out[c] = (g, near <= .13)
    return out


def without_pits(key, tr, tag="pit"):
    """Drops what the track map made of cars in the pit lane: it is not used, so it must not be judged."""
    path = race.RACE / tag / "visits.json"
    if path.exists():
        for c, a, b, _ in json.loads(path.read_text()):
            if c in tr:
                r = tr[c]
                k = (r["t"] < a + 2.5) | (r["t"] > b - 2.5)
                n = len(r["t"])
                tr[c] = {q: (v[k] if not q.startswith("all_") and q != "lost" and np.ndim(v) and len(v) == n else v) for q, v in r.items() if q not in ("good", "tg", "G")}
    return tr


def objective(key, tag, log=print, start=-1e9, stop=1e9, tr=None, rows=None, **kw):
    """share of time placed x share of car-sees-car checks within 0.5 m sideways."""
    tr = without_pits(key, tr or tracks(tag, start, stop, **kw))
    rows = json.loads((FOLDER / "sightings.json").read_text()) if rows is None else rows
    cov = coverage(tr)
    placed = np.concatenate([v[1] for v in cov.values()]).mean()
    q = compare(key, tr, [r for r in rows if start <= r[2] <= stop])
    e = np.array([r[5] for r in q])
    a = np.array([r[4] for r in q])
    good = np.mean(np.abs(e) < .5)
    J = placed * good
    log(f"J {J:.4f} = placed {placed:.4f} x within 0.5 m {good:.4f} | sideways n {len(e)} median {np.median(e):+.3f} |.| {np.median(np.abs(e)):.3f} "
        f"p90 {np.percentile(np.abs(e), 90):.2f} >1.5 m {np.mean(np.abs(e) > 1.5):.1%} | along median {np.median(a):+.2f} |.| {np.median(np.abs(a)):.2f}", flush=True)
    return dict(J=J, placed=placed, within=good, n=len(e), median_abs=float(np.median(np.abs(e))), p90=float(np.percentile(np.abs(e), 90))), tr, q
