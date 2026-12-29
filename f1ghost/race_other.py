"""A car its own camera cannot place, placed by the camera of a car behind it. Real measurements, but of a second kind: they carry
``source = other_camera``, their own sigma, and are used only where the car's own pictures give nothing (so that the judge, which
compares own pictures with other cameras, stays independent of them)."""
import json

import numpy as np

from . import race
from . import race_score as score
from .onboard_merge import CAMERA_LEFT
from .sightings import REAR

FOLDER = "net10"
NEAR, FAR = 5.0, 33.0             # m of feed gap in which a car behind is asked
SIGMA = (0.30, 0.012)             # m, m per m: spread of single sightings against own tracks; set by ``calibrate``


def holes(tabs, least=.5):
    """{car: [(from, to)]}: stretches on the track without a position."""
    out = {}
    for c, r in tabs.items():
        k = (r["basis"] == "gap") & (r["route"] == "track") & (r["t"] > 0) & (r["reason"] != "not_processed")
        i = np.flatnonzero(k)
        out[c] = [(float(r["t"][q[0]]), float(r["t"][q[-1]])) for q in np.split(i, np.flatnonzero(np.diff(i) > 3) + 1) if len(q) > least * 10]
    return out


def wanted(key, tabs, part=20.0):
    """[(from, to, camera car)]: when to look, merged and cut at multiples of ``part`` seconds."""
    lmap = race.race_map(key)
    L, feeds, need = lmap.track.length, {c: race.Feed(key, c, lmap) for c in race.CARS}, {c: set() for c in race.CARS}
    for c, spans in holes(tabs).items():
        for a, b in spans:
            for t in np.arange(a, b + .01, .5):
                s = float(feeds[c].at(t)[0])
                for o in race.CARS:
                    if o != c and t < feeds[o].end - 3 and NEAR < (s - float(feeds[o].at(t)[0])) % L < FAR and float(feeds[o].at(t)[1]) > 10:
                        need[o].add(int(t // part))
    return sorted((k * part, (k + 1) * part, o) for o, q in need.items() for k in q)


def place(key, tr, folder=None):
    """{car: (n, 6) array}: t, s (camera place), d (camera, m left of the feed line), sigma, distance seen from, index of camera car."""
    lmap = race.race_map(key)
    L, out = lmap.track.length, {c: [] for c in race.CARS}
    feeds = {c: race.Feed(key, c, lmap) for c in race.CARS}
    for p in sorted((folder or race.RACE / FOLDER).glob("???_*.npz")):
        code = p.stem.split("_")[0]
        if code not in tr:
            continue
        with np.load(p) as z:
            rows = z["rows"]
        for _, t, z_, left, *_ in rows:
            b = score.at(tr[code], t)
            if b is None or tr[code]["rear"][min(np.searchsorted(tr[code]["t"], t), len(tr[code]["t"]) - 1)]:
                continue
            ha = np.interp(b[0] % L, lmap._arc, lmap._h) + b[2]
            q = lmap.track.point_at(b[0], b[1]) + (z_ + score.BULGE) * np.array([np.cos(ha), np.sin(ha)]) + left * np.array([-np.sin(ha), np.cos(ha)])
            s, d = (float(v[0]) for v in lmap.track.project(q[None]))
            if not float(lmap.at(-1, s, 0)) - 2.5 < d < float(lmap.at(1, s, 0)) + 2.5:
                continue
            near = sorted((abs((s + REAR - float(feeds[o].at(t)[0]) + L / 2) % L - L / 2), o) for o in race.CARS if o != code and t < feeds[o].end)
            if near[0][0] > 9 or near[1][0] < near[0][0] + 7:
                continue                                  # whose car it is must be beyond doubt: the runner-up at least 7 m worse
            o = near[0][1]
            f = float(feeds[o].at(t)[0])
            out[o].append((t, f + (s + REAR - f + L / 2) % L - L / 2, d + CAMERA_LEFT, float(np.hypot(b[3], np.hypot(SIGMA[0], SIGMA[1] * z_))), z_, race.CARS.index(code)))
    return {c: np.array(sorted(v)).reshape(-1, 6) for c, v in out.items()}


def smooth(rows, width=.35, least=4):
    """Running robust line through the sightings of one car: (t, s, d, sigma) at the sighting times that have enough company."""
    out = []
    for t, *_ in rows:
        k = np.abs(rows[:, 0] - t) <= width
        if k.sum() < least:
            continue
        x, w = rows[k, 0] - t, 1 / rows[k, 3] ** 2
        good = np.ones(k.sum(), bool)
        for _ in range(3):
            fit = [np.polyfit(x[good], rows[k, j][good], 1, w=np.sqrt(w[good]))[-1] if np.ptp(x[good]) > .15 else np.average(rows[k, j][good], weights=w[good]) for j in (1, 2)]
            r = np.abs(rows[k, 2] - fit[1])
            new = r < max(.5, 3 * np.median(r))
            if new.sum() < least or (new == good).all():
                break
            good = new
        if good.mean() > .6:
            out.append((t, *fit, float(np.sqrt(1 / w[good].sum() * 3 + .15 ** 2))))        # neighbours are not independent: factor 3
    return np.array(out).reshape(-1, 4)


def calibrate(key, tr, rows):
    """Sightings of cars that also place themselves: how far apart are the two?  Returns {what: number}."""
    e = []
    for c, r in rows.items():
        for t, s, d, sig in smooth(r):
            x = score.at(tr[c], t) if c in tr else None
            if x is not None:
                e.append((d - x[1], s - x[0], np.hypot(sig, x[3])))
    e = np.array(e)
    if not len(e):
        return dict(n=0)
    return dict(n=len(e), median=float(np.median(e[:, 0])), median_abs=float(np.median(np.abs(e[:, 0]))), within_half=float(np.mean(np.abs(e[:, 0]) < .5)),
                ratio68=float(np.percentile(np.abs(e[:, 0]) / e[:, 2], 68)), ratio95=float(np.percentile(np.abs(e[:, 0]) / e[:, 2], 95)), along=float(np.median(e[:, 1])))


def jobs(key, tabs):
    return json.dumps(wanted(key, tabs))
