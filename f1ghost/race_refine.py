"""Second look: every picture again, starting from where the smoothed track says the car was. Adds guesses to those of the first run."""
import os
import time
from multiprocessing import Pool

import numpy as np

from . import channels as ch
from . import race, race_score
from . import race_solve as rs
from .fast import OUT, Fitter
from .onboard import car_mask

SIGMA = np.array([2.0, .8, .05, .007, .010])
DIM = 120              # brightness limit for paint in pictures where the normal one (165) found nothing: some lenses are hazy
REACH = 3.0            # s: longest hole in the track that is bridged to get a starting point


def starts(P, ts, t):
    """Guesses for time t from the track poses P at times ts: the bridged pose and variations of it."""
    j = np.searchsorted(ts, t)
    a, b = max(j - 1, 0), min(j, len(ts) - 1)
    if min(abs(ts[a] - t), abs(ts[b] - t)) > REACH / 2 or (b > a and ts[b] - ts[a] > REACH):
        return None
    x = P[a] if a == b else P[a] + (P[b] - P[a]) * np.clip((t - ts[a]) / (ts[b] - ts[a]), 0, 1)
    out = [x]
    hole = abs(ts[b] - ts[a])
    for d in ((-.6, .6) if hole < .4 else (-1.6, -.8, .8, 1.6)):
        out.append(x + [0, d, 0, 0, 0])
    for y in (-.05, .05):
        out.append(x + [0, 0, y, 0, 0])
    for s in (-5, 5):
        out.append(x + [s, 0, 0, 0, 0])
    return np.array(out) * [1, 1, 1, .7, .7]


def job(args):
    key, code, t0, tag, new = args
    out = race.RACE / new / f"{code}_{int(t0):05d}.npz"
    src = race.RACE / tag / out.name
    if out.exists() or not src.exists():
        return None
    began = time.time()
    with np.load(src) as z:
        c = {k: z[k] for k in z.files}
    _, tr = race_score.track((tag, code, c["t"][0] - 6, c["t"][-1] + 6, {}))
    ok = (tr["w"] >= race_score.SEEN) & (tr["sd"] < race_score.MAX_SD)
    ts, P = tr["t"][ok], np.column_stack([tr[k][ok] for k in ("ds", "d", "yaw", "pitch", "roll")])
    lmap, cam, yaw0 = race.setup(key, code)
    fit = Fitter(lmap, cam, car_mask())
    f0 = int(round(float(race.frame_of(code, c["t"][0]))))
    rows, which, lost, before = [], [], c["lost"].copy(), np.zeros((0, OUT))
    rear = race_score.other_view(c["t"], c["lost"])
    old = np.split(np.arange(len(c["which"])), np.searchsorted(c["which"], np.arange(1, len(c["t"]))))
    for n, img in enumerate(race.stream(code, f0, len(c["t"]))):
        have, white = c["rows"][old[n]].astype(float), DIM if c["lost"][n] else 165
        off = len(have) and rs.outside(have, lmap)[0] > 0
        if (c["lost"][n] or off) and not rear[n]:
            more, _ = race.candidates(fit, lmap, img, c["s"][n], c["v"][n], race.EVERY / ch.FPS, before, yaw0, white, c["s"][max(n - 1, 0)], wide=False)
            have = race.prune(np.vstack([have, more]))
        before = have
        go = starts(P, ts, c["t"][n]) if len(ts) > 1 else None
        if go is not None:
            go[:, 0] += c["s"][n]
            left, right = float(lmap.at(1, go[0, 0], 0)), float(lmap.at(-1, go[0, 0], 0))
            means = go * [1, 1, 1, 0, 0]
            means[:, 0] = go[0, 0]
            r = race.usable(fit.fit(img, go, SIGMA, (22, 9), means=means, min_white=white), left, right, 3.0, 1.0)
            have = race.prune(np.vstack([have, r]), 10)
        rows.append(have.astype(np.float32))
        which.append(np.full(len(have), n, np.int32))
        lost[n] = not len(have) or have[0, race.SC] < 5
    if len(rows) < len(c["t"]):
        return f"FAILED {code} {t0:.0f}: {len(rows)} of {len(c['t'])} pictures"
    c.update(rows=np.vstack(rows), which=np.concatenate(which), lost=lost)
    tmp = out.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **c)
    tmp.rename(out)
    return f"{code} {t0:.0f}: {np.mean(~lost):.0%} found, {time.time() - began:.0f} s"


def _safe(a):
    try:
        return job(a)
    except Exception as e:
        return f"FAILED {a[1]} {a[2]:.0f}: {e!r}"


def run(key, tag, new, workers=12, log=print, stop=1e9):
    (race.RACE / new).mkdir(parents=True, exist_ok=True)
    todo = sorted((float(p.stem.split("_")[1]), race.CARS.index(p.stem.split("_")[0]), p) for p in (race.RACE / tag).glob("???_*.npz") if p.name.count(".") == 1)
    todo = [(key, race.CARS[i], t, tag, new) for t, i, _ in todo if t < stop]
    with Pool(workers) as pool:
        for k, m in enumerate(pool.imap_unordered(_safe, todo)):
            if m:
                log(f"{time.strftime('%H:%M:%S')} {k + 1}/{len(todo)} {m}", flush=True)
    left = [t for t in todo if not (race.RACE / new / f"{t[1]}_{int(t[2]):05d}.npz").exists()]
    log(f"{len(left)} not done", flush=True)
    if not left and stop > 1e8 and (race.RACE / tag / "DONE").exists():
        (race.RACE / new / "DONE").write_text(time.strftime("%F %T"))
