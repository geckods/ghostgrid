"""The finished tables against an independent witness: where a general car detector sees the car ahead, compared with where that car's own
pictures put it. The detector knows neither the map nor the race. Its width was set for a focal length of 926 px; the solved one is 1017."""
import csv
import json
from pathlib import Path

import numpy as np

from . import street_map
from .onboard_merge import CAMERA_LEFT
from .sightings import REAR

FAR, LEFT, ALONG = .994, .965, .6          # detector rows to the true focal length and a 1.90 m wide car (the same fit in Monaco and Austria)

FLANK = .5                                  # m: a car that is turned shows its side, which moves the middle of what is seen by this much times the sine of the angle


def flank(e):
    """The same checks with that taken out. The usual numbers leave it in, so that they stay comparable with earlier ones."""
    e = e.copy()
    e[:, 3] -= FLANK * e[:, 8]
    return e


def read(path):
    out = {k: [] for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad", "basis")}
    for r in csv.DictReader(open(path)):
        for k in out:
            out[k].append(r[k])
    b = np.array(out.pop("basis"))
    return {**{k: np.array([float(x or "nan") for x in v]) for k, v in out.items()}, "basis": b}


def sighted(path, names):
    """(watching car, t, metres ahead, metres left) of a file of ``netcars.py``: a stretch of one car, or the list of a whole race."""
    if path.suffix == ".json":
        for r in json.loads(path.read_text()):
            if r[0] in names:                           # watcher, car ahead by the feed, t, feed gap, metres ahead, metres left, ...
                yield names.index(r[0]), float(r[2]), float(r[4]), float(r[5])
    elif path.stem[:3] in names:
        for r in np.load(path)["rows"]:
            yield names.index(path.stem[:3]), *map(float, r[1:4])


def checks(circuit, folder, net, basis=("measured",)):
    """Rows: t, place, along, sideways, distance, seen left, watcher, seen car, sine of how far that car is turned to the left of the watcher's own direction."""
    road, piece = street_map.Road.load(circuit.work / "road.npz"), None
    if (circuit.work / "tunnel" / "road.npz").exists():
        from .street_patch import Piece
        piece = Piece(circuit.work / "tunnel" / "road.npz")
    T, names = {p.stem: read(p) for p in sorted(Path(folder).glob("???.csv"))}, []
    names, L, out = list(T), road.length, []

    def world(r, m):
        """Middle of the car on the road plane and its heading, all samples at once."""
        s, x0 = r["dist_m"] % L, np.arange(m.n)
        x = np.interp(s, m.axis if m is piece else m.arc, x0)
        p = np.column_stack([np.interp(x, x0, m.line[:, k]) for k in range(2)])
        h = np.interp(x, x0, m.h)
        return np.column_stack([p + r["lateral_offset_m"][:, None] * np.column_stack([-np.sin(h), np.cos(h)]), h + r["heading_rad"]])
    n = max(len(r["t_s"]) for r in T.values()) + 1
    X, D = np.full((2, len(names), n, 3), np.nan), np.full((len(names), n), np.nan)
    for a, c in enumerate(names):
        good = np.isin(T[c]["basis"], basis)
        for b, m in enumerate((road, piece)):
            if m is not None:
                X[b, a, :len(good)][good] = world(T[c], m)[good]
        D[a, :len(good)] = T[c]["dist_m"]
    files = [f for p in map(Path, net if isinstance(net, (list, tuple)) else [net]) if p.exists() for f in (sorted(p.glob("???_?????.npz")) if p.is_dir() else [p])]
    for p in files:
        S = np.array(list(sighted(p, names))).reshape(-1, 4)
        for i in np.unique(S[:, 0]).astype(int):
            S[S[:, 0] == i, 1] += circuit.late(names[i], S[S[:, 0] == i, 1])
        for me, t, far, left in S:
            me = int(me)
            i, u = int(np.floor(t * 10)), t * 10 % 1
            if i + 1 >= n:
                continue
            s = D[me, i] % L
            k = int(piece is not None and piece.weak[0] + 20 < s < piece.weak[1] - 60)
            at = X[k, :, i] * (1 - u) + X[k, :, i + 1] * u
            if not np.isfinite(at[me, 0]):
                continue
            f = np.array([np.cos(at[me, 2]), np.sin(at[me, 2])])
            q = at[me, :2] + (far * FAR + ALONG) * f + (left * LEFT + CAMERA_LEFT) * np.array([-f[1], f[0]])
            e = np.column_stack([np.cos(at[:, 2]), np.sin(at[:, 2])])
            v = q - (at[:, :2] - REAR * e)
            al, la = np.sum(v * e, 1), e[:, 0] * v[:, 1] - e[:, 1] * v[:, 0]
            gap = (D[:, i] - D[me, i] + L / 2) % L - L / 2
            ok = np.isfinite(al) & (np.abs(al) < 7) & (np.abs(la) < 4) & (gap > -5) & (gap < 80)
            ok[me] = False
            if ok.any():
                o = int(np.argmin(np.where(ok, np.hypot(al, 2 * la), 1e9)))
                out.append((t, s, al[o], la[o], far, left, me, o, np.sin(at[o, 2] - at[me, 2])))
    return np.array(out).reshape(-1, 9), names


def _lag(a):
    circuit, folder, code, number = a
    from . import street_export, street_steady
    r = street_export.load(folder, code)
    if r is None:
        return [np.nan] * 3
    road = street_map.Road.load(circuit.work / "road.npz")
    A = street_export.place(r, road, road.length)[:, :2]
    feed, half = street_steady.channel(circuit.key, number), np.median(A[:, 0]) if len(A) else 0
    wide = np.arange(-1.2, 1.21, .02)
    P = [street_steady.pace(A[w]) if w.sum() > 60 else np.zeros((0, 4)) for w in (A[:, 0] > -1e9, A[:, 0] < half, A[:, 0] >= half)]
    return [street_steady.delay(p, feed, wide) if len(p) > 50 and len(feed[0]) > 100 else np.nan for p in P]


def first_clocks(circuit, folder, pool, agree=.2, log=print):
    """Clocks to begin with: the speed channel is behind every car's pictures by the same delay, so what one car's delay differs from the usual one is its video's clock.
    Good to some 0.04 s. Without it, videos that start 0.2 s apart make cars look a car's length from their place, and seen cars are taken for their neighbours."""
    from .session import Session
    number = {d["name_acronym"]: d["driver_number"] for d in Session(circuit.key).drivers}
    lag = np.array(pool.map(_lag, [(circuit, folder, c, number[c]) for c in circuit.codes]))
    lag = lag - np.nanmedian(lag, 0)                    # what all cars show together is the feed's own delay
    use = np.isfinite(lag).all(1) & (np.abs(lag[:, 1] - lag[:, 2]) < agree)            # whole race, first and second half
    add = np.where(use, np.median(lag, 1), 0)
    note = dict(clock_s={c: round(float(q), 4) for c, q in zip(circuit.codes, add)}, from_the_speed_channel=True, not_known=[c for c, u in zip(circuit.codes, use) if not u])
    (circuit.work / "clock.json").write_text(json.dumps(note, indent=1))
    log("clocks from the speed channel", json.dumps(note), flush=True)


def clocks(circuit, folder, net, log=print):
    """How far the clocks of the videos are apart: a car seen ahead or behind its own place, in proportion to its speed. Adds to the constants in ``clock.json``;
    the slow part is thrown away (``street_clock.learn`` finds it again). Returns the largest change.
    Learned from all sightings; also from each half (alternating 5 s) and tried on the other half."""
    e, names = checks(circuit, folder, net)
    T = [read(Path(folder) / f"{k}.csv")["dist_m"] for k in names]
    v = np.zeros(len(e))
    for i, r in enumerate(e):
        s = T[int(r[7])][max(0, int(r[0] * 10) - 3):int(r[0] * 10) + 5]
        v[i] = (s[-1] - s[0]) / (len(s) - 1) * 10 if len(s) > 1 else np.nan
    k = (v > 5) & (v < 100) & (e[:, 4] > 5) & (e[:, 4] < 35)
    e, v, N = e[k], v[k], len(names)
    A, i = np.zeros((len(e), N + 2)), np.arange(len(e))
    np.add.at(A, (i, e[:, 6].astype(int)), v)
    np.add.at(A, (i, e[:, 7].astype(int)), -v)
    A[:, N], A[:, N + 1] = 1, e[:, 4] - 15

    def fit(k):
        w, prior = np.ones(k.sum()), np.diag(np.r_[np.full(N, 300.0), 1, 1])           # a car hardly ever seen stays at 0
        for _ in range(30):
            x = np.linalg.solve((A[k] * w[:, None]).T @ A[k] + prior, (A[k] * w[:, None]).T @ e[k, 2])
            w = 1 / (1 + (e[k, 2] - A[k] @ x) ** 2)
        return x
    odd = np.floor(e[:, 0] / 5) % 2 == 1
    a, b, x = fit(odd), fit(~odd), fit(odd | ~odd)
    mad = lambda q: float(np.median(np.abs(q - np.median(q))))  # noqa: E731
    before, after = mad(e[:, 2]), mad(np.r_[(e[:, 2] - A @ a)[~odd], (e[:, 2] - A @ b)[odd]])
    seen = np.array([((e[:, 6] == j) | (e[:, 7] == j)).sum() for j in range(N)])
    use = (seen >= 60) & (np.abs((a - np.median(a[:N])) - (b - np.median(b[:N])))[:N] < .05)          # the halves must agree
    use &= after < before                               # and must help the half they were not learned from
    add = np.where(use, x[:N] - np.median(x[:N][seen >= 60]), 0)
    old = circuit.clock
    new = {c: round(float(old.get(c, 0.0) + d), 4) for c, d in zip(names, add)}
    note = dict(sightings=len(e), along_mad_m=round(before, 3), along_mad_held_out_m=round(after, 3), halves_differ_s=round(float(np.median(np.abs((a - b)[:N][use]))), 4) if use.any() else None,
                not_known=[c for c, u in zip(names, use) if not u])
    (circuit.work / "clock.json").write_text(json.dumps(dict(clock_s=new, **note), indent=1))
    log("clocks", json.dumps(dict(clock_s=new, **note)), flush=True)
    return float(np.abs(add).max())


def ladder(path, lights, step=8.0):
    """The starting grid as a ruler: slots are 8 m apart by the rules, one side after the other. How well do the standing cars' places fit such a
    ladder? Tells the error along the road, which cars seeing cars cannot tell from that of the video clocks. None: too few cars measured."""
    R = {}
    if Path(path).exists():
        for r in csv.DictReader(open(path)):
            if float(r["t_s"]) < lights and r["basis"] == "measured":
                R.setdefault(r["car"], []).append(float(r["dist_m"]))
    s = np.sort([np.median(v) for v in R.values() if len(v) >= 10])[::-1]
    if len(s) < 6:
        return None
    off = lambda a: (s - a + step / 2) % step - step / 2  # noqa: E731
    a = min(np.arange(0, step, .05), key=lambda x: np.median(np.abs(off(x))))
    k = np.round((s - a) / step)
    p = np.polyfit(k, s, 1)
    e = s - np.polyval(p, k)
    return dict(cars=len(s), spacing_m=round(float(p[0]), 3), scatter_m=round(float(np.std(e)), 2), median_m=round(float(np.median(np.abs(e))), 2), worst_m=round(float(np.abs(e).max()), 2))


def summary(e):
    a = np.abs(e[:, 3])
    return dict(checks=len(e), median_m=round(float(np.median(a)), 3), within_half_m=round(float(np.mean(a < .5)), 3), over_1_m=round(float(np.mean(a > 1)), 3),
                bias_m=round(float(np.median(e[:, 3])), 3), pairs=len(np.unique(e[:, 6:8], axis=0))) if len(e) else dict(checks=0)


def stretches(circuit, e):
    """{name: rows inside} of the session file's named stretches, and ``elsewhere``."""
    out = {k: (e[:, 1] > a) & (e[:, 1] < b) for k, (a, b) in circuit.facts.get("stretches_m", {}).items()}
    return out | {"elsewhere": ~np.any(list(out.values()), 0)} if out else {}


def straight(e):
    """The checks that cannot be spoiled by a bend or by the camera's direction: the car seen 6 to 22 m straight ahead."""
    return (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)


def report(circuit, folder, net, log=print):
    e, _ = checks(circuit, folder, net)
    log("all", json.dumps(summary(e)))
    for name, k in stretches(circuit, e).items():
        log(name, json.dumps(summary(e[k])))
    log("straight ahead, 6 to 22 m", json.dumps(summary(e[straight(e)])))
    return e


__all__ = ["checks", "ladder", "clocks", "summary", "stretches", "straight", "report"]
