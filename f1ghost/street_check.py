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
    """Rows: t, place, along, sideways, distance, seen left, watcher, seen car."""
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
    for p in sorted(Path(net).glob("???_?????.npz")) if Path(net).is_dir() else [Path(net)]:
        for me, t, far, left in sighted(p, names):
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
                out.append((t, s, al[o], la[o], far, left, me, o))
    return np.array(out).reshape(-1, 8), names


def summary(e):
    a = np.abs(e[:, 3])
    return dict(checks=len(e), median_m=round(float(np.median(a)), 3), within_half_m=round(float(np.mean(a < .5)), 3), over_1_m=round(float(np.mean(a > 1)), 3),
                bias_m=round(float(np.median(e[:, 3])), 3), pairs=len(np.unique(e[:, 6:8], axis=0))) if len(e) else dict(checks=0)


def report(circuit, folder, net, log=print):
    e, _ = checks(circuit, folder, net)
    log("all", json.dumps(summary(e)))
    if (circuit.work / "tunnel" / "road.npz").exists():
        k = (e[:, 1] > 1450) & (e[:, 1] < 1950)
        log("tunnel", json.dumps(summary(e[k])))
        log("elsewhere", json.dumps(summary(e[~k])))
    near = (np.abs(e[:, 5]) < 1) & (e[:, 4] > 6) & (e[:, 4] < 22)
    log("straight ahead, 6 to 22 m", json.dumps(summary(e[near])))
    return e


__all__ = ["checks", "summary", "report"]
