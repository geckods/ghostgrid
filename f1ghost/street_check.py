"""The finished tables against an independent witness: where a general car detector sees the car ahead, compared with where that car's own
pictures put it. The detector knows neither the map nor the race. Its width was set for a focal length of 926 px; the solved one is 1017."""
import csv
import json
from pathlib import Path

import numpy as np

from . import street_map
from .onboard_merge import CAMERA_LEFT
from .sightings import REAR

FAR, LEFT, ALONG = .994, .905, .6          # detector rows to the true focal length and a 1.90 m wide car


def read(path):
    out = {k: [] for k in ("t_s", "dist_m", "lateral_offset_m", "heading_rad", "basis")}
    for r in csv.DictReader(open(path)):
        for k in out:
            out[k].append(r[k])
    b = np.array(out.pop("basis"))
    return {**{k: np.array([float(x or "nan") for x in v]) for k, v in out.items()}, "basis": b}


def checks(circuit, folder, net, basis=("measured",)):
    """Rows: t, place, along, sideways, distance, seen left, watcher, seen car."""
    road, piece = street_map.Road.load(circuit.work / "road.npz"), None
    if (circuit.work / "tunnel" / "road.npz").exists():
        from .street_patch import Piece
        piece = Piece(circuit.work / "tunnel" / "road.npz")
    T, names = {p.stem: read(p) for p in sorted(Path(folder).glob("???.csv"))}, []
    names, L, out = list(T), road.length, []

    def world(r, i, inside):
        """Centre of the car on the road plane, and its heading."""
        s, d, yaw = r["dist_m"][i] % L, r["lateral_offset_m"][i], r["heading_rad"][i]
        m = piece if inside else road
        x = np.interp(s, m.axis if inside else m.arc, np.arange(m.n))
        p = np.array([np.interp(x, np.arange(m.n), m.line[:, k]) for k in range(2)])
        h = np.interp(x, np.arange(m.n), m.h)
        return p + d * np.array([-np.sin(h), np.cos(h)]), h + yaw
    for p in sorted(Path(net).glob("???_?????.npz")):
        c = p.stem[:3]
        if c not in T:
            continue
        for _, t, far, left, *_ in np.load(p)["rows"]:
            i, u = int(np.floor(t * 10)), t * 10 % 1
            ok = lambda r: i + 1 < len(r["t_s"]) and r["basis"][i] in basis and r["basis"][i + 1] in basis  # noqa: E731, B023
            if not ok(T[c]):
                continue
            s = T[c]["dist_m"][i] % L
            inside = piece is not None and piece.weak[0] + 20 < s < piece.weak[1] - 60
            at = lambda r: [a * (1 - u) + b * u for a, b in zip(world(r, i, inside), world(r, i + 1, inside))]  # noqa: E731, B023
            me, h = at(T[c])
            f = np.array([np.cos(h), np.sin(h)])
            n = np.array([-f[1], f[0]])
            X, best = me + (far * FAR + ALONG) * f + (left * LEFT + CAMERA_LEFT) * n, None
            for o in names:
                if o == c or not ok(T[o]) or not -5 < (T[o]["dist_m"][i] - T[c]["dist_m"][i] + L / 2) % L - L / 2 < 80:
                    continue
                y, g = at(T[o])
                e = np.array([np.cos(g), np.sin(g)])
                v = X - (y - REAR * e)
                al, la = v @ e, e[0] * v[1] - e[1] * v[0]
                if abs(al) < 7 and abs(la) < 4 and (best is None or np.hypot(al, 2 * la) < np.hypot(best[2], 2 * best[3])):
                    best = (t, s, al, la, far, left, names.index(c), names.index(o))
            if best:
                out.append(best)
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
