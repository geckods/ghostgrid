"""Edge cases of a race on the finished tables of ``street_export.py``: how much is placed, and how well an independent detector agrees."""
import json

import numpy as np

from . import fetch, monaco, street_check
from .session import epoch

LONG, WIDE = 5.3, 1.9                       # m, a 2026 car
ORDER = ("start", "restart", "safety_car", "pit_lane", "stopped", "side_by_side", "close_behind", "lone", "other_traffic")
ZERO = epoch("2026-06-07T14:20:02+00:00") - 4610.0


def _feed(name):
    return json.loads((fetch.DATA_ROOT / "cache" / f"{name}?session_key={monaco.KEY}.json").read_text())


def pits():
    """{car: [(in, out)]} in seconds. The feed's date is the pit exit."""
    names = {d["driver_number"]: d["name_acronym"] for d in _feed("drivers")}
    out = {}
    for p in _feed("pit"):
        if p.get("lane_duration"):
            t = epoch(p["date"]) - ZERO
            out.setdefault(names[p["driver_number"]], []).append((t - p["lane_duration"], t))
    return out


def label(tabs, length, end=5515.0):
    """{car: regime of every sample}; ``tabs`` = {car: columns of street_check.read}. Red-flag time and time after the flag get "stopped_race"."""
    n = max(len(v["t_s"]) for v in tabs.values())
    S = np.array([np.r_[v["dist_m"], np.full(n - len(v["dist_m"]), np.nan)] for v in tabs.values()])
    lane, out = pits(), {}
    for i, (c, v) in enumerate(tabs.items()):
        m, t = len(v["t_s"]), v["t_s"]
        gap = (S[:, :m] - S[i, :m] + length / 2) % length - length / 2
        gap[i] = np.nan
        ahead, near = np.nanmin(np.where(gap > 0, gap, 1e9), 0), np.nanmin(np.abs(np.where(np.isfinite(gap), gap, 1e9)), 0)
        g = np.full(m, "other_traffic", object)
        g[near > 60] = "lone"
        g[ahead < 15] = "close_behind"
        g[near < LONG] = "side_by_side"
        w = np.interp(t, t[5:-5], (v["dist_m"][10:] - v["dist_m"][:-10])) if m > 20 else np.zeros(m)
        g[(t >= 4610) & (t < 5250) | (t >= 5286) & (t < end)] = "safety_car"
        g[(np.abs(w) < 1.0) & (t > 5)] = "stopped"
        g[t < 30] = "start"
        g[(t > 7870) & (t < 7905)] = "restart"
        for a, b in lane.get(c, []):
            g[(t > a) & (t < b)] = "pit_lane"
        g[(t >= end) & (t < 7870)] = "stopped_race"
        out[c] = g
    return out


def report(tabs, regimes, e, names):
    """{regime: numbers}; ``e``, ``names`` from ``street_check.checks``."""
    basis, reg = np.concatenate([v["basis"] for v in tabs.values()]), np.concatenate([regimes[c] for c in tabs])
    k = np.minimum(np.round(e[:, 0] * 10).astype(int), 10 ** 9)
    at = np.array([regimes[names[int(w)]][min(i, len(regimes[names[int(w)]]) - 1)] for w, i in zip(e[:, 6], k)], object)
    out = {}
    for r in ORDER:
        w = reg == r
        if w.any():
            out[r] = dict(car_seconds=round(float(w.sum() / 10), 1), **{b: round(float(np.mean(basis[w] == b)), 3) for b in ("measured", "inferred", "gap")}, **street_check.summary(e[at == r]))
    return out


__all__ = ["pits", "label", "report"]
