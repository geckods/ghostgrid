"""Edge cases of a race on the finished tables of ``street_export.py``: how much is placed, and how well an independent detector agrees."""
import numpy as np

from . import fetch, street_check
from .session import Session, epoch

LONG, WIDE = 5.3, 1.9                       # m, a 2026 car
STOPPED_RACE = "stopped_race"
ORDER = ("start", "restart", "safety_car", "virtual_safety_car", "pit_lane", "stopped", "side_by_side", "close_behind", "lone", "other_traffic")


def pits(key):
    """{car: [(in, out)]} in seconds. The feed's date is the pit exit."""
    session, out = Session(key), {}
    names = {d["driver_number"]: d["name_acronym"] for d in session.drivers}
    for p in fetch.load(key, "pit"):
        if p.get("lane_duration"):
            t = epoch(p["date"]) - session.t0
            out.setdefault(names[p["driver_number"]], []).append((t - p["lane_duration"], t))
    return out


def from_feed(key):
    """{event: [[from, to]]} as race control announced it: safety car (until the leader's next lap after "in this lap"), virtual safety car (until
    15 s after "ending"), race stopped (until the session is started again; the cars then still have a lap behind the safety car to do)."""
    session, out, open_ = Session(key), dict(safety_car=[], virtual_safety_car=[], stopped_race=[]), {}
    starts, best = [], 0                                    # moments at which somebody begins a lap no one has begun before
    for t, k in sorted((session.lap_start(n, k), k) for n in session.laps for k in session.laps[n] if session.lap_start(n, k) is not None):
        if k > best:
            starts.append(t)
            best = k
    last = max(starts) + 600

    def close(e, t):
        if e in open_:
            out[e].append([round(open_.pop(e), 1), round(t, 1)])
    for m in sorted(fetch.load(key, "race_control"), key=lambda m: m["date"]):
        t, text = epoch(m["date"]) - session.t0, m["message"].upper()
        if t <= 0:
            continue
        if m["category"] == "SafetyCar":
            e = "virtual_safety_car" if "VSC" in text or "VIRTUAL" in text else "safety_car"
            if "DEPLOYED" in text:
                open_.setdefault(e, t)
            elif "ENDING" in text:
                close(e, t + 15)
            elif "IN THIS LAP" in text:
                close(e, min([x for x in starts if x > t], default=t))
        elif "SESSION ABORTED" in text or m.get("flag") == "RED":
            close("safety_car", t), close("virtual_safety_car", t)
            open_.setdefault("stopped_race", t)
        elif "SESSION STARTED" in text or "SESSION RESUMED" in text:
            close("stopped_race", t)
    for e in list(open_):
        close(e, last)
    return {k: v for k, v in out.items() if v}


def events(circuit):
    """The race's events: from race control, replaced by what the session file gives (times read from the videos are better)."""
    return dict(start=[[-10, 30]]) | from_feed(circuit.key) | circuit.facts.get("events", {})


def label(tabs, length, lane, event):
    """{car: situation of every sample}; ``tabs`` = {car: columns of street_check.read}, ``lane`` from ``pits``, ``event`` from ``events``."""
    n = max(len(v["t_s"]) for v in tabs.values())
    S = np.array([np.r_[v["dist_m"], np.full(n - len(v["dist_m"]), np.nan)] for v in tabs.values()])
    out = {}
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

        def during(e):
            return np.any([(t >= a) & (t < b) for a, b in event.get(e, [])] or [np.zeros(m, bool)], 0)
        for e in ("virtual_safety_car", "safety_car"):
            g[during(e)] = e
        g[(np.abs(w) < 1.0) & (t > 5)] = "stopped"
        g[during("start")] = "start"
        g[during("restart")] = "restart"
        for a, b in lane.get(c, []):
            g[(t > a) & (t < b)] = "pit_lane"
        g[during(STOPPED_RACE)] = STOPPED_RACE
        out[c] = g
    return out


def report(tabs, regimes, e, names, whole=None):
    """{situation: numbers}; ``e``, ``names`` from ``street_check.checks``; ``whole``: labels from t = 0 on, where ``tabs`` holds only a part."""
    whole = whole or regimes
    basis, reg = np.concatenate([v["basis"] for v in tabs.values()]), np.concatenate([regimes[c] for c in tabs])
    k = np.minimum(np.round(e[:, 0] * 10).astype(int), 10 ** 9)
    at = np.array([whole[names[int(w)]][min(i, len(whole[names[int(w)]]) - 1)] for w, i in zip(e[:, 6], k)], object)
    out = {}
    for r in ORDER:
        w = reg == r
        if w.any():
            out[r] = dict(car_seconds=round(float(w.sum() / 10), 1), **{b: round(float(np.mean(basis[w] == b)), 3) for b in ("measured", "inferred", "gap")}, **street_check.summary(e[at == r]))
    return out


__all__ = ["pits", "events", "from_feed", "label", "report"]
