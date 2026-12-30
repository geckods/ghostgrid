"""Roughly where a car is (to a few metres): only used to know where in the picture map to look, never as a result. One class per kind of
data, not per circuit. All give ``at(t)`` = (distance driven in m, speed in m/s) and ``end`` (s). A session file names the one it needs."""
import numpy as np

from . import fetch
from .session import Session, epoch


class Speed:
    """From the speed feed, stretched so that every lap is exactly one lap long between two crossings of the line. For sessions whose position
    feed is missing or stops early."""
    needs = ("car_data", "laps")

    def __init__(self, circuit, code):
        session, length = Session(circuit.key), circuit.length
        num = {d["name_acronym"]: d["driver_number"] for d in session.drivers}[code]
        r = fetch.get(f"car_data?session_key={session.key}&driver_number={num}")
        t = np.array([epoch(a["date"]) for a in r]) - session.t0
        v = np.array([a["speed"] for a in r], float) / 3.6
        o = np.argsort(t)
        self.t, self.v = t[o], v[o]
        x = np.r_[0, np.cumsum((self.v[1:] + self.v[:-1]) / 2 * np.diff(self.t))]
        starts = sorted((session.lap_start(num, k), k) for k in session.laps.get(num, {}) if k > 1 and session.lap_start(num, k) is not None)
        self.x = x.copy()
        if starts:                                         # before the first crossing and after the last one: plain speed; between: stretched
            y, r1 = np.array([(k - 1) * length for _, k in starts], float), np.interp([a for a, _ in starts], self.t, x)
            inside = (x >= r1[0]) & (x <= r1[-1])
            self.x[inside] = np.interp(x[inside], r1, y)
            self.x[x < r1[0]] = y[0] - (r1[0] - x[x < r1[0]])
            self.x[x > r1[-1]] = y[-1] + (x[x > r1[-1]] - r1[-1])
        # every car stands just before the line when the race starts, whatever lap number its first timed crossing got
        self.x -= np.round(np.interp(circuit.lights_t, self.t, self.x) / length) * length
        self.end = float(self.t[self.v > 8][-1]) if (self.v > 8).any() else 0.0

    def at(self, t):
        return np.interp(t, self.t, self.x), np.interp(t, self.t, self.v)


class Position:
    """From the position feed (``pipeline.run_timeline``), projected on the feed's own centre line."""
    needs = ("location", "laps")
    LATE = 0.25                 # s: the feed shows where a car was this long ago (measured in Austria: 7 cars, 12 laps)

    def __init__(self, circuit, code):
        from .pipeline import load_timeline, load_track
        t, dist, _ = load_timeline(circuit.key, code)
        ok = ~np.isnan(dist)
        t, dist = t[ok], dist[ok]
        session, track = Session(circuit.key), load_track(circuit.key)
        rt, xyz = session.location(next(d["driver_number"] for d in session.drivers if d["name_acronym"] == code))
        early, length = (rt > -8) & (rt < t[0]), track.length
        rs = (track.project(xyz[early][:, :2])[0] + length / 2) % length - length / 2
        self.t, self.dist = np.r_[rt[early], t], np.r_[rs, dist]
        self.end = float(self.t[-1])

    def at(self, t):
        t = np.asarray(t, float) + self.LATE
        s = np.interp(t, self.t, self.dist)
        return s, np.maximum(np.interp(t + .08, self.t, self.dist) - np.interp(t - .08, self.t, self.dist), 0) / .16


KINDS = dict(speed=Speed, position=Position)
__all__ = ["KINDS", "Speed", "Position"]
