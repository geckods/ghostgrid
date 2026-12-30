"""Monaco race: clock, videos and a rough place along the track for every car at any time.

The position feed dies at t = 391 s. After that the place comes from the speed channel, stretched so that every lap is exactly
one lap long between two crossings of the line (good to a few metres, only used to know where to look in the picture map)."""
import json
from pathlib import Path

import numpy as np

from . import fetch
from .pipeline import load_track
from .session import Session, epoch

KEY = 11299
VIDEO = Path("/mnt/data/f1tv/2026/monaco_race")
WORK = fetch.DATA_ROOT / "multi" / "monaco"
FPS = 50
LIGHTS_T = 0.05
CARS = ("NOR", "VER", "PIA", "HAD", "ANT", "BOR", "GAS", "LEC", "HAM", "RUS", "LAW", "LIN", "HUL", "BEA", "COL", "OCO", "ALB", "ALO", "STR", "SAI", "PER", "BOT")


def lights():
    return json.loads((WORK / "lights.json").read_text())


def frame_at(code, t):
    return lights()[code] + (np.asarray(t, float) - LIGHTS_T) * FPS


class Place:
    """Rough distance driven (m, lap 1 starts near 0 at the line) and speed (m/s) of one car."""

    def __init__(self, session, code, length):
        num = {d["name_acronym"]: d["driver_number"] for d in session.drivers}[code]
        r = fetch.get(f"car_data?session_key={session.key}&driver_number={num}")
        t = np.array([epoch(a["date"]) for a in r]) - session.t0
        v = np.array([a["speed"] for a in r], float) / 3.6
        o = np.argsort(t)
        self.t, self.v = t[o], v[o]
        x = np.r_[0, np.cumsum((self.v[1:] + self.v[:-1]) / 2 * np.diff(self.t))]
        starts = sorted((session.lap_start(num, k), k) for k in session.laps.get(num, {}) if k > 1 and session.lap_start(num, k) is not None)
        self.starts = starts
        ta, xa = [0.0], [None]
        for a, k in starts:
            ta.append(a)
            xa.append((k - 1) * length)
        raw = np.interp(ta, self.t, x)
        # before the first crossing and after the last one: plain speed; between two crossings: stretched
        self.x = x.copy()
        if starts:
            y = np.array(xa[1:], float)
            r1 = raw[1:]
            inside = (x >= r1[0]) & (x <= r1[-1])
            self.x[inside] = np.interp(x[inside], r1, y)
            self.x[x < r1[0]] = y[0] - (r1[0] - x[x < r1[0]])
            self.x[x > r1[-1]] = y[-1] + (x[x > r1[-1]] - r1[-1])
        # every car stands just before the line when the race starts, whatever lap number its first timed crossing got
        self.x -= np.round(np.interp(LIGHTS_T, self.t, self.x) / length) * length
        self.end = float(self.t[self.v > 8][-1]) if (self.v > 8).any() else 0.0

    def at(self, t):
        return np.interp(t, self.t, self.x), np.interp(t, self.t, self.v)


def places(key=KEY):
    s, tr = Session(key), load_track(key)
    return {c: Place(s, c, tr.length) for c in CARS}, tr
