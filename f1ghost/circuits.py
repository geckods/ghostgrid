"""One session as the picture map needs it: videos, clock, a rough place of every car, the feed's centre line. Everything that belongs to one
circuit or one session is in ``sessions/<name>.json``; the method's own numbers are in the modules that use them."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import fetch, rough_place

ROOT = Path(__file__).resolve().parents[1]
SESSIONS = ROOT / "sessions"


def names():
    return sorted(p.stem for p in SESSIONS.glob("*.json"))


def data(path):
    """A file named in a session file: absolute, in the repository (dataset/...), or in the data folder."""
    p = Path(path)
    return p if p.is_absolute() else ROOT / p if p.parts[0] == "dataset" else fetch.DATA_ROOT / p


class Circuit:
    def __init__(self, name):
        p = SESSIONS / f"{name}.json"
        if not p.exists():
            raise ValueError(f"no session file {p}; there are: {', '.join(names())}")
        self.facts = f = json.loads(p.read_text())
        self.name, self.key, self.work = name, f["session_key"], fetch.DATA_ROOT / "multi" / name / "map3d"
        self.video, self.codes, self.fps = data(f["video"]), tuple(f["cars"]), f.get("frames_per_s", 50)
        self.lights_t = f["lights"]["t_s"]
        self.main, self.laps = f["map"]["main"], tuple(f["map"]["laps"])
        self.top = f.get("lenses", {})                   # car -> number of its lens in street.LENSES when it is not the usual one
        self.spans = tuple(tuple(x) for x in f["spans_s"])      # when cars are driving
        self.net = self.work.parent / "net"              # where ``street.py watch`` puts what the cars see
        self.seen = [self.net] + [p for p in map(data, [f["sightings"]] if isinstance(f.get("sightings"), str) else f.get("sightings", [])) if p != self.net]
        self._feed = {}

    @property
    @lru_cache(None)
    def _lights(self):
        return json.loads(data(self.facts["lights"]["file"]).read_text())

    @property
    @lru_cache(None)
    def line(self):
        p = self.work / "feed_line.npz"
        if not p.exists():
            from . import street_map
            line, tr = street_map.feed_line(self.key)
            self.work.mkdir(parents=True, exist_ok=True)
            np.savez(p, line=line, length=tr.length)
        return np.load(p)["line"]

    @property
    @lru_cache(None)
    def length(self):
        self.line  # noqa: B018
        return float(np.load(self.work / "feed_line.npz")["length"])

    def frame(self, code, t):
        return self._lights[code] + (np.asarray(t, float) - self.lights_t) * self.fps

    def time(self, code, frame):
        return (np.asarray(frame, float) - self._lights[code]) / self.fps + self.lights_t

    @property
    def clock(self):
        """{car: s to add to its video's time}. The videos start up to 0.1 s apart; cars seeing cars tell how much (``street_check.clocks``)."""
        p = self.work / "clock.json"
        return json.loads(p.read_text())["clock_s"] if p.exists() else {}

    def late(self, code, t):
        """s to add to the times ``t`` of a car's video: the constant, and the slow part where it was learned (``street_clock``)."""
        p, t = self.work / "clock.json", np.asarray(t, float)
        hung = np.zeros(t.shape)
        for a, b, lag in self.facts.get("video_hangs", {}).get(code, ()):       # after a freeze the recording runs behind until it skips ahead again
            hung = np.where((t >= a) & (t < b), -lag, hung)
        if not p.exists():
            return hung
        k = json.loads(p.read_text())
        q = k.get("slow_s", {}).get(code)
        return hung + k["clock_s"].get(code, 0.0) + (np.interp(t, np.arange(len(q)) * k["knot_s"], q) if q else np.zeros(t.shape))

    def _place(self, code):
        if code not in self._feed:
            self._feed[code] = rough_place.KINDS[self.facts["rough_place"]](self, code)
        return self._feed[code]

    def place(self, code, t):
        return self._place(code).at(t)[0]

    def end(self, code):
        return self._place(code).end

    def lap(self, code, k):
        """(start, end) of a lap in seconds."""
        t = np.arange(0, self.end(code), .1)
        s = np.maximum.accumulate(self.place(code, t))
        return float(np.interp((k - 1) * self.length, s, t)), float(np.interp(k * self.length, s, t))


__all__ = ["Circuit", "names", "data"]
