"""What the picture map needs to know of a race: videos, clock, a rough place of every car, the feed's centre line."""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import fetch, monaco, street_map


class Circuit:
    def __init__(self, name):
        self.name, self.work = name, fetch.DATA_ROOT / "multi" / name / "map3d"
        self._feed, self.top = {}, {}                    # top: car -> number of its lens in street.LENSES when it is not the usual one
        if name == "monaco":
            self.key, self.video, self._lights, self.lights_t = monaco.KEY, monaco.VIDEO, monaco.lights(), monaco.LIGHTS_T
            self.codes, self.main, self.laps = monaco.CARS, "HAM31", ("HAM31", "OCO11", "HAD64", "ALO26", "HUL14")
            self.top = {"GAS": 5, **dict.fromkeys(("ANT", "BOT", "NOR", "PIA", "RUS"), 7)}
            self.spans = ((0, 5520), (7870, 8800))      # racing; between them the race was stopped
        elif name == "austria":
            from . import channels, race
            self.key, self.video, self.lights_t = 11315, channels.SOURCE, channels.LIGHTS_T
            self._lights = json.loads((channels.WORK / "lights.json").read_text())
            self.codes, self.main, self.laps = race.CARS, "ALO35", ("ALO35", "LAW17", "PIA50", "LEC66", "GAS33")
            self.top = dict.fromkeys(("ANT", "NOR", "PIA", "RUS", "STR", "VER"), 6)     # 735 to 741 px each, the others 718
            self.spans = ((0, 5300),)
        else:
            raise ValueError(name)

    @property
    @lru_cache(None)
    def line(self):
        p = self.work / "feed_line.npz"
        if not p.exists():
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
        return self._lights[code] + (np.asarray(t, float) - self.lights_t) * 50

    def time(self, code, frame):
        return (np.asarray(frame, float) - self._lights[code]) / 50 + self.lights_t

    @property
    def clock(self):
        """{car: s to add to its video's time}. The videos start up to 0.1 s apart; cars seeing cars tell how much (``street_check.clocks``)."""
        p = self.work / "clock.json"
        return json.loads(p.read_text())["clock_s"] if p.exists() else {}

    def _place(self, code):
        if code not in self._feed:
            if self.name == "monaco":
                from .session import Session
                self._feed[code] = monaco.Place(Session(self.key), code, self.length)
            else:
                from . import race
                self._feed[code] = race.Feed(self.key, code, race.race_map(self.key))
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


__all__ = ["Circuit", "Path"]
