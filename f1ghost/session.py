"""Load one cached session into plain arrays. Positions are converted to metres."""
from datetime import datetime

import numpy as np

from . import fetch

UNITS_PER_M = 10.0  # OpenF1 x/y/z are decimetres; checked against car_data speed


def epoch(iso):
    return datetime.fromisoformat(iso).timestamp()


def output_dir(session_key):
    path = fetch.DATA_ROOT / "out" / str(session_key)
    path.mkdir(parents=True, exist_ok=True)
    return path


class Session:
    def __init__(self, key):
        self.key = key
        self.info = fetch.session_info(key)
        self.drivers = sorted(fetch.load(key, "drivers"), key=lambda d: d["driver_number"])
        self.results = {r["driver_number"]: r for r in fetch.load(key, "session_result")}
        self.laps = {}
        for lap in fetch.load(key, "laps"):
            self.laps.setdefault(lap["driver_number"], {})[lap["lap_number"]] = lap
        self.t0 = min(epoch(l[1]["date_start"]) for l in self.laps.values() if 1 in l)

    def location(self, number):
        """``(t, xyz_metres)`` with t in seconds from the race start; unfiltered."""
        rows = fetch.load_location(self.key, number)
        t = np.array([epoch(r["date"]) for r in rows]) - self.t0
        xyz = np.array([[r["x"], r["y"], r["z"]] for r in rows], float) / UNITS_PER_M
        return t, xyz

    def lap_start(self, number, lap):
        value = self.laps.get(number, {}).get(lap, {}).get("date_start")
        return None if value is None else epoch(value) - self.t0

    def retired(self, number):
        r = self.results.get(number, {})
        return bool(r.get("dnf") or r.get("dns") or r.get("dsq"))

    def nominal_end(self, number):
        """End of the car's last timed lap (+5 s), or of the whole race if untimed."""
        laps = self.laps.get(number, {})
        overall = max(epoch(l["date_start"]) - self.t0 + l["lap_duration"]
                      for d in self.laps.values() for l in d.values() if l["lap_duration"])
        if not laps or self.retired(number):
            return overall + 5.0
        last = laps[max(laps)]
        if not last["lap_duration"]:
            return overall + 5.0
        return epoch(last["date_start"]) - self.t0 + last["lap_duration"] + 5.0
