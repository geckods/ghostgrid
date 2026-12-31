"""Outside truth: laps the race director deleted for track limits. There the whole car was beyond the white line, so its
centre was at least half a car plus the line's width outside the line's inner edge."""
import re

import numpy as np

from . import fetch

TURNS = {1: 225, 3: 1171, 4: 1985, 5: 2380, 6: 2640, 7: 2935, 8: 3100, 9: 3530, 10: 3750}      # m: start of each turn
AFTER = 170                       # m of road after that point in which the car may run wide
OUT = .95 + .26                   # m: half a car and the painted line
TEXT = re.compile(r"CAR \d+ \((\w+)\) TIME [\d:.]+ DELETED - TRACK LIMITS AT TURN (\d+) LAP (\d+)")
BACK = re.compile(r"CAR \d+ \((\w+)\) TIME ([\d:.]+) WILL BE REINSTATED")


def deleted(key):
    """[(car, turn, lap)] of deleted laps that stayed deleted."""
    msgs = [r["message"] for r in fetch.load(key, "race_control")]
    back = {(m[1], m[2]) for q in msgs if (m := BACK.search(q))}
    return [(m[1], int(m[2]), int(m[3])) for q in msgs if (m := TEXT.search(q)) and (m[1], q.split("TIME ")[1].split()[0]) not in back]


def furthest_out(r, turn, lap, length, last=.0):
    """How far (m) the car's centre was beyond the nearer line at this turn: (largest value held for 0.2 s, share of samples with a value)."""
    a = TURNS[turn] + (lap - 1) * length
    k = (r["s"] >= a) & (r["s"] < a + AFTER)
    v = -np.fmin(r["left"][k], r["right"][k])
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return np.nan, float(ok.mean()) if len(ok) else 0.0
    q = np.sort(v[ok])
    return float(q[-2]), float(ok.mean())


def run(key, tabs, length, log=print):
    out = []
    flagged = deleted(key)
    for car, turn, lap in flagged:
        if car not in tabs:
            continue
        v, share = furthest_out(tabs[car], turn, lap, length)
        rest = [furthest_out(tabs[c], turn, q, length)[0] for c in tabs for q in range(2, int(tabs[c]["lap"].max())) if (c, turn, q) not in flagged]
        rest = np.array([x for x in rest if np.isfinite(x)])
        out.append((car, turn, lap, v, share, float(np.mean(rest < v)) if len(rest) and np.isfinite(v) else np.nan))
        log(f"{car} turn {turn} lap {lap}: centre {v:+.2f} m beyond the line (needs {OUT:.2f}), {share:.0%} of samples placed, "
            f"further out than {out[-1][5]:.0%} of {len(rest)} other passes")
    v = np.array([o[3] for o in out])
    v = v[np.isfinite(v)]
    if len(v):
        log(f"{len(v)} of {len(out)} laps with a value: median {np.median(v):+.2f} m beyond the line, {np.mean(v > OUT - .5):.0%} at or over the needed {OUT:.2f} m within 0.5 m")
    return out
