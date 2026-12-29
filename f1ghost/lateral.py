"""A labelled lateral model. OpenF1 contains no lateral position, so nothing here measures one.

What each layer rests on:

* WHEN two cars are alongside: INFERRED from their measured along-track gap (all cars share
  sample times, so the gap is far more precise than either position), and used only when
  something else agrees: OpenF1's overtakes list, the stewards, the press, the start grid,
  or (for backmarkers) the lap count, which comes from the same feed.
* WHICH SIDE each is on: REPORTED (a journalist or driver said so, see ``data/``),
  GRID (start slot), or GUESSED (attacker takes the inside of the next corner).
* HOW FAR apart they are: SYNTHETIC. The least separation that lets two cars fit.

Cars with no such evidence stay on the feed's line. No scatter or "natural" variation is added.
"""
import csv
import itertools
import json
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

from . import fetch
from .ac_files import STEP, grid_slots, track_edges
from .pipeline import load_timeline, load_track
from .session import Session, epoch, output_dir

CAR_WIDTH = 1.9     # m, 2026 maximum (FIA)
CAR_LENGTH = 5.4    # m, ASSUMED: no published maximum length was found
SIDE_GAP = 0.6      # m of air between cars alongside: SYNTHETIC choice
SEPARATION = CAR_WIDTH + SIDE_GAP
TAPER = 2.0         # s to move across before/after being alongside: SYNTHETIC choice
NEAR = 60.0         # m; pairs closer than this are examined
CLOSE = 3.0         # m; a no-pass approach must get this close (gap noise p95 is 2.4 m)
MERGE = 1.5         # s; shorter breaks do not end an episode
PIT = -8.0          # m; feed offsets beyond this are the pit lane
MIN_SPEED = 8.0     # m/s; ignore parked cars
GRID_END = 200.0    # m past the line by which start columns have dissolved: SYNTHETIC choice
SMOOTH = 4.0        # samples (0.4 s); cosmetic
RATE = 10
DATA = Path(__file__).resolve().parents[1] / "data"

FEED, PIT_LANE, GRID, REPORTED, GUESSED, LIMITS, GAP = (
    "feed_line", "pit_feed", "grid_slot", "alongside_side_reported",
    "alongside_side_guessed", "track_limits", "gap")


def wrap(x, length):
    return (x + length / 2) % length - length / 2


def runs(mask):
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, int), 0]))
    return list(zip(edge[::2], edge[1::2]))


def close_breaks(mask, longest):
    """Fill False stretches of at most ``longest`` samples that lie between True ones."""
    out = np.array(mask, bool)
    for a, b in runs(~out):
        if a > 0 and b < len(out) and b - a <= longest:
            out[a:b] = True
    return out


def find_episodes(gap, length=CAR_LENGTH, close=CLOSE):
    """Stretches where two cars overlap lengthways, from one smoothed gap series.

    Returns dicts with ``start, end`` (samples), ``mid`` (closest approach), ``before`` and
    ``after`` (+1 if the first car was/ended ahead) and ``passed``. Approaches that neither
    change the order nor get within ``close`` metres for 0.5 s are dropped as noise.
    """
    out = []
    for a, b in runs(close_breaks(np.abs(gap) < length, int(MERGE * RATE))):
        before = np.sign(gap[a - 1]) if a > 0 else np.sign(gap[a])
        after = np.sign(gap[b]) if b < len(gap) else np.sign(gap[b - 1])
        passed = bool(before != after)
        if passed or np.sum(np.abs(gap[a:b]) < close) >= RATE // 2:
            out.append(dict(start=a, end=b, mid=a + int(np.argmin(np.abs(gap[a:b]))),
                            before=int(before), after=int(after), passed=passed))
    return out


def taper(n, start, end, ramp):
    """1 inside [start, end), easing to 0 over ``ramp`` samples either side."""
    i = np.arange(n)
    away = np.maximum(np.maximum(start - i, i - (end - 1)), 0) / ramp
    return np.where(away < 1, 0.5 * (1 + np.cos(np.pi * np.minimum(away, 1))), 0.0)


def solve_offsets(target, low, high, pairs, sweeps=60):
    """Smallest shifts from ``target`` that honour every pair's separation and the edges.

    ``target``, ``low``, ``high`` are (cars, samples). Each pair is
    ``(left_car, right_car, start, end, separation[end - start], left_share)``.
    """
    x = np.array(target, float)
    for _ in range(sweeps):
        for left, right, a, b, sep, share in pairs:
            short = np.maximum(sep - (x[left, a:b] - x[right, a:b]), 0) * (sep > 0)
            x[left, a:b] += short * share
            x[right, a:b] -= short * (1 - share)
            for car, other, sign in ((left, right, -1), (right, left, 1)):
                bounded = np.clip(x[car, a:b], low[car, a:b], high[car, a:b])
                x[car, a:b] = bounded
    return x


class Race:
    """All timelines on one clock, plus corners and the independent event records."""

    def __init__(self, key):
        self.key, self.session, self.track = key, Session(key), load_track(key)
        self.length = self.track.length
        self.names = {d["driver_number"]: d["name_acronym"] for d in self.session.drivers}
        self.cars = list(self.names.values())
        raw = [load_timeline(key, n) for n in self.cars]
        size = max(len(r[0]) for r in raw)
        pad = lambda v: np.r_[v, np.full(size - len(v), np.nan)]  # noqa: E731
        self.t = np.arange(size) / RATE
        self.dist = np.array([pad(r[1]) for r in raw])
        self.feed = np.array([pad(r[2]) for r in raw])
        self.edge_s, self.left, self.right = track_edges(key, self.track)
        self.corners = self._corners()

    def _corners(self):
        """Turn number, position and direction (+1 left, -1 right) from MultiViewer's API."""
        info = self.session.info
        path = fetch.DATA_ROOT / "external" / "multiviewer" / (
            f"circuit{info['circuit_key']}_{info['year']}.json")
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing: save https://api.multiviewer.app/api/v1/circuits/"
                f"{info['circuit_key']}/{info['year']} there")
        out = {}
        for c in json.loads(path.read_text())["corners"]:
            xy = np.array([[c["trackPosition"]["x"], c["trackPosition"]["y"]]]) / 10
            s = float(self.track.project(xy)[0][0])
            p = self.track.point_at(np.array([s - 30, s, s + 30]))
            u, v = p[1] - p[0], p[2] - p[1]
            out[c["number"]] = (s, 1 if u[0] * v[1] - u[1] * v[0] > 0 else -1)
        return out

    def next_corner(self, s):
        """The first turn whose apex is ahead of ``s`` (or at most 40 m behind)."""
        return min(self.corners, key=lambda n: (self.corners[n][0] - s + 40) % self.length)

    def edges_at(self, dist):
        s = np.nan_to_num(dist) % self.length
        return (np.interp(s, self.edge_s, self.left, period=self.length),
                np.interp(s, self.edge_s, self.right, period=self.length))

    def passing_time(self, car, lap, turn):
        """When ``car`` reaches ``turn`` on ``lap``; None if that falls in a gap."""
        goal = (lap - 1) * self.length + self.corners[turn][0]
        at = np.flatnonzero(self.dist[car] >= goal)
        return None if not len(at) or at[0] == 0 or np.isnan(self.dist[car][at[0] - 1]) else at[0] / RATE


def load_records(race):
    """Evidence that does not come from the location feed's along-track gaps."""
    session, numbers = race.session, race.names
    overtakes = [(epoch(r["date"]) - session.t0, numbers[r["overtaking_driver_number"]],
                  numbers[r["overtaken_driver_number"]]) for r in fetch.load(race.key, "overtakes")]
    h, m, _ = session.info["gmt_offset"].split(":")
    day = session.info["date_start"][:10]
    local = lambda hms: (datetime.fromisoformat(f"{day}T{hms}+00:00").timestamp()  # noqa: E731
                         - int(h) * 3600 - int(m) * 60 - session.t0)
    stewards, limits = [], []
    for r in fetch.load(race.key, "race_control"):
        text = r["message"]
        both = re.search(r"CARS (\d+) \(\w+\) AND (\d+) \(\w+\) NOTED - FORCING.*\((\d+:\d+:\d+)\)", text)
        if both:
            stewards.append((local(both[3]), numbers[int(both[1])], numbers[int(both[2])], text))
        out = re.search(r"CAR (\d+) \(\w+\) TIME .* TRACK LIMITS AT TURN (\d+) LAP (\d+) (\d+:\d+:\d+)", text)
        if out:
            limits.append((numbers[int(out[1])], int(out[2]), int(out[3]), local(out[4])))
    path = DATA / f"observed_sides_{race.key}.csv"
    observed = list(csv.DictReader(open(path))) if path.exists() else []
    for row in observed:
        row["lap"], row["turn"] = int(row["lap"]), int(row["turn"])
    return dict(overtakes=overtakes, stewards=stewards, limits=limits, observed=observed)


def _evidence(race, records, ep, a, b, lapping):
    """Every independent record that agrees with an episode."""
    t0, t1 = ep["start"] / RATE, ep["end"] / RATE
    pair, found = {race.cars[a], race.cars[b]}, []
    if ep["passed"] and lapping:
        found.append("lapping")
    if any({x, y} == pair and t0 - 5 < t < t1 + 20 for t, x, y in records["overtakes"]):
        found.append("openf1_overtakes")
    if any({x, y} == pair and t0 - 8 < t < t1 + 8 for t, x, y, _ in records["stewards"]):
        found.append("stewards")
    return found


def _observed_side(race, records, ep, a, b, taken):
    """The press report nearest to this episode, if its lap and turn fit.

    A side reported for one corner says nothing about the next, so the closest approach must
    lie between 700 m before that corner and 150 m after it.
    """
    best = None
    for i, row in enumerate(records["observed"]):
        if {row["attacker"], row["defender"]} != {race.cars[a], race.cars[b]}:
            continue
        car = race.cars.index(row["attacker"])
        when = race.passing_time(car, row["lap"], row["turn"])
        if when is None or not -150 < wrap(race.corners[row["turn"]][0] - ep["s"], race.length) < 700:
            continue
        away = max(ep["start"] / RATE - when, when - (ep["end"] - 1) / RATE, 0)
        if away <= 6 and (best is None or away < best[0]):
            best = (away, i, row)
    if best is None:
        return None
    taken.add(best[1])
    return best[2]


def detect(race, records):
    """All alongside episodes, with evidence, side and whether the model may use them."""
    episodes, used_reports = [], set()
    speed = np.gradient(race.dist, 1 / RATE, axis=1)
    grid_order = np.argsort(-np.nan_to_num(race.dist[:, 0], nan=-1e9))
    slots = grid_slots(race.key, race.track)
    column = np.zeros(len(race.cars))
    column[grid_order] = slots[1][:len(race.cars)]
    for a, b in itertools.combinations(range(len(race.cars)), 2):
        total = race.dist[a] - race.dist[b]
        with np.errstate(invalid="ignore"):
            gap = wrap(total, race.length)
            ok = ((np.abs(gap) < NEAR) & (race.feed[a] > PIT) & (race.feed[b] > PIT)
                  & (((speed[a] > MIN_SPEED) & (speed[b] > MIN_SPEED)) | (race.t < 8)))
        for lo, hi in runs(ok):
            if hi - lo < 12:
                continue
            smooth = savgol_filter(gap[lo:hi], 11, 1)
            for ep in find_episodes(smooth):
                for k in ("start", "end", "mid"):
                    ep[k] += lo
                # the smoothed gap decides that it happened; the raw gap decides how long it lasts
                raw = np.flatnonzero(np.abs(gap[max(ep["start"] - 10, lo):min(ep["end"] + 10, hi)]) < CAR_LENGTH)
                if len(raw):
                    first = max(ep["start"] - 10, lo)
                    ep["start"], ep["end"] = min(ep["start"], first + raw[0]), max(ep["end"], first + raw[-1] + 1)
                mid = ep["mid"]
                lapping = bool(abs(total[mid] - gap[mid]) > race.length / 2)
                attacker, defender = (b, a) if ep["before"] > 0 else (a, b)
                ep.update(attacker=race.cars[attacker], defender=race.cars[defender],
                          lapping=lapping, s=float(race.dist[a][mid] % race.length),
                          lap=int(race.dist[attacker][mid] // race.length) + 1)
                ep["evidence"] = _evidence(race, records, ep, a, b, lapping)
                report = _observed_side(race, records, ep, a, b, used_reports)
                turn = race.next_corner(ep["s"])
                inside = race.corners[turn][1]
                on_grid = race.dist[a][ep["start"]] < 50 and column[a] != column[b]
                if report:
                    ep["evidence"].append("press")
                    turn, side_of = report["turn"], race.cars.index(report["attacker"])
                    direction = race.corners[turn][1] * (1 if report["side"] == "inside" else -1)
                    ep.update(side_source="reported", side_note=f"{report['attacker']} {report['side']} "
                              f"at T{turn} ({report['source']})")
                    left = side_of if direction > 0 else (a if side_of == b else b)
                elif on_grid:
                    left = a if column[a] > column[b] else b
                    ep.update(side_source="grid", side_note="start column")
                    ep["evidence"].append("grid")
                else:
                    left = attacker if inside > 0 else defender
                    ep.update(side_source="guessed", side_note=f"attacker inside at T{turn}")
                ep.update(turn=turn, left=race.cars[left], right=race.cars[a if left == b else b],
                          used=bool(ep["evidence"]))
                episodes.append(ep)
    episodes.sort(key=lambda e: e["start"])
    make_consistent([e for e in episodes if e["used"]], int(TAPER * RATE))
    return episodes, column, used_reports


def make_consistent(episodes, ramp):
    """Flip guessed sides that contradict the order of cars already side by side.

    Cars cannot be left of each other in a circle, nor swap sides while alongside. Reported
    and grid sides are placed first; a guess yields to whatever order they imply.
    """
    rank = dict(reported=0, grid=1, guessed=2)
    placed = []
    for ep in sorted(episodes, key=lambda e: (rank[e["side_source"]], e["start"])):
        active = [e for e in placed if e["start"] - ramp < ep["end"] + ramp and ep["start"] - ramp < e["end"] + ramp]
        reach, todo = {ep["right"]}, [ep["right"]]
        while todo:
            car = todo.pop()
            for e in active:
                if e["left"] == car and e["right"] not in reach:
                    reach.add(e["right"])
                    todo.append(e["right"])
        if ep["left"] in reach and ep["side_source"] != "reported":
            ep["left"], ep["right"] = ep["right"], ep["left"]
            ep["side_note"] += "; flipped to agree with neighbours"
        placed.append(ep)


def build(race, records, episodes, column):
    """Model offsets relative to the feed line. Returns ``(offset, kind, limit_events)``."""
    cars, size = race.dist.shape
    target, kind = np.zeros((cars, size)), np.full((cars, size), FEED, object)
    left, right = race.edges_at(race.dist)
    # never force a car off the feed line merely because that line runs close to a kerb
    high = np.maximum(left - CAR_WIDTH / 2, 0)
    low = np.minimum(right + CAR_WIDTH / 2, 0)

    # start columns, dissolving between the timing line and GRID_END
    with np.errstate(invalid="ignore"):
        hold = np.clip(1 - race.dist / GRID_END, 0, 1)
    hold = np.nan_to_num(np.where(race.dist < 0, 1, hold * hold * (3 - 2 * hold)))
    target += hold * column[:, None]
    kind[hold > 0.02] = GRID

    limit_events = []
    for name, turn, lap, when in records["limits"]:
        car = race.cars.index(name)
        seen = race.passing_time(car, lap, turn)
        ok = seen is not None and abs(when - seen) < 10
        limit_events.append(dict(car=name, turn=turn, lap=lap, official_t=when, reconstructed_t=seen, used=ok))
        if not ok:
            continue
        outside = -race.corners[turn][1]
        # the messages give a turn, not a place: assume the exit, where the line runs widest
        a = int(seen * RATE)
        room = (left[car] if outside > 0 else -right[car])[a:a + 3 * RATE]
        i = a + int(np.nanargmin(room))
        w = taper(size, i - 2, i + 3, int(TAPER * RATE))
        beyond = (left[car][i] + CAR_WIDTH / 2) if outside > 0 else (right[car][i] - CAR_WIDTH / 2)
        target[car] = np.where(w > 0, w * beyond + (1 - w) * target[car], target[car])
        kind[car][w > 0.02] = LIMITS
    high, low = np.maximum(high, target), np.minimum(low, target)

    pairs, ramp = [], int(TAPER * RATE)
    for ep in (e for e in episodes if e["used"]):
        a, b = max(ep["start"] - ramp, 0), min(ep["end"] + ramp, size)
        sep = SEPARATION * taper(size, ep["start"], ep["end"], ramp)[a:b]
        lf, rt = race.cars.index(ep["left"]), race.cars.index(ep["right"])
        # the car making the move leaves the line; when lapping, the slower car yields
        mover = ep["defender"] if ep["lapping"] else ep["attacker"]
        pairs.append((lf, rt, a, b, sep, 0.75 if ep["left"] == mover else 0.25))
        label = {"reported": REPORTED, "guessed": GUESSED, "grid": GRID}[ep["side_source"]]
        for car in (lf, rt):
            seg = kind[car][a:b]
            seg[(sep > 0.05) & (seg != LIMITS) & ((seg != REPORTED) | (label == REPORTED))] = label
    offset = solve_offsets(target, low, high, pairs)

    with np.errstate(invalid="ignore"):
        pit = race.feed < PIT
    missing = np.isnan(race.dist)
    for car in range(cars):  # soften corners in the path; never across a data gap
        for a, b in runs(~missing[car]):
            offset[car, a:b] = gaussian_filter1d(offset[car, a:b], SMOOTH)
    offset[pit], kind[pit] = 0.0, PIT_LANE
    offset[missing], kind[missing] = np.nan, GAP
    return offset, kind, limit_events


def overlap_seconds(race, offset, episodes):
    """Car-pair seconds in which two bodies share the same space on track, by cause."""
    pairs = {}
    for ep in episodes:
        pairs.setdefault(frozenset((ep["left"], ep["right"])), []).append(ep)
    total = dict(used=0, unconfirmed=0, no_episode=0)
    for a, b in itertools.combinations(range(len(race.cars)), 2):
        with np.errstate(invalid="ignore"):
            hit = ((np.abs(wrap(race.dist[a] - race.dist[b], race.length)) < CAR_LENGTH)
                   & (np.abs(offset[a] - offset[b]) < CAR_WIDTH - 0.01)
                   & (race.feed[a] > PIT) & (race.feed[b] > PIT))
        for i in np.flatnonzero(hit):
            eps = [e for e in pairs.get(frozenset((race.cars[a], race.cars[b])), ())
                   if e["start"] - 20 <= i < e["end"] + 20]
            total["used" if any(e["used"] for e in eps) else "unconfirmed" if eps else "no_episode"] += 1
    return {k: v / RATE for k, v in total.items()}


def shifted_control(race, records, episodes):
    """How often OpenF1's overtakes list matches our same-lap passes, really and by chance."""
    ours = [e for e in episodes if e["passed"] and not e["lapping"] and e["start"] > 30 * RATE]
    def matches(shift):
        moved = dict(records, overtakes=[(t + shift, x, y) for t, x, y in records["overtakes"]])
        return sum("openf1_overtakes" in _evidence(race, moved, e, race.cars.index(e["attacker"]),
                                                   race.cars.index(e["defender"]), False) for e in ours)
    return len(ours), matches(0), [matches(s) for s in (-300, -200, -120, 120, 200, 300)]


def run_lateral(key):
    race = Race(key)
    records = load_records(race)
    episodes, column, used_reports = detect(race, records)
    offset, kind, limits = build(race, records, episodes, column)
    out = output_dir(key) / "lateral"
    out.mkdir(exist_ok=True)

    count = lambda f: sum(1 for e in episodes if f(e))  # noqa: E731
    print("NOTHING BELOW IS A MEASURED LATERAL POSITION. Timing inferred, size synthetic.\n")
    n, real, chance = shifted_control(race, records, episodes)
    print(f"alongside episodes detected: {len(episodes)} ({count(lambda e: e['passed'])} with a change of order)")
    print(f"  same-lap passes after 30 s: {n}; also in OpenF1 /overtakes: {real}; "
          f"same test with that list shifted in time: {chance}")
    rows = records["observed"]
    print(f"  press-reported moves found by the detector: {len(used_reports)}/{len(rows)}"
          + "".join(f"\n    missed: lap {r['lap']} T{r['turn']} {r['attacker']} v {r['defender']}"
                    for i, r in enumerate(rows) if i not in used_reports))
    print(f"  'attacker takes the inside' is right for {sum(r['side'] == 'inside' for r in rows)}/{len(rows)} "
          "of the reported sides")
    print(f"used in the model: {count(lambda e: e['used'])}; left out, nothing else confirms them: "
          f"{count(lambda e: not e['used'])}")
    for src in ("reported", "grid", "guessed"):
        print(f"  side {src:9s}: {count(lambda e: e['used'] and e['side_source'] == src)}")
    good = [e for e in limits if e["used"]]
    lag = [e["official_t"] - e["reconstructed_t"] for e in good]
    print(f"track-limits offences used: {len(good)}/{len(limits)} (official time minus our time at that "
          f"turn: median {np.median(lag):+.1f} s, range {min(lag):+.1f} to {max(lag):+.1f})")

    before, after = overlap_seconds(race, np.zeros_like(offset), episodes), overlap_seconds(race, offset, episodes)
    print("car-pair seconds with two bodies in the same space (before -> after):")
    for k in before:
        print(f"  {k:12s} {before[k]:7.1f} -> {after[k]:6.1f}")
    rate = np.abs(np.diff(offset, axis=1)) * RATE
    print(f"sideways speed: p99 of moving samples {np.nanpercentile(rate[rate > 0.05], 99):.1f} m/s, "
          f"max {np.nanmax(rate):.1f} m/s")
    share = {k: float(np.mean(kind[kind != GAP] == k) * 100) for k in
             (FEED, PIT_LANE, GRID, REPORTED, GUESSED, LIMITS)}
    print("share of car-time by label: " + ", ".join(f"{k} {v:.2f}%" for k, v in share.items()))

    for c, name in enumerate(race.cars):
        with open(out / f"{name}.csv", "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["t_s", "dist_m", "feed_offset_m", "synthetic_offset_m", "offset_basis"])
            last = np.flatnonzero(~np.isnan(race.dist[c]))[-1]
            for i in range(last + 1):
                gap = np.isnan(race.dist[c][i])
                w.writerow([f"{race.t[i]:.1f}"] + (["", "", "", GAP] if gap else [
                    f"{race.dist[c][i]:.2f}", f"{race.feed[c][i]:.2f}", f"{offset[c][i]:.2f}", kind[c][i]]))
    (out / "episodes.json").write_text(json.dumps(
        dict(episodes=[dict(e, start=e["start"] / RATE, end=e["end"] / RATE, mid=e["mid"] / RATE)
                       for e in episodes], track_limits=limits), indent=1, default=float))
    print("wrote", out)


def load_lateral(race):
    """``(offset, kind)`` arrays matching ``race.dist``, from the exported CSVs."""
    offset = np.full(race.dist.shape, np.nan)
    kind = np.full(race.dist.shape, GAP, object)
    for c, name in enumerate(race.cars):
        with open(output_dir(race.key) / "lateral" / f"{name}.csv") as fh:
            for i, row in enumerate(csv.DictReader(fh)):
                if row["offset_basis"] != GAP:
                    offset[c, i], kind[c, i] = float(row["synthetic_offset_m"]), row["offset_basis"]
    return offset, kind
