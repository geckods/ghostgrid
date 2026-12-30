"""Track map + race trace (PNG) and an animation of one lap (MP4), from the timeline CSVs."""
import shutil

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402

from .pipeline import load_timeline, load_track  # noqa: E402
from .street_regimes import from_feed  # noqa: E402
from .session import Session, output_dir  # noqa: E402
from .timeline import crossing_time  # noqa: E402

SURFACE, INK, INK2, GRID, ROAD = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c9c8c2"
LAP = 19     # leader's lap to animate: green flag, with cars in the pit lane
FPS = 10     # one frame per timeline sample: real time


class Race:
    def __init__(self, key):
        self.session, self.track = Session(key), load_track(key)
        self.cars = {}
        seen = set()
        for drv in self.session.drivers:
            name, team = drv["name_acronym"], drv["team_name"]
            t, dist, off = load_timeline(key, name)
            self.cars[name] = dict(t=t, dist=dist, off=off, colour="#" + (drv["team_colour"] or "888888"),
                                   second=team in seen, number=drv["driver_number"])
            seen.add(team)

    def leader_times(self):
        """Time at which the first car completes each lap."""
        out, k = [], 1
        while True:
            found = [crossing_time(c["t"], c["dist"], k * self.track.length) for c in self.cars.values()]
            found = [x for x in found if x is not None]
            if not found:
                return np.array(out)
            out.append(min(found))
            k += 1

    def pit_path(self):
        """The longest single pass through the pit lane, for drawing it."""
        best = []
        for car in self.cars.values():
            inside = np.nan_to_num(car["off"]) < -8
            edges = np.flatnonzero(np.diff(np.r_[0, inside.astype(int), 0]))
            for a, b in zip(edges[::2], edges[1::2]):
                moved = car["dist"][b - 1] - car["dist"][a]
                if 300 < moved < 800 and b - a > len(best):
                    best = self.track.point_at(car["dist"][a:b], car["off"][a:b])
        return np.asarray(best)


def draw_track(ax, race):
    tr = race.track
    loop = np.vstack([tr.xy, tr.xy[:1]])
    ax.plot(*loop.T, color=ROAD, lw=7, solid_capstyle="round", zorder=1)
    pit = race.pit_path()
    if len(pit):
        ax.plot(*pit.T, color=INK2, lw=1, ls=(0, (4, 3)), zorder=2)
        mid = pit[len(pit) // 2]
        ax.annotate("pit lane", mid, xytext=(0, 14), textcoords="offset points", color=INK2,
                    fontsize=8, ha="center")
    a, b = tr.point_at(0.0, 30), tr.point_at(0.0, -30)
    ax.plot([a[0], b[0]], [a[1], b[1]], color=INK, lw=2, zorder=3)
    ax.annotate("start / finish (s = 0)", a, xytext=(6, 4), textcoords="offset points",
                color=INK, fontsize=8)
    for s in range(500, int(tr.length), 500):
        p, out = tr.point_at(float(s)), tr.point_at(float(s), -55)
        ax.plot(*p, "o", color=INK2, ms=3, zorder=3)
        ax.text(*out, f"{s} m", color=INK2, fontsize=7, ha="center", va="center")
    p, q = tr.point_at(150.0, 45), tr.point_at(300.0, 45)
    ax.annotate("", q, p, arrowprops=dict(arrowstyle="->", color=INK2))
    ax.set_aspect("equal")
    ax.margins(0.08)
    ax.axis("off")


def whole_race_png(race, path):
    info = race.session.info
    fig = plt.figure(figsize=(16, 8), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15])
    left, right = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    draw_track(left, race)
    left.set_title(f"Fitted line, {race.track.length:.0f} m (OpenF1 x/y frame, not north-up)",
                   color=INK, fontsize=10)

    lead = race.leader_times()
    ends = []
    for name, car in race.cars.items():
        gap = np.full(len(lead), np.nan)
        for k, first in enumerate(lead, 1):
            when = crossing_time(car["t"], car["dist"], k * race.track.length)
            if when is not None:
                gap[k - 1] = when - first
        laps = np.arange(1, len(lead) + 1)
        have = ~np.isnan(gap)
        if not have.any():
            continue
        # NaN stays NaN: a crossing that fell in a gap leaves a break in the line
        right.plot(laps, gap, color=car["colour"], lw=1.6, ls="--" if car["second"] else "-",
                   marker=".", ms=2)
        ends.append((int(laps[have][-1]), float(gap[have][-1]), name, car["colour"]))

    placed = []
    for lap, gap, name, colour in sorted(ends, key=lambda e: (e[0] < len(lead) - 3, e[1])):
        retired = lap < len(lead) - 3
        if retired:
            y = gap
            right.plot(lap, y, "x", color=INK, ms=6)
            right.text(lap + 0.5, y, f"{name} out", color=INK, fontsize=7, va="center")
            continue
        y = gap
        while any(abs(y - other) < 3.2 for other in placed):
            y += 3.2
        placed.append(y)
        right.plot([lap, len(lead) + 1.5], [gap, y], color=colour, lw=0.6)
        right.text(len(lead) + 2, y, name, color=INK, fontsize=7.5, va="center")
    for lo, hi in from_feed(race.session.key).get("virtual_safety_car", []):
        a, b = np.interp([lo, hi], lead, np.arange(1, len(lead) + 1))
        right.axvspan(a, b, color=GRID, zorder=0)
        right.text((a + b) / 2, -3, "VSC", ha="center", color=INK2, fontsize=8)
    right.set_xlim(1, len(lead) + 7)
    deepest = max(np.nanmax(line.get_ydata()) for line in right.lines)
    right.set_ylim(deepest + 5, -8)
    right.set_xlabel("leader's lap", color=INK2)
    right.set_ylabel("seconds behind the first car across the line", color=INK2)
    right.set_title("Race trace from the reconstructed timeline (second car of a team dashed; "
                    "breaks = gaps in data)", color=INK, fontsize=10)
    right.set_facecolor(SURFACE)
    right.grid(color=GRID, lw=0.7)
    right.tick_params(colors=INK2)
    for spine in right.spines.values():
        spine.set_visible(False)
    fig.suptitle(f"{info['year']} {info['country_name']} Grand Prix, {info['circuit_short_name']} "
                 f"(OpenF1 session {race.session.key})", color=INK, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=130, facecolor=SURFACE)
    plt.close(fig)


def lap_video(race, path, lap=LAP):
    lead = race.leader_times()
    start, end = lead[lap - 2], lead[lap - 1]
    fig = plt.figure(figsize=(12.8, 7.2), facecolor=SURFACE, dpi=100)
    ax = fig.add_axes([0.0, 0.0, 0.82, 0.93])
    side = fig.add_axes([0.83, 0.02, 0.16, 0.9])
    side.axis("off")
    draw_track(ax, race)
    title = fig.text(0.02, 0.955, "", color=INK, fontsize=13)
    marks, labels = {}, {}
    for name, car in race.cars.items():
        marks[name], = ax.plot([], [], "D" if car["second"] else "o", color=car["colour"], ms=9,
                               mec=INK, mew=0.8, zorder=5)
        labels[name] = ax.text(0, 0, "", color=INK, fontsize=7.5, ha="center", va="center", zorder=6)
    rows = [(side.plot([], [], "o", ms=7, mec=INK, mew=0.6)[0],
             side.text(0.12, 1 - (i + 0.5) / 23, "", color=INK, fontsize=8.5, va="center",
                       family="monospace")) for i in range(len(race.cars))]
    side.set_xlim(0, 1)
    side.set_ylim(0, 1)
    side.text(0, 1.0, "race order    (o 1st car, \u25c7 2nd)", color=INK2, fontsize=8)

    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    frames = np.arange(int(start * 10), int(end * 10) + 1)
    with writer.saving(fig, str(path), dpi=100):
        for n, i in enumerate(frames):
            running, hidden = [], []
            for k, (name, car) in enumerate(race.cars.items()):
                if i >= len(car["dist"]) or np.isnan(car["dist"][i]):
                    marks[name].set_data([], [])
                    labels[name].set_text("")
                    hidden.append((name, "retired" if i >= len(car["dist"]) else "no data"))
                    continue
                dist, off = car["dist"][i], car["off"][i]
                xy = race.track.point_at(dist, off)
                marks[name].set_data([xy[0]], [xy[1]])
                side_of = -34 if off < -8 else (30 if k % 2 else 52)
                labels[name].set_position(race.track.point_at(dist, off + side_of))
                labels[name].set_text(name)
                running.append((dist, name, off < -8))
            running.sort(reverse=True)
            entries = [(name, " pit" if pit else "") for _, name, pit in running]
            entries += [(name, why) for name, why in hidden]
            for r, ((dot, text), (name, note)) in enumerate(zip(rows, entries)):
                gone = note in ("retired", "no data")
                dot.set_data([0.05], [1 - (r + 0.5) / 23])
                dot.set_color(SURFACE if gone else race.cars[name]["colour"])
                dot.set_marker("D" if race.cars[name]["second"] else "o")
                text.set_text(f"{'--' if gone else f'{r + 1:2d}'} {name}{'  ' + note if gone else note}")
                text.set_color(INK2 if gone else INK)
            title.set_text(f"Leader's lap {lap}   t = {i / 10 - start:5.1f} s   (real time; "
                           "a car with no data is not drawn)")
            writer.grab_frame()
    plt.close(fig)
    return len(frames)


def run_render(key):
    race = Race(key)
    out = output_dir(key) / "render"
    out.mkdir(exist_ok=True)
    whole_race_png(race, out / "race.png")
    print("wrote", out / "race.png")
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found: animation skipped")
        return
    n = lap_video(race, out / f"lap{LAP}.mp4")
    print("wrote", out / f"lap{LAP}.mp4", f"({n} frames)")
