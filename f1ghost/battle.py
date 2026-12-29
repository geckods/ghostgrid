"""Close-up video of one lap with cars to scale, from the labelled lateral model."""
import subprocess
from concurrent.futures import ProcessPoolExecutor

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FFMpegWriter  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from .lateral import (CAR_LENGTH, CAR_WIDTH, FEED, GRID, GUESSED, LIMITS, PIT_LANE, REPORTED,  # noqa: E402
                      Race, load_lateral)
from .render import GRID as RULE, INK, INK2, SURFACE  # noqa: E402
from .session import output_dir  # noqa: E402

TITLE = "SIDEWAYS POSITIONS ARE SYNTHETIC, NOT MEASURED"
SUBTITLE = ("When cars are alongside: inferred from measured gaps.  Which side: see outline.  "
            "How far apart: synthetic.  Along-track position: measured.")
LAP, FOCUS = 11, ("VER", "HAM")
FPS, WORKERS = 10, 6
HALF = (45.0, 26.0)  # half-size of the close-up in metres
ASPHALT = "#d9d8d3"
STYLE = {REPORTED: ("-", 2.4, "side reported by press / driver"), GUESSED: ((0, (2, 1.2)), 1.8, "side GUESSED"),
         GRID: ((0, (5, 1.5)), 1.6, "start-grid column"), LIMITS: ("-.", 2.0, "track-limits offence (official); place assumed"),
         FEED: ("-", 0.6, "no lateral evidence: on the feed's line"), PIT_LANE: ("-", 0.6, None)}


def rectangle(xy, heading):
    f = np.array([np.cos(heading), np.sin(heading)])
    n = np.array([-f[1], f[0]])
    a, b = CAR_LENGTH / 2, CAR_WIDTH / 2
    # a nose, so that direction is readable
    shape = [(-a, -b), (a * 0.45, -b), (a, -b * 0.35), (a, b * 0.35), (a * 0.45, b), (-a, b)]
    return np.array([xy + f * p + n * q for p, q in shape])


def _segment(args):
    key, lap, focus, first, last, path = args
    race = Race(key)
    offset, kind = load_lateral(race)
    tr, colours = race.track, {}
    for d in race.session.drivers:
        colours[d["name_acronym"]] = "#" + (d["team_colour"] or "888888")
    pair = [race.cars.index(n) for n in focus]

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100, facecolor=SURFACE)
    ax = fig.add_axes([0.01, 0.10, 0.70, 0.76])
    mini = fig.add_axes([0.72, 0.42, 0.27, 0.44])
    fig.text(0.015, 0.955, TITLE, color=INK, fontsize=15, weight="bold", va="center")
    fig.text(0.015, 0.915, SUBTITLE, color=INK2, fontsize=9, va="center")
    clock = fig.text(0.725, 0.955, "", color=INK, fontsize=11, va="center")
    gap_text = fig.text(0.725, 0.37, "", color=INK, fontsize=10, va="top", linespacing=1.5)
    left = tr.point_at(race.edge_s, race.left)
    right = tr.point_at(race.edge_s, race.right)
    for a in (ax, mini):
        a.set_aspect("equal")
        a.axis("off")
    ax.fill(*np.vstack([left, left[:1]]).T, color=ASPHALT, lw=0, zorder=0)
    ax.fill(*np.vstack([right, right[:1]]).T, color=SURFACE, lw=0, zorder=0.5)
    for edge in (left, right):
        ax.plot(*np.vstack([edge, edge[:1]]).T, color=INK2, lw=1.2, zorder=1)
    ax.plot(*np.vstack([tr.xy, tr.xy[:1]]).T, color=INK2, lw=0.7, ls=(0, (2, 4)), zorder=1)
    for number, (s, side) in race.corners.items():
        for a, out, size in ((ax, -side * 17, 11), (mini, -side * 75, 7)):
            a.text(*tr.point_at(s, out), f"T{number}", color=INK2, fontsize=size, ha="center",
                   va="center", clip_on=True)
    mini.plot(*np.vstack([tr.xy, tr.xy[:1]]).T, color=ASPHALT, lw=4, zorder=0)
    lo, hi = tr.xy.min(0) - 110, tr.xy.max(0) + 110
    mini.set_xlim(lo[0], hi[0])
    mini.set_ylim(lo[1], hi[1])
    window, = mini.plot([], [], color=INK, lw=1)
    dots = {n: mini.plot([], [], "o", ms=5, mec=INK, mew=0.5, color=colours[n])[0] for n in race.cars}
    bodies = {n: ax.fill([0, 0, 0], [0, 0, 0], fc=colours[n], ec=INK, zorder=5)[0] for n in race.cars}
    names = {n: ax.text(0, 0, n, color=INK, fontsize=10, weight="bold", ha="center", va="center",
                        zorder=6, clip_on=True) for n in race.cars}
    bar = ax.plot([0, 0], [0, 0], color=INK, lw=2)[0]
    bar_text = ax.text(0, 0, "20 m", color=INK2, fontsize=8, ha="center")
    fig.legend(handles=[Line2D([], [], color=INK, ls=ls, lw=lw, label=text)
                        for ls, lw, text in STYLE.values() if text],
               loc="lower left", bbox_to_anchor=(0.01, 0.005), ncol=5, frameon=False, fontsize=8,
               labelcolor=INK2, handlelength=2.4, columnspacing=1.4)

    # camera: midpoint of the pair, smoothed along the track so gaps do not shake it
    span = np.arange(first - 15, last + 16)
    mid = np.nanmean([race.dist[c][span] for c in pair], axis=0)
    good = ~np.isnan(mid)
    mid = np.interp(span, span[good], mid[good])
    mid = np.convolve(mid, np.ones(11) / 11, mode="same")[15:-15]

    writer = FFMpegWriter(fps=FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p"])
    with writer.saving(fig, path, dpi=100):
        for n, i in enumerate(range(first, last + 1)):
            cx, cy = tr.point_at(mid[n])
            ax.set_xlim(cx - HALF[0], cx + HALF[0])
            ax.set_ylim(cy - HALF[1], cy + HALF[1])
            window.set_data(cx + HALF[0] * np.array([-1, 1, 1, -1, -1]), cy + HALF[1] * np.array([-1, -1, 1, 1, -1]))
            bar.set_data([cx + 22, cx + 42], [cy - 24, cy - 24])
            bar_text.set_position((cx + 32, cy - 23))
            for c, name in enumerate(race.cars):
                here = not np.isnan(offset[c, i])
                for artist in (bodies[name], names[name], dots[name]):
                    artist.set_visible(here)
                if not here:
                    continue
                dist = race.dist[c, i]
                side = race.feed[c, i] + offset[c, i]
                xy = tr.point_at(dist, side)
                ahead, behind = tr.point_at(dist + 4, side), tr.point_at(dist - 4, side)
                body = bodies[name]
                body.set_xy(rectangle(xy, np.arctan2(*(ahead - behind)[::-1])))
                body.set_linestyle(STYLE[kind[c, i]][0])
                body.set_linewidth(STYLE[kind[c, i]][1])
                names[name].set_position(tr.point_at(dist, side + (3.6 if offset[c, i] >= 0 else -3.6)))
                dots[name].set_data([xy[0]], [xy[1]])
            a, b = pair
            gap = race.dist[a, i] - race.dist[b, i]
            clock.set_text(f"Leader's lap {lap}    t = {i / 10:.1f} s")
            if np.isnan(gap):
                lines = "no data for one of them"
            else:
                lines = (f"gap along track {abs(gap):.1f} m, {focus[0] if gap > 0 else focus[1]} ahead  (measured)\n"
                         f"sideways {abs(offset[a, i] - offset[b, i]):.1f} m  (synthetic)")
            gap_text.set_text(f"{focus[0]} v {focus[1]}\n{lines}")
            writer.grab_frame()
    plt.close(fig)
    return path


def run_battle(key, lap=LAP, focus=FOCUS):
    race = Race(key)
    done = np.nanmax(race.dist, axis=0)
    first = int(np.argmax(done >= (lap - 1) * race.length))
    last = int(np.argmax(done >= lap * race.length)) + 5 * FPS  # let the pair finish the lap too
    out = output_dir(key) / "render"
    out.mkdir(exist_ok=True)
    cuts = np.linspace(first, last + 1, WORKERS + 1).astype(int)
    jobs = [(key, lap, focus, a, b - 1, str(out / f"part{n}.mp4")) for n, (a, b) in enumerate(zip(cuts, cuts[1:]))]
    with ProcessPoolExecutor(WORKERS) as pool:
        parts = list(pool.map(_segment, jobs))
    listing = out / "parts.txt"
    listing.write_text("".join(f"file '{p}'\n" for p in parts))
    final = out / f"lap{lap}_lateral_SYNTHETIC.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(listing),
                    "-c", "copy", str(final)], check=True)
    for path in [*parts, listing]:
        (out / path).unlink()
    print("wrote", final, f"({last - first + 1} frames)")
