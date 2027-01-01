#!/usr/bin/env python3
"""One lap across the road: every car's sideways place against distance, with the road's two white lines.

    python3 scripts/lap_across_the_road.py --dataset austria_2026_race_pointmap --lap 22 --out figure.png

Reads the tables in `dataset/` only: `lateral_offset_m` (metres left of the reference line), `s_m` (metres
since the start line of the lap), `basis`, and for Austria `to_left_line_m` / `to_right_line_m`, which give
the road's edges. Rows whose basis is not `measured` are left out of the lines and counted in the footnote.
Nothing on the car lines is smoothed: the method's own error is about 0.2-0.3 m, the width of the noise.
"""
import argparse
import csv
import lzma
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from scipy.signal import savgol_filter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "dataset"

# two colours that stay apart for colour-blind readers, and grey for everyone else
HIGHLIGHT = {"VER": "#0072B2", "HAM": "#D55E00"}
GREY = "#b0aa9f"
INK, FAINT, PAPER = "#1a1a1a", "#5c584f", "#fbfaf7"


def read(folder, code):
    f = folder / ("%s.csv.xz" % code)
    if not f.exists():
        return []
    with lzma.open(f, "rt", newline="") as fh:
        return list(csv.DictReader(fh))


def num(row, key):
    v = row.get(key) or ""
    return float(v) if v not in ("", "nan") else float("nan")


def lap_rows(folder, lap):
    """Every car's rows on one lap. The pit lane is another road with offsets of its own, so where a table
    says which road a row is on (`route`, Austria only) only the rows on the track are kept."""
    out, off = {}, 0
    for f in sorted(folder.glob("*.csv.xz")):
        code = f.name.split(".")[0]
        if code == "start" or not code.isalpha():
            continue
        rows = [r for r in read(folder, code) if r.get("lap") == str(lap)]
        if not rows:
            continue
        on = [r for r in rows if (r.get("route") or "track") == "track"]
        off += len(rows) - len(on)
        if on:
            out[code] = on
    return out, off


def edges(cars, step=50.0, least=8, widest=(9.5, 15.0), window=5):
    """The road's two white lines, in `step` metre bins: the median over the cars of offset + to_left and
    offset - to_right. One car's bad reading cannot move a median; a bin where few cars saw the lines can,
    so the medians then pass through a running median of `window` bins and a Savitzky-Golay filter."""
    bins = defaultdict(lambda: ([], []))
    for rows in cars.values():
        for r in rows:
            s, o = num(r, "s_m"), num(r, "lateral_offset_m")
            if not (np.isfinite(s) and np.isfinite(o)):
                continue
            k = int(s // step)
            if np.isfinite(num(r, "to_left_line_m")):
                bins[k][0].append(o + num(r, "to_left_line_m"))
            if np.isfinite(num(r, "to_right_line_m")):
                bins[k][1].append(o - num(r, "to_right_line_m"))
    s, left, right = [], [], []
    for k in sorted(bins):
        lo, hi = bins[k]
        if len(lo) < least or len(hi) < least:
            continue
        L, R = float(np.median(lo)), float(np.median(hi))
        if not (widest[0] <= L - R <= widest[1]):
            continue
        s.append((k + 0.5) * step)
        left.append(L)
        right.append(R)
    s, left, right = np.array(s), np.array(left), np.array(right)
    if len(s) > window + 2:
        h = window // 2
        left = np.array([np.median(left[max(0, i - h):i + h + 1]) for i in range(len(left))])
        right = np.array([np.median(right[max(0, i - h):i + h + 1]) for i in range(len(right))])
        left = savgol_filter(left, 9, 2, mode="interp")
        right = savgol_filter(right, 9, 2, mode="interp")
    return s, left, right


def order_changes(a_rows, b_rows):
    """Where two cars changed order along the road: [(time, metres round the lap, who went ahead)]."""
    ta = np.array([num(r, "t_s") for r in a_rows])
    da = np.array([num(r, "dist_m") for r in a_rows])
    sa = np.array([num(r, "s_m") for r in a_rows])
    tb = np.array([num(r, "t_s") for r in b_rows])
    db = np.array([num(r, "dist_m") for r in b_rows])
    good_a = np.isfinite(ta) & np.isfinite(da) & np.isfinite(sa)
    good_b = np.isfinite(tb) & np.isfinite(db)
    grid = ta[good_a]
    d = da[good_a] - np.interp(grid, tb[good_b], db[good_b])
    out = []
    for i in range(1, len(d)):
        if d[i - 1] < 0 <= d[i]:
            out.append((grid[i], sa[good_a][i], "a"))
        elif d[i - 1] > 0 >= d[i]:
            out.append((grid[i], sa[good_a][i], "b"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="austria_2026_race_pointmap")
    ap.add_argument("--lap", type=int, default=22)
    ap.add_argument("--out", default="lap_across_the_road.png")
    ap.add_argument("--first", default="VER")
    ap.add_argument("--second", default="HAM")
    ap.add_argument("--title", default=None)
    a = ap.parse_args()

    folder = DATASET / a.dataset
    cars, pit = lap_rows(folder, a.lap)
    every = len([q for q in folder.glob("*.csv.xz") if q.name.split(".")[0].isalpha() and not q.name.startswith("start")])
    total = sum(len(v) for v in cars.values())
    dropped = sum(1 for v in cars.values() for r in v if r["basis"] != "measured")

    # the lap is drawn in two halves, one above the other, so that it reads on a phone without zooming
    xs = np.array([num(r, "s_m") for rows in cars.values() for r in rows])
    lap_m = float(np.nanmax(xs))
    split = round(lap_m / 2, -1)

    fig, axes = plt.subplots(2, 1, figsize=(11.5, 8.8), dpi=170, sharey=True)
    fig.patch.set_facecolor(PAPER)
    for ax, (x0, x1), name in zip(axes, ((0, split), (split, lap_m + 20)),
                                   ("the lap from %s to %s m, and it goes on in the panel below",
                                    "the lap from %s to %s m")):
        ax.set_facecolor(PAPER)
        ax.set_xlim(x0, x1)
        ax.set_title(name % ("{:,.0f}".format(x0), "{:,.0f}".format(x1)),
                     fontsize=11.5, color=FAINT, loc="left", pad=6)
        ax.grid(axis="y", color="#ece8e0", lw=0.7, zorder=0)
        ax.tick_params(labelsize=11, colors="#3f3b34")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#a8a296")

    def panel(x):
        return axes[0] if x < split else axes[1]

    s_edge, left, right = edges(cars)
    top = float(np.nanmax(left)) + 1.1 if len(left) else 8.0
    for ax in axes:
        if len(s_edge):
            ax.fill_between(s_edge, right, left, color="#e9e5dc", zorder=0, linewidth=0)
            for y in (left, right):
                ax.plot(s_edge, y, color="#a8a296", lw=1.3, zorder=1, clip_on=True)

    for code, rows in sorted(cars.items()):
        s = np.array([num(r, "s_m") for r in rows])
        o = np.array([num(r, "lateral_offset_m") for r in rows])
        m = np.array([r["basis"] == "measured" for r in rows]) & np.isfinite(o)
        hot = code in HIGHLIGHT
        for ax in axes:
            ax.plot(s[m], o[m], lw=2.7 if hot else 0.85, color=HIGHLIGHT.get(code, GREY),
                    alpha=1.0 if hot else 0.62, zorder=5 if hot else 2, solid_capstyle="round")

    # the two cars are named where the lines leave the bottom panel; if they leave close together the names
    # are pushed apart so that neither sits on the other
    ends = []
    for code in (a.first, a.second):
        rows = cars.get(code)
        if not rows:
            continue
        s = np.array([num(r, "s_m") for r in rows])
        o = np.array([num(r, "lateral_offset_m") for r in rows])
        m = np.array([r["basis"] == "measured" for r in rows]) & np.isfinite(o) & (s > split)
        if m.any():
            k = int(np.nanargmax(np.where(m, s, np.nan)))
            ends.append((o[k], s[k], code))
    for i, (o_, s_, code) in enumerate(sorted(ends)):
        push = 0 if len(ends) < 2 else (-13 if i == 0 else 13)
        axes[1].annotate(code, (s_, o_), xytext=(10, push), textcoords="offset points", ha="left", va="center",
                         fontsize=14, fontweight="bold", color=HIGHLIGHT[code], zorder=7,
                         bbox=dict(boxstyle="round,pad=0.15", fc=PAPER, ec="none", alpha=0.85))

    # where the two changed order, as light bands with a name at the top
    changes = order_changes(cars[a.first], cars[a.second]) if a.first in cars and a.second in cars else []
    for t, s_, who in changes:
        ax = panel(s_)
        ax.axvspan(s_ - 26, s_ + 26, color="#8a857b", alpha=0.18, zorder=3, linewidth=0)
        name = a.first if who == "a" else a.second
        ax.text(s_, top, "%s ahead" % name, ha="center", va="top", fontsize=10.5, fontweight="bold",
                color=HIGHLIGHT.get(name, "#3f3b34"), zorder=8)

    # whoever went off the road is shown, and said so
    offroad = [(code, num(r, "s_m"), num(r, "lateral_offset_m"))
               for code, rows in cars.items() for r in rows
               if r.get("regime") == "off_track" and np.isfinite(num(r, "lateral_offset_m"))]
    hi_off = 0.0
    if offroad:
        code, s_, o_ = max(offroad, key=lambda q: abs(q[2]))
        hi_off = abs(o_)
        ax = panel(s_)
        ax.plot([s_], [o_], marker="o", ms=4.5, color="#3f3b34", zorder=8)
        ax.annotate("%s off the road" % code, (s_, o_), xytext=(24, 4), textcoords="offset points",
                    ha="left", va="bottom", fontsize=11, color="#3f3b34", zorder=8,
                    arrowprops=dict(arrowstyle="-", color="#3f3b34", lw=1.1))

    lo = min(float(np.nanmin(right)) - 1.5 if len(right) else -11.0,
             float(np.nanmin([num(r, "lateral_offset_m") for rs in cars.values() for r in rs
                              if r["basis"] == "measured" and r["lateral_offset_m"]])) - 1.0)
    axes[0].set_ylim(lo, max(top + 1.6, hi_off + 3.2))
    axes[1].set_xlim(split, lap_m + 150)
    axes[1].set_xlabel("metres around the lap", fontsize=12.5, color=INK)
    axes[0].set_ylabel("metres from the reference line\n(+ left, − right)", fontsize=12.5, color=INK)

    handles = [Patch(facecolor="#e9e5dc", edgecolor="#a8a296", label="the road, between its white lines"),
               Line2D([], [], color=GREY, lw=1.0, label="the other %d cars" % (len(cars) - 2)),
               Line2D([], [], color=HIGHLIGHT.get(a.first, "#333"), lw=2.7, label=a.first),
               Line2D([], [], color=HIGHLIGHT.get(a.second, "#333"), lw=2.7, label=a.second)]
    if changes:
        handles.append(Patch(facecolor="#8a857b", alpha=0.3, label="where the two changed order"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.108), ncol=3, frameon=False,
               fontsize=10.5, labelcolor="#3f3b34", handlelength=1.6, columnspacing=1.8)

    title = a.title or "Where every car was across the road: Austrian Grand Prix 2026, lap %d" % a.lap
    fig.text(0.008, 0.985, title, fontsize=18, fontweight="bold", color=INK, va="top")
    fig.text(0.008, 0.945,
             "Measured from each car's own onboard video, ten samples a second. The reference line is the line the\n"
             "timing data follows: one car's racing line, not the middle of the road.",
             fontsize=10.5, color=FAINT, linespacing=1.45, va="top")
    fig.text(0.008, 0.055,
             "%d cars still running of %d, %s rows of the lap. Left out: %s rows not measured, and %s rows in the pit lane, which is\n"
             "another road with offsets of its own. Method error 0.2–0.3 m. Data and code: github.com/geckods/ghostgrid, CC BY-NC-SA 4.0"
             % (len(cars), every, "{:,}".format(total - dropped), dropped, "{:,}".format(pit)),
             fontsize=10.2, color="#7a756a", linespacing=1.5, va="top")

    fig.tight_layout(rect=(0.005, 0.165, 1, 0.905))
    fig.savefig(a.out, facecolor=fig.get_facecolor())
    print("wrote", a.out, "| cars", len(cars), "| rows", total, "| order changes", len(changes), "| split at", split)


if __name__ == "__main__":
    main()
