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



def circuit(out, dataset, lap, line_path, first, second, title=None):
    """The same lap drawn on the circuit's own shape, if the reference line's xy is at hand.

    The line is the one the tables' `s_m` runs along (`out/<session>/centerline.json` of the data pack), so
    `lateral_offset_m` is a straight sideways step from it. Dark ground, because this version is for looking at.
    """
    import json

    xy = np.array(json.loads(Path(line_path).read_text())["xy"], float)
    seg = np.roll(xy, -1, axis=0) - xy
    seg_len = np.hypot(*seg.T)
    arc = np.r_[0, np.cumsum(seg_len)]
    lap_m = float(arc[-1])
    tangent = np.vstack([seg[:, 0] / seg_len, seg[:, 1] / seg_len]).T
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]  # to the left of travel

    def at(s, off=0.0):
        s = np.mod(np.asarray(s, float), lap_m)
        x = np.interp(s, arc[:-1], xy[:, 0])
        y = np.interp(s, arc[:-1], xy[:, 1])
        nx = np.interp(s, arc[:-1], normal[:, 0])
        ny = np.interp(s, arc[:-1], normal[:, 1])
        return np.c_[x + nx * off, y + ny * off]

    folder = DATASET / dataset
    cars, pit = lap_rows(folder, lap)
    s_edge, left, right = edges(cars)

    BG, ROAD, EDGE, INK2, GREY2 = "#11151c", "#242c38", "#3d4a5c", "#f2f2ee", "#7d8798"
    HOT = {first: "#4da3ff", second: "#ff6b35"}

    fig, ax = plt.subplots(figsize=(9.4, 9.4), dpi=170)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")

    if len(s_edge):
        e = at(s_edge, left)
        f = at(s_edge, right)
        ax.fill(np.r_[e[:, 0], f[::-1, 0]], np.r_[e[:, 1], f[::-1, 1]], color=ROAD, zorder=0, linewidth=0)
        for g in (e, f):
            ax.plot(g[:, 0], g[:, 1], color=EDGE, lw=1.1, zorder=1)

    for code, rows in sorted(cars.items()):
        s = np.array([num(r, "s_m") for r in rows])
        o = np.array([num(r, "lateral_offset_m") for r in rows])
        m = np.array([r["basis"] == "measured" for r in rows]) & np.isfinite(o)
        if not m.any():
            continue
        p_ = at(s[m], o[m])
        hot = code in HOT
        ax.plot(p_[:, 0], p_[:, 1], lw=2.4 if hot else 0.8, color=HOT.get(code, GREY2),
                alpha=1.0 if hot else 0.5, zorder=5 if hot else 2, solid_capstyle="round")

    changes = order_changes(cars[first], cars[second]) if first in cars and second in cars else []
    for t_, s_, who in changes:
        q = at(np.array([s_]), np.array([0.0]))[0]
        name = first if who == "a" else second
        ax.plot([q[0]], [q[1]], marker="o", ms=9, color=HOT.get(name, INK2), mec=BG, mew=1.6, zorder=8)
        ax.annotate(name, q, xytext=(9, 6), textcoords="offset points", fontsize=11, fontweight="bold",
                    color=HOT.get(name, INK2), zorder=9)

    ax.autoscale_view()
    fig.text(0.015, 0.972, title or "One lap of the Austrian Grand Prix 2026, every car's line, on the circuit",
             fontsize=15.5, fontweight="bold", color=INK2, va="top")
    fig.text(0.015, 0.936,
             "Each line is one car's sideways place, measured from its own onboard video, ten times a second.\n"
             "The dots are where %s and %s changed order; the band is the road between its white lines." % (first, second),
             fontsize=9.6, color=GREY2, va="top", linespacing=1.45)
    fig.text(0.015, 0.028,
             "Lap %d, %d cars. Pit lane rows left out. Method error 0.2-0.3 m. "
             "github.com/geckods/ghostgrid, CC BY-NC-SA 4.0" % (lap, len(cars)), fontsize=9, color="#5d6675")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.9))
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("wrote", out, "| circuit length %.0f m" % lap_m, "| cars", len(cars), "| order changes", len(changes))



def heat(out, dataset, line_path, title=None, first="VER", second="HAM"):
    """The whole race as one picture: how often a car was at each place across the road, every car and lap.

    Where the field drives, the road glows; where only the outside of a corner goes, it stays dark. Nothing is
    interpolated between samples: each cell counts the samples that fall in it.
    """
    import json

    xy = np.array(json.loads(Path(line_path).read_text())["xy"], float)
    seg = np.roll(xy, -1, axis=0) - xy
    seg_len = np.hypot(*seg.T)
    arc = np.r_[0, np.cumsum(seg_len)]
    lap_m = float(arc[-1])
    tangent = np.vstack([seg[:, 0] / seg_len, seg[:, 1] / seg_len]).T
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]

    def _x(s, off=0.0):
        s = np.mod(np.asarray(s, float), lap_m)
        return np.interp(s, arc[:-1], xy[:, 0]) + np.interp(s, arc[:-1], normal[:, 0]) * off

    def _y(s, off=0.0):
        s = np.mod(np.asarray(s, float), lap_m)
        return np.interp(s, arc[:-1], xy[:, 1]) + np.interp(s, arc[:-1], normal[:, 1]) * off

    def at(s, off=0.0):
        return np.c_[_x(s, off), _y(s, off)]

    folder = DATASET / dataset
    S, L = [], []
    for f in sorted(folder.glob("*.csv.xz")):
        code = f.name.split(".")[0]
        if code == "start" or not code.isalpha():
            continue
        for r in read(folder, code):
            if r["basis"] != "measured":
                continue
            if (r.get("route") or "track") != "track":
                continue
            o = num(r, "lateral_offset_m")
            if np.isfinite(o):
                S.append(num(r, "s_m"))
                L.append(o)
    S, L = np.array(S), np.array(L)

    ds, dl = 4.0, 0.3
    sb = np.arange(0, lap_m + ds, ds)
    lb = np.arange(L.min() - dl, L.max() + dl, dl)
    H, _, _ = np.histogram2d(S, L, bins=(sb, lb))
    sc, lc = 0.5 * (sb[:-1] + sb[1:]), 0.5 * (lb[:-1] + lb[1:])
    SS, LL = np.meshgrid(sc, lc, indexing="ij")
    X, Y = _x(SS, LL), _y(SS, LL)

    BG, INK2, GREY2 = "#0d1016", "#f4f4f0", "#7d8798"
    fig, ax = plt.subplots(figsize=(9.6, 9.6), dpi=170)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_aspect("equal")
    ax.axis("off")

    nz = H[H > 0]
    top = float(np.percentile(nz, 99.0)) if len(nz) else 1.0
    s_edge, left, right = edges(lap_rows(folder, 22)[0])
    if len(s_edge):
        e, f = at(s_edge, left), at(s_edge, right)
        ax.fill(np.r_[e[:, 0], f[::-1, 0]], np.r_[e[:, 1], f[::-1, 1]], color="#1b2330", zorder=0, linewidth=0)
    mesh = ax.pcolormesh(X, Y, H, cmap="magma", norm=matplotlib.colors.PowerNorm(0.32, vmin=1.0, vmax=top),
                         shading="nearest", linewidth=0, rasterized=True, zorder=2)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.021, pad=0.01, extend="both")
    cb.set_label("samples at that place, in 4 m of road and 0.3 m across it", fontsize=8.5, color=GREY2)
    cb.ax.tick_params(labelsize=8, colors=GREY2)
    cb.outline.set_visible(False)

    if len(s_edge):
        for y in (left, right):
            g = at(s_edge, y)
            ax.plot(g[:, 0], g[:, 1], color="#cfd6e2", lw=0.8, alpha=0.55, zorder=4)

    ax.autoscale_view()
    fig.text(0.015, 0.972, title or "Where the field drives: the Austrian Grand Prix 2026, every car, every lap",
             fontsize=15.5, fontweight="bold", color=INK2, va="top")
    fig.text(0.015, 0.938,
             "%s samples, ten a second, from each car's own onboard video: how often a car was at each place across the road.\n"
             "The pale lines are the road's two white lines." % "{:,}".format(len(S)),
             fontsize=9.6, color=GREY2, va="top", linespacing=1.45)
    fig.text(0.015, 0.028,
             "Measured rows only, pit lane left out. Method error 0.2-0.3 m. github.com/geckods/ghostgrid, CC BY-NC-SA 4.0",
             fontsize=9, color="#5d6675")
    fig.tight_layout(rect=(0.0, 0.05, 1.0, 0.9))
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("wrote", out, "| samples", len(S), "| cells", H.shape, "| max count", int(H.max()))



def corner(out, dataset, apex, window=130.0, title=None):
    """One corner through the whole race, twice over: every driver's lines through it, and how the field's
    line at the apex moved from the first lap to the last.

    Top: every lap of every car as a thin line in that car's colour, and over them each car's middle line,
    named where it leaves the corner. Bottom: where each car was at the apex, lap by lap.
    """
    folder = DATASET / dataset
    lo, hi = apex - window, apex + window
    rows = {}
    for f in sorted(folder.glob("*.csv.xz")):
        code = f.name.split(".")[0]
        if code == "start" or not code.isalpha():
            continue
        keep = [r for r in read(folder, code)
                if r["basis"] == "measured" and (r.get("route") or "track") == "track"
                and lo <= num(r, "s_m") <= hi and np.isfinite(num(r, "lateral_offset_m"))]
        if keep:
            rows[code] = keep

    BG, INK2, GREY2, ROAD = "#0d1016", "#f4f4f0", "#7d8798", "#1b2330"
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(10.6, 8.8), dpi=170, gridspec_kw=dict(height_ratios=[2.6, 1]))
    fig.patch.set_facecolor(BG)
    for a in (ax, bx):
        a.set_facecolor(BG)
        a.tick_params(labelsize=10, colors=GREY2)
        a.grid(axis="y", color="#1a212c", lw=0.7, zorder=0)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color("#37414f")

    s_edge, left, right = edges(rows)
    if len(s_edge):
        ax.fill_between(s_edge, right, left, color=ROAD, zorder=0, linewidth=0)
        for y in (left, right):
            ax.plot(s_edge, y, color="#cfd6e2", lw=1.0, alpha=0.75, zorder=1)

    codes = sorted(rows)
    palette = [plt.get_cmap("tab20")(i / 20) for i in range(20)] + [plt.get_cmap("tab20b")(0.05), plt.get_cmap("tab20b")(0.55)]
    colour = {c: palette[i % len(palette)] for i, c in enumerate(codes)}

    ends = []
    grid = np.arange(lo, hi + 1, 10.0)
    for code in codes:
        by_lap = defaultdict(list)
        for r in rows[code]:
            by_lap[int(r["lap"])].append(r)
        for lap, rr in by_lap.items():
            s = np.array([num(r, "s_m") for r in rr])
            o = np.array([num(r, "lateral_offset_m") for r in rr])
            k = np.argsort(s)
            ax.plot(s[k], o[k], lw=0.6, color=colour[code], alpha=0.16, zorder=2)
        # the car's middle line through the corner, from 10 m bins
        allr = rows[code]
        s = np.array([num(r, "s_m") for r in allr])
        o = np.array([num(r, "lateral_offset_m") for r in allr])
        mid = np.array([np.median(o[(s >= g - 5) & (s < g + 5)]) if np.any((s >= g - 5) & (s < g + 5)) else np.nan for g in grid])
        ok = np.isfinite(mid)
        if ok.sum() > 3:
            ax.plot(grid[ok], mid[ok], lw=2.3, color=colour[code], alpha=1.0, zorder=5)
            ends.append([grid[ok][-1], mid[ok][-1], code])

    # names where the lines leave, pushed apart so that none sits on another
    ends.sort(key=lambda e: e[1])
    if ends:
        step = 1.05
        ys = [e[1] for e in ends]
        for i in range(1, len(ys)):
            if ys[i] - ys[i - 1] < step:
                ys[i] = ys[i - 1] + step
        shift = np.mean([e[1] for e in ends]) - np.mean(ys)
        for (x, _, code), y in zip(ends, ys):
            ax.annotate(code, (x, y), xytext=(8, 0), textcoords="offset points", fontsize=8.6, va="center",
                        color=colour[code], fontweight="bold", zorder=6, annotation_clip=False)

    ax.axvline(apex, color="#cfd6e2", lw=0.8, ls=(0, (3, 4)), zorder=3)
    ax.set_xlim(lo, hi)
    # the panel is drawn to the width of the road; laps that ran right off it are counted, not hidden
    if len(s_edge):
        ylo, yhi = float(np.nanmin(right)) - 1.6, float(np.nanmax(left)) + 1.6
        ax.set_ylim(ylo, yhi)
        outside = sum(1 for code in codes for lap in {int(r["lap"]) for r in rows[code]}
                      if max(num(r, "lateral_offset_m") for r in rows[code] if int(r["lap"]) == lap) > yhi
                      or min(num(r, "lateral_offset_m") for r in rows[code] if int(r["lap"]) == lap) < ylo)
    else:
        outside = 0
    ax.set_xlabel("metres around the lap", fontsize=11, color=INK2)
    ax.set_ylabel("metres from the reference line\n(+ left, − right)", fontsize=11, color=INK2)

    per_lap = defaultdict(list)
    for code, rs in rows.items():
        best = {}
        for r in rs:
            s = num(r, "s_m")
            lap = int(r["lap"])
            if lap not in best or abs(s - apex) < abs(num(best[lap], "s_m") - apex):
                best[lap] = r
        for lap, r in best.items():
            per_lap[lap].append(num(r, "lateral_offset_m"))
    lx = sorted(per_lap)
    mid = np.array([np.median(per_lap[l]) for l in lx])
    low = np.array([np.percentile(per_lap[l], 10) for l in lx])
    high = np.array([np.percentile(per_lap[l], 90) for l in lx])
    for l in lx:
        bx.plot([l] * len(per_lap[l]), per_lap[l], ".", ms=2.6, color="#5b6675", alpha=0.55, zorder=2)
    bx.fill_between(lx, low, high, color="#243040", zorder=1, linewidth=0)
    bx.plot(lx, mid, color="#ff9e3d", lw=1.8, zorder=4)
    bx.set_xlim(min(lx) - 1, max(lx) + 1)
    bx.set_xlabel("lap", fontsize=11, color=INK2)
    bx.set_ylabel("at the apex, m", fontsize=11, color=INK2)

    n_lines = sum(len({int(r["lap"]) for r in rs}) for rs in rows.values())
    fig.text(0.012, 0.978, title or "One corner, every lap: Austria 2026, the turn whose apex is at %s m" % "{:,}".format(int(apex)),
             fontsize=15, fontweight="bold", color=INK2, va="top")
    fig.text(0.012, 0.948,
             "Each thin line is one car on one lap (%s of them, %d cars, laps %d to %d) in that car's colour; the bold line is that car's\n"
             "middle line. The band behind is the road between its white lines. Below: where every car was at the apex, lap by lap -\n"
             "the orange line is the field's median and the shaded band the middle 80 %% of it.\n"
             "%d of those laps ran right off the top or bottom of the panel; the axis is the width of the road."
             % ("{:,}".format(n_lines), len(codes), min(lx), max(lx), outside),
             fontsize=9.3, color=GREY2, va="top", linespacing=1.45)
    fig.text(0.012, 0.018,
             "Measured rows only, pit lane left out. Method error 0.2-0.3 m. github.com/geckods/ghostgrid, CC BY-NC-SA 4.0",
             fontsize=9, color="#5d6675")
    fig.tight_layout(rect=(0.0, 0.04, 0.97, 0.875))
    fig.savefig(out, facecolor=fig.get_facecolor())
    print("wrote", out, "| lines", n_lines, "| cars", len(codes), "| laps", min(lx), "-", max(lx),
          "| apex median %.2f m, drift %.2f m" % (float(np.median(mid)), float(mid[-5:].mean() - mid[:5].mean())))



def motion(out, dataset, line_path, lap, first, second, fps=20, trail_s=1.6, t_from=None, t_to=None, dpi=110, title=None):
    """One lap in motion: the field on the circuit above, and their places across the road below.

    Reads the same tables: for every car, `t_s`, `s_m` and `lateral_offset_m`, drawn at ten samples a second
    and played at `fps` pictures a second, so the pictures between samples are straight lines between them.
    """
    import json
    from matplotlib.animation import FFMpegWriter

    xy = np.array(json.loads(Path(line_path).read_text())["xy"], float)
    seg = np.roll(xy, -1, axis=0) - xy
    seg_len = np.hypot(*seg.T)
    arc = np.r_[0, np.cumsum(seg_len)]
    lap_m = float(arc[-1])
    tangent = np.vstack([seg[:, 0] / seg_len, seg[:, 1] / seg_len]).T
    normal = np.c_[-tangent[:, 1], tangent[:, 0]]

    def at(s, off=0.0):
        s = np.mod(np.asarray(s, float), lap_m)
        return np.c_[np.interp(s, arc[:-1], xy[:, 0]) + np.interp(s, arc[:-1], normal[:, 0]) * off,
                     np.interp(s, arc[:-1], xy[:, 1]) + np.interp(s, arc[:-1], normal[:, 1]) * off]

    folder = DATASET / dataset
    cars, pit = lap_rows(folder, lap)
    s_edge, left, right = edges(cars)

    track = {}
    for code, rows in cars.items():
        rows = sorted(rows, key=lambda r: num(r, "t_s"))
        tt = np.array([num(r, "t_s") for r in rows])
        ss = np.array([num(r, "s_m") for r in rows])
        oo = np.array([num(r, "lateral_offset_m") for r in rows])
        ok = np.isfinite(tt) & np.isfinite(ss) & np.isfinite(oo)
        if ok.sum() > 5:
            track[code] = (tt[ok], ss[ok], oo[ok])

    t0 = t_from if t_from is not None else min(v[0][0] for v in track.values())
    t1 = t_to if t_to is not None else max(v[0][-1] for v in track.values())
    n = int(round((t1 - t0) * fps))

    BG, INK2, GREY2, ROAD = "#0d1016", "#f4f4f0", "#7d8798", "#1b2330"
    HOT = {first: "#58a6ff", second: "#ff7a3d"}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(9.6, 9.2), dpi=dpi, gridspec_kw=dict(height_ratios=[1.55, 1]))
    fig.patch.set_facecolor(BG)
    for a in (ax, bx):
        a.set_facecolor(BG)
        a.tick_params(labelsize=9, colors=GREY2)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            a.spines[side].set_color("#37414f")

    ax.set_aspect("equal")
    ax.axis("off")
    if len(s_edge):
        e, f = at(s_edge, left), at(s_edge, right)
        ax.fill(np.r_[e[:, 0], f[::-1, 0]], np.r_[e[:, 1], f[::-1, 1]], color=ROAD, zorder=0, linewidth=0)
        for g in (e, f):
            ax.plot(g[:, 0], g[:, 1], color="#cfd6e2", lw=0.9, alpha=0.7, zorder=1)
    # the start and finish line, so the circuit can be read
    if len(s_edge):
        g = at(np.array([0.0, 0.0]), np.array([float(np.nanmax(left)), float(np.nanmin(right))]))
        ax.plot(g[:, 0], g[:, 1], color="#f4f4f0", lw=1.4, alpha=0.85, zorder=4)
    pad = 90.0
    ax.set_xlim(xy[:, 0].min() - pad, xy[:, 0].max() + pad)
    ax.set_ylim(xy[:, 1].min() - pad, xy[:, 1].max() + pad)

    if len(s_edge):
        bx.fill_between(s_edge, right, left, color=ROAD, zorder=0, linewidth=0)
        for y in (left, right):
            bx.plot(s_edge, y, color="#cfd6e2", lw=0.9, alpha=0.7, zorder=1)
    bx.set_xlim(0, lap_m)
    bx.set_ylim(float(np.nanmin(right)) - 1.6, float(np.nanmax(left)) + 1.6)
    bx.set_xlabel("metres around the lap", fontsize=10.5, color=INK2)
    bx.set_ylabel("metres from the\nreference line", fontsize=10.5, color=INK2)
    bx.grid(axis="y", color="#1a212c", lw=0.7, zorder=0)

    # a close view of the two cars, since at the scale of the whole circuit a metre is a third of a pixel
    ins = ax.inset_axes([0.665, 0.585, 0.315, 0.375])
    ins.set_facecolor(BG)
    ins.set_xticks([])
    ins.set_yticks([])
    ins.set_aspect("equal")
    for sp in ins.spines.values():
        sp.set_color("#37414f")
    if len(s_edge):
        e, f = at(s_edge, left), at(s_edge, right)
        ins.fill(np.r_[e[:, 0], f[::-1, 0]], np.r_[e[:, 1], f[::-1, 1]], color=ROAD, zorder=0, linewidth=0)
        for g in (e, f):
            ins.plot(g[:, 0], g[:, 1], color="#cfd6e2", lw=0.9, alpha=0.7, zorder=1)
    ins.text(0.03, 0.95, "close on the two cars", transform=ins.transAxes, fontsize=9, color=GREY2, va="top")

    trails = {}
    dots = {}
    inner = {}
    names = {}
    key = []
    for code in track:
        hot = code in HOT
        colour = HOT.get(code, "#5f6b7d")
        (lt,) = ax.plot([], [], lw=1.9 if hot else 0.9, color=colour, alpha=0.95 if hot else 0.5,
                        zorder=6 if hot else 3, solid_capstyle="round")
        (dt,) = ax.plot([], [], marker="o", ms=9.5 if hot else 5.2, color=colour, mec=BG,
                        mew=1.2 if hot else 0.6, zorder=7 if hot else 4)
        (lb,) = bx.plot([], [], lw=1.9 if hot else 0.9, color=colour, alpha=0.95 if hot else 0.5,
                        zorder=6 if hot else 3)
        (db,) = bx.plot([], [], marker="o", ms=9.5 if hot else 5.2, color=colour, mec=BG,
                        mew=1.2 if hot else 0.6, zorder=7 if hot else 4)
        trails[code] = (lt, lb)
        dots[code] = (dt, db)
        if hot:
            (it,) = ins.plot([], [], lw=2.0, color=colour, alpha=0.95, zorder=5, solid_capstyle="round")
            (idot,) = ins.plot([], [], marker="o", ms=9.0, color=colour, mec=BG, mew=1.2, zorder=7)
            inner[code] = (it, idot)
        if hot:  # named in the key at the top, not beside a dot that another dot is sitting on
            key.append((code, colour))

    fig.text(0.012, 0.982, title or ("Lap %d of the Austrian Grand Prix 2026, in motion" % lap),
             fontsize=13.5, fontweight="bold", color=INK2, va="top")
    for i, (code, colour) in enumerate(key):
        fig.text(0.012 + i * 0.075, 0.943, code, fontsize=11.5, fontweight="bold", color=colour, va="top")
    fig.text(0.012, 0.912,
             "Above: the field on the circuit. Below: the same moment, each car's place across the road against metres round the lap.\n"
             "Ten samples a second, from each car's own onboard video, nothing smoothed; method error 0.2-0.3 m.",
             fontsize=9.2, color=GREY2, va="top", linespacing=1.45)
    gap = fig.text(0.985, 0.943, "", fontsize=10.5, color=INK2, ha="right", va="top", fontweight="bold")

    # ffmpeg writes to a pipe here, so no faststart while writing (it needs to seek); the picture is padded to
    # even width and height, which h264 with 4:2:0 wants. faststart is applied after, on the finished file.
    writer = FFMpegWriter(fps=fps, codec="libx264", bitrate=-1,
                          extra_args=["-crf", "24", "-preset", "slow", "-pix_fmt", "yuv420p",
                                      "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"])
    with writer.saving(fig, out, dpi):
        for i in range(n):
            t = t0 + i / fps
            lo_t = t - trail_s
            for code, (tt, ss, oo) in track.items():
                m = (tt <= t) & (tt >= lo_t)
                if not m.any():
                    for o in (*trails[code], *dots[code]):
                        o.set_data([], [])
                    continue
                if tt[0] > t or tt[-1] < t:
                    for o in (*trails[code], *dots[code]):
                        o.set_data([], [])
                    continue
                s_now = float(np.interp(t, tt, ss))
                o_now = float(np.interp(t, tt, oo))
                p_ = at(ss[m], oo[m])
                q_ = at(np.array([s_now]), np.array([o_now]))[0]
                trails[code][0].set_data(np.r_[p_[:, 0], q_[0]], np.r_[p_[:, 1], q_[1]])
                dots[code][0].set_data([q_[0]], [q_[1]])
                trails[code][1].set_data(np.r_[ss[m], s_now], np.r_[oo[m], o_now])
                dots[code][1].set_data([s_now], [o_now])
                if code in inner:
                    inner[code][0].set_data(np.r_[p_[:, 0], q_[0]], np.r_[p_[:, 1], q_[1]])
                    inner[code][1].set_data([q_[0]], [q_[1]])

            if first in track:
                ta_, sa_, oa_ = track[first]
                if ta_[0] <= t <= ta_[-1]:
                    c = at(np.array([float(np.interp(t, ta_, sa_))]),
                           np.array([float(np.interp(t, ta_, oa_))]))[0]
                    ins.set_xlim(c[0] - 50, c[0] + 50)
                    ins.set_ylim(c[1] - 40, c[1] + 40)
            stamp = "%.1f s into lap %d" % (t - t0, lap)
            gap.set_text(stamp)
            if first in track and second in track:
                ta, sa, oa = track[first]
                tb, sb, ob = track[second]
                if ta[0] <= t <= ta[-1] and tb[0] <= t <= tb[-1]:
                    da = float(np.interp(t, ta, sa))
                    db_ = float(np.interp(t, tb, sb))
                    oa_ = float(np.interp(t, ta, oa))
                    ob_ = float(np.interp(t, tb, ob))
                    gap.set_text("%s   |   %s %s by %.1f m, %.1f m apart across the road"
                                 % (stamp, first if da > db_ else second, "ahead", abs(da - db_), abs(oa_ - ob_)))
            writer.grab_frame()
    import subprocess
    tmp = str(out) + ".tmp.mp4"
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(out), "-c", "copy",
                    "-movflags", "+faststart", tmp], check=True)
    Path(tmp).replace(out)
    print("wrote", out, "| frames", n, "| cars", len(track), "| %.1f s" % (t1 - t0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="austria_2026_race_pointmap")
    ap.add_argument("--lap", type=int, default=22)
    ap.add_argument("--out", default="lap_across_the_road.png")
    ap.add_argument("--first", default="VER")
    ap.add_argument("--second", default="HAM")
    ap.add_argument("--title", default=None)
    ap.add_argument("--shape", choices=("strip", "circuit", "heat", "corner", "motion"), default="strip")
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--t-from", type=float, default=None)
    ap.add_argument("--t-to", type=float, default=None)
    ap.add_argument("--apex", type=float, default=1158.0, help="metres round the lap of the corner's apex")
    ap.add_argument("--window", type=float, default=130.0)
    ap.add_argument("--line", default=None, help="centerline.json of the session, for --shape circuit")
    a = ap.parse_args()
    if a.shape == "circuit":
        return circuit(a.out, a.dataset, a.lap, a.line, a.first, a.second, a.title)
    if a.shape == "heat":
        return heat(a.out, a.dataset, a.line, a.title, a.first, a.second)
    if a.shape == "corner":
        return corner(a.out, a.dataset, a.apex, a.window, a.title)
    if a.shape == "motion":
        return motion(a.out, a.dataset, a.line, a.lap, a.first, a.second, fps=a.fps,
                      t_from=a.t_from, t_to=a.t_to, title=a.title)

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
