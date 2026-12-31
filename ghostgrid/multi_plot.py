"""One picture: how well another car's camera agrees, and what it fills in at T1."""
import csv

import matplotlib
import numpy as np

from . import cross
from .session import output_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
SURFACE, INK, SOFT, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
RING = dict(markeredgecolor=SURFACE, markeredgewidth=1)


def panel(ax, title):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, lw=.8)
    ax.set_axisbelow(True)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=SOFT, length=0)
    ax.set_title(title, loc="left", color=INK, fontsize=11.5, fontweight="bold", pad=10)


def run(key, log=print):
    seen = [r for r in cross.compare(key, log=lambda *_: None, tag="_dense") if "diff" in r and "?" not in r["seen"]]
    rows = [r for r in csv.DictReader((output_dir(key) / "onboard" / "NOR_lap1_multi.csv").open()) if 4.8 <= float(r["t_s"]) <= 10.05]
    fig, (a, b) = plt.subplots(2, 1, figsize=(11, 9), facecolor=SURFACE, gridspec_kw=dict(hspace=.42))
    e = np.abs([r["diff"] for r in seen])
    panel(a, f"Another car's camera against the car's own camera: {len(e)} pictures, half within {np.median(e):.2f} m, worst {e.max():.2f} m")
    a.axhline(0, color=SOFT, lw=1)
    for cam, who, col, mark in (("NOR", "VER seen from NOR's car", BLUE, "o"), ("HAD", "NOR seen from HAD's car", ORANGE, "s")):
        q = [r for r in seen if r["camera"] == cam]
        a.plot([r["t"] for r in q], [r["diff"] for r in q], mark, color=col, ms=9, label=f"{who} (measured)", **RING)
    a.set_ylim(-1, 1)
    a.set_ylabel("difference in sideways position, m", color=SOFT)
    a.set_xlabel("time after the feed's lap-1 start, s", color=SOFT)
    a.legend(frameon=False, labelcolor=SOFT, loc="upper right", ncol=2)

    panel(b, "NOR through T1: HAD's camera fills the first hole; most of the second stays a model value")
    get = lambda f: np.array([[float(r["t_s"]), float(r["lateral_offset_m"]), float(r["sigma_m"] or 0)] for r in rows if f(r)]).reshape(-1, 3)  # noqa: E731
    other = lambda r: r["sources"].startswith("camera_of")  # noqa: E731
    for f, lab, sty in ((lambda r: r["lateral_basis"] == "measured" and not other(r), "own camera (measured)", dict(color=BLUE, marker="o")),
                        (lambda r: r["lateral_basis"] == "measured" and other(r), "HAD's camera (measured)", dict(color=ORANGE, marker="s")),
                        (lambda r: r["lateral_basis"] == "inferred" and not other(r), None, dict(color=BLUE, marker="o", hollow=True)),
                        (lambda r: r["lateral_basis"] == "inferred" and other(r), "hollow: between readings (inferred)", dict(color=ORANGE, marker="s", hollow=True)),
                        (lambda r: r["lateral_basis"] == "synthetic", "earlier model (synthetic)", dict(color=AQUA, marker="x"))):
        q, hollow = get(f), sty.pop("hollow", False)
        if not len(q):
            continue
        if sty["marker"] != "x":
            b.errorbar(q[:, 0], q[:, 1], q[:, 2], fmt="none", ecolor=sty["color"], elinewidth=1, alpha=.45)
        look = dict(markerfacecolor=SURFACE, markeredgecolor=sty["color"], markeredgewidth=1.6) if hollow else \
            dict(markeredgewidth=2) if sty["marker"] == "x" else RING
        b.plot(q[:, 0], q[:, 1], ls="none", ms=8, label=lab, **sty, **look)
    b.set_ylabel("metres left of the feed line", color=SOFT)
    b.set_xlabel("time after the feed's lap-1 start, s   (bars: 1 sigma)", color=SOFT)
    b.set_ylim(-3.6, 4.2)
    b.legend(frameon=False, labelcolor=SOFT, loc="upper left", ncol=2, columnspacing=1.2, handletextpad=.4)
    out = output_dir(key) / "render" / "multi_check.png"
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    log(f"-> {out}")
