"""Pictures of the measured sideways position: one chart of the lap, one to-scale video."""
import csv
import subprocess

import matplotlib
import numpy as np

from . import onboard_track as ot
from .onboard import W, pose_axes, project
from .onboard_check import load_frames
from .session import output_dir

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLUE, PALE, ORANGE, INK, MUTED, ROAD = "#257de0", "#84b9f3", "#f47230", "#191919", "#666666", "#efefef"
TURNS = ((225, "T1"), (640, "T2"), (1171, "T3"), (1985, "T4"), (2380, "T5"), (2640, "T6"), (2935, "T7"),
         (3100, "T8"), (3530, "T9"), (3750, "T10"))
CAR = (5.4, 1.9)


def read(key):
    rows = list(csv.DictReader(open(output_dir(key) / "onboard" / f"{ot.DRIVER}_lap1_merged.csv")))
    num = lambda k: np.array([float(r[k]) if r[k] else np.nan for r in rows])  # noqa: E731
    return dict(t=num("t_s"), s=num("dist_m"), d=num("lateral_offset_m"), sig=num("sigma_m"), old=num("previous_model_offset_m"),
                basis=np.array([r["lateral_basis"] for r in rows]), suspect=np.array([r["suspect"] == "1" for r in rows]))


def only(mask, v):
    return np.where(mask, v, np.nan)


def chart(key, clip):
    a = read(key)
    fig, axes = plt.subplots(3, 1, figsize=(15, 11.5), facecolor="white")
    spans = ((-130, 1450), (1400, 2900), (2850, 4300))
    for ax, (lo, hi) in zip(axes, spans):
        s = np.arange(lo, hi, 1.0)
        left, right = clip.map.at(1, s, 0), clip.map.at(-1, s, 0)
        ax.fill_between(s, right, left, color=ROAD, lw=0, zorder=0)
        for e in (left, right):
            ax.plot(s, e, color="#b0b0b0", lw=1, zorder=1)
        m = a["basis"] == "measured"
        ax.fill_between(a["s"], only(m, a["d"] - 2 * a["sig"]), only(m, a["d"] + 2 * a["sig"]), color=PALE, alpha=.45, lw=0, zorder=2)
        ax.plot(a["s"], a["old"], color=ORANGE, lw=2, zorder=3)
        ax.plot(a["s"], only(m, a["d"]), color=BLUE, lw=2, zorder=4)
        ax.plot(a["s"], only(m & a["suspect"], a["d"]), color="white", lw=.9, zorder=5)
        fill = only(a["basis"] == "inferred", a["d"])
        ax.plot(a["s"], fill, color=BLUE, lw=0, marker=".", ms=4, zorder=4)
        for i in np.flatnonzero((a["basis"] == "synthetic") & (a["s"] > lo) & (a["s"] < hi)):
            ax.axvspan(a["s"][i] - 3, a["s"][i] + 3, ymin=0, ymax=.03, color=MUTED, lw=0)
        for at, name in TURNS:
            if lo < at < hi:
                ax.text(at, 14.6, name, ha="center", va="bottom", color=MUTED, fontsize=10)
        ax.set_xlim(lo, hi)
        ax.set_ylim(-13, 14.5)
        ax.set_ylabel("m left of the feed line", color=MUTED)
        ax.tick_params(colors=MUTED, length=0)
        ax.grid(axis="y", color="#e4e4e4", lw=.7)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axes[-1].set_xlabel("distance along the lap, m (timeline s)", color=MUTED)
    handles = [plt.Line2D([], [], color=BLUE, lw=2, label="MEASURED from onboard video (band: ±2 sigma)"),
               plt.Line2D([], [], color=BLUE, lw=3, marker="", label="MEASURED but suspect (hollow line)"),
               plt.Line2D([], [], color=BLUE, lw=0, marker=".", label="INFERRED across a gap up to 1 s"),
               plt.Line2D([], [], color=ORANGE, lw=2, label="previous model (SYNTHETIC / feed line)"),
               plt.Line2D([], [], color=MUTED, lw=5, label="long gap: no measurement"),
               plt.Rectangle((0, 0), 1, 1, color=ROAD, label="road between white lines (game model)")]
    leg = axes[0].legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, 1.1), ncol=3, frameon=False, fontsize=10)
    for t in leg.get_texts():
        t.set_color(INK)
    leg.get_lines()[1].set_path_effects([matplotlib.patheffects.Stroke(linewidth=3.2, foreground=BLUE),
                                         matplotlib.patheffects.Stroke(linewidth=1.2, foreground="white")])
    fig.suptitle("Norris, lap 1, 2026 Austrian GP: position across the road, measured against the previous model", x=.06, ha="left",
                 color=INK, fontsize=15, y=.995)
    fig.tight_layout(rect=(0, 0, 1, .99))
    out = output_dir(key) / "render" / "onboard_lap1_measured.png"
    fig.savefig(out, dpi=100)
    plt.close(fig)
    return out


def video(key, clip, every=2):
    """Footage with the fitted edges on top; below, the road to scale with both cars."""
    from PIL import Image, ImageDraw, ImageFont
    a = read(key)
    fit = {r["frame"]: r for r in load_frames(key) if "x" in r}
    font = ImageFont.truetype(matplotlib.get_data_path() + "/fonts/ttf/DejaVuSans.ttf", 17)
    out = output_dir(key) / "render" / "onboard_lap1_MEASURED_vs_model.mp4"
    vw, vh, sh = 1212, 440, 270
    k = vw / W
    crop = int(vh / k)
    dec = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(ot.VIDEO), "-vsync", "passthrough", "-vf",
                            f"select='gte(n\\,{ot.FIRST})*not(mod(n-{ot.FIRST}\\,{every}))',crop={W}:{crop}:0:20,scale={vw}:{vh}",
                            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    enc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{vw}x{vh + sh}",
                            "-r", f"{89 / 3 / every:.4f}", "-i", "-", "-c:v", "libx264", "-crf", "23", "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", str(out)], stdin=subprocess.PIPE)
    ahead, scale = np.arange(-14, 47, 1.0), vw / 61
    ypix = lambda d: vh + sh / 2 + 22 - d * 9.4  # noqa: E731  (across-road scale, px per metre)
    count = 0
    for i in range(ot.FIRST, len(clip.pts), every):
        raw = dec.stdout.read(vw * vh * 3)
        if len(raw) < vw * vh * 3:
            break
        im = Image.new("RGB", (vw, vh + sh), "white")
        im.paste(Image.frombytes("RGB", (vw, vh), raw), (0, 0))
        dr = ImageDraw.Draw(im)
        s0, t = clip.s[i], clip.pts[i] - ot.SYNC
        if i in fit:
            x = np.array(fit[i]["x"])
            axes = pose_axes(clip.map, clip.camera, x)
            for side in clip.map.sides:
                sp = x[0] + np.arange(1, 60, 1.0)
                p, _ = project(clip.camera, axes, clip.map.edge_points(side, sp))
                p = p[clip.map.ok(side, sp) & np.isfinite(p).all(1)]
                pts = [((u * k), (v - 20) * k) for u, v in p if -2000 < u < 4000 and 60 < v < 580]
                if len(pts) > 1:
                    dr.line([(u, min(v, vh - 1)) for u, v in pts], fill=(0, 230, 120), width=2)
        left, right = clip.map.at(1, s0 + ahead, 0), clip.map.at(-1, s0 + ahead, 0)
        mid = (left[14] + right[14]) / 2
        px = (ahead + 14) * scale
        dr.polygon([(u, ypix(v - mid)) for u, v in zip(px, left)] + [(u, ypix(v - mid)) for u, v in zip(px[::-1], right[::-1])],
                   fill=(225, 225, 225))
        for e in (left, right):
            dr.line([(u, ypix(v - mid)) for u, v in zip(px, e)], fill=(120, 120, 120), width=2)
        n = int(np.clip(round((t - a["t"][0]) * 10), 0, len(a["t"]) - 1))
        for d, colour, solid in ((a["old"][n], ORANGE, False), (a["d"][n], BLUE, a["basis"][n] == "measured")):
            if np.isnan(d) or (colour == BLUE and a["basis"][n] in ("synthetic", "gap")):
                continue
            box = [14 * scale - CAR[0] / 2 * scale, ypix(d - mid + CAR[1] / 2), 14 * scale + CAR[0] / 2 * scale, ypix(d - mid - CAR[1] / 2)]
            dr.rectangle(box, fill=colour if solid else None, outline=colour, width=3)
        basis = a["basis"][n].upper() + (" (suspect)" if a["suspect"][n] else "")
        dr.rectangle([0, vh, vw, vh + 26], fill="white")
        dr.text((10, vh + 3), f"t {t:5.1f} s   s {s0 % clip.map.track.length:5.0f} m   blue: car position, {basis}"
                + (f" ±{a['sig'][n]:.1f} m" if a["basis"][n] in ("measured", "inferred") else "")
                + "    orange outline: previous SYNTHETIC model", fill=INK, font=font)
        enc.stdin.write(im.tobytes())
        count += 1
    enc.stdin.close()
    enc.wait()
    dec.kill()
    return out, count


def run_render(key, log=print):
    import matplotlib.patheffects  # noqa: F401
    clip = ot.Clip(key)
    log(chart(key, clip))
    log(video(key, clip))
