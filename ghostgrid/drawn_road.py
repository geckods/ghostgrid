"""The measured road drawn afresh: plain asphalt, white lines and kerbs where the pictures from above (``ghostgrid/surface.py``) had them. What is taken over
is where a line or a kerb runs, not one picture element: films with this road hold nothing of the television pictures."""
import json
import os
import shutil

import numpy as np
from scipy import ndimage as nd
from scipy.signal import savgol_filter

ASPHALT, WHITE, RED = np.array([1, 1, 1.03]), (214, 214, 210), (168, 36, 34)


def lines(lin, seen, cell):
    """White lines along the road: narrow, brighter than what is beside them, colourless, at least 3 m long (1.2 m where they are bright: broken lines). Returns how much of each cell a line of .15 m covers."""
    low = nd.gaussian_filter1d(lin.min(2), .15 / cell, axis=0)
    ridge = low - nd.grey_opening(low, size=(1, int(.6 / cell) | 1))
    ok = nd.binary_erosion(seen, iterations=4) & (lin.min(2) > .6 * lin.max(2))
    mark, n = nd.label(nd.binary_closing((ridge > .025) & ok, np.ones((int(.5 / cell) | 1, 3))), np.ones((3, 3)))
    if not n:
        return np.zeros(seen.shape, np.float32)
    box = nd.find_objects(mark)
    top = nd.maximum(ridge, mark, np.arange(1, n + 1))
    long = np.array([(b[0].stop - b[0].start) * cell for b in box])
    mark = np.r_[False, (long > 3) & (top > .055) | (long > 1.2) & (top > .1)][mark]
    # the middle of each crossing, smoothed along the line, as wide as a line is
    d = np.diff(np.pad(mark.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (r, a), b = np.nonzero(d == 1), np.nonzero(d == -1)[1]
    slim = (b - a) * cell < .8
    r, x = r[slim], ((a + b - 1) / 2)[slim]
    which, out = nd.label(mark, np.ones((3, 3)))[0][r, np.round(x).astype(int)], np.zeros(seen.shape, np.float32)
    order = np.argsort(which, kind="stable")
    for k in np.split(order, np.flatnonzero(np.diff(which[order])) + 1):
        rows, first = np.unique(r[k], return_index=True)
        if len(first) < len(k) * .7 or len(rows) < 1 / cell:      # two lines that touch: as they are
            out[r[k], np.round(x[k]).astype(int)] = 1
            continue
        w = min(int(6 / cell), len(rows)) - 1 | 1
        w -= 2 * (w > len(rows))
        c = savgol_filter(x[k][first], w, 2, mode="interp")      # paint has no wobble of a decimetre, the picture from above has
        for q in range(-2, 3):                                    # .15 m wide with soft edges, between the picture elements too
            at = np.round(c).astype(int) + q
            in_ = (at >= 0) & (at < seen.shape[1])
            out[rows[in_], at[in_]] = np.maximum(out[rows[in_], at[in_]], np.clip(2 - np.abs(at - c), 0, 1)[in_])
    return nd.gaussian_filter1d(out, .08 / cell, axis=0)


def kerbs(lin, seen, cell):
    """Red and white by turns along the road: 1 white, 2 red, 0 no kerb."""
    v = np.stack([nd.uniform_filter(lin[..., c], (5, 5)) for c in range(3)], 2)
    red = (v[..., 0] > 1.6 * v[..., 1]) & (v[..., 0] > 1.2 * v[..., 2]) & (v[..., 0] > .05) & seen
    pale = (v.min(2) > .15) & (v.min(2) > .55 * v.max(2)) & seen
    w = int(5 / cell) | 1
    share = [nd.uniform_filter(m.astype(np.float32), (w, 7)) for m in (red, pale)]
    turn = nd.uniform_filter((np.abs(np.diff(red.astype(np.int8), axis=0, prepend=0)) > 0).astype(np.float32), (w, 7)) * w   # changes of colour within 5 m
    on = nd.binary_closing((red | pale) & (share[0] > .15) & (share[1] > .06) & (turn > 2.5), np.ones((9, 5)))
    on = nd.binary_opening(on, np.ones((21, 7)))
    mark, n = nd.label(on)
    if n:
        on = np.r_[False, nd.sum(on, mark, np.arange(1, n + 1)) * cell ** 2 > 1.5][mark]
    return np.where(on, np.where(nd.median_filter(red, (9, 5)), 2, 1), 0)


def draw(rgba, cell, seed=0, tone=98):
    """The pictures' road (even light, alpha: seen) as a drawing of it. ``tone``: how light the asphalt is, 0 to 255."""
    lin, seen = (rgba[..., :3].astype(np.float32) / 255) ** 2.2, rgba[..., 3] > 127
    rng = np.random.default_rng(seed)
    noise = lambda s: (lambda v: v / v.std())(nd.gaussian_filter(rng.standard_normal(seen.shape).astype(np.float32), s))  # noqa: E731
    out = ASPHALT.astype(np.float32) * tone * (1 + .05 * noise(.7) + .03 * noise((60, 8)) + .02 * noise((400, 5)))[..., None]
    kerb, line = kerbs(lin, seen, cell), lines(lin, seen, cell)
    line[nd.binary_dilation(kerb > 0, iterations=4)] = 0
    soft = lambda m: nd.gaussian_filter(m.astype(np.float32), .6)  # noqa: E731
    for m, c in ((line, WHITE), (soft(kerb == 1), WHITE), (soft(kerb == 2), RED)):
        a = m[..., None]
        out = out * (1 - a) + (np.asarray(c, np.float32) + 4 * noise(.7)[..., None]) * a
    return np.dstack([np.clip(out, 0, 255).astype(np.uint8), rgba[..., 3]])


def scene(folder, cell, tone=98):
    """``tex_drawn`` beside ``tex_road`` of a scene."""
    from PIL import Image
    names = [p["tex"] for p in json.loads((folder / "road.json").read_text())["parts"]]
    parts = [np.asarray(Image.open(folder / "tex_road" / n).convert("RGBA")) for n in names]
    out = draw(np.vstack(parts), cell, tone=tone)
    (folder / "tex_drawn").mkdir(exist_ok=True)
    a = 0
    for n, p in zip(names, parts):
        Image.fromarray(out[a:a + len(p)]).save(folder / "tex_drawn" / n, quality=92)
        a += len(p)
    return out


def track(measured, scene_folder, out):
    """The game's circuit once more, with the drawn road in place of the one from the pictures; its other files are the same ones (hard links)."""
    from . import ac_film
    def same(a, b):
        if not a.endswith("measured_road.kn5"):
            try:
                os.link(a, b)
            except OSError:                                 # another account's file, or another disk
                shutil.copyfile(a, b)
    shutil.rmtree(out, ignore_errors=True)
    shutil.copytree(measured, out, copy_function=same)
    return ac_film.road_model(scene_folder, out, "tex_drawn")
