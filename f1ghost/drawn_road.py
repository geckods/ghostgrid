"""The measured road drawn afresh: plain asphalt, white lines and kerbs where the pictures from above (``f1ghost/surface.py``) had them. What is taken over
is where a line or a kerb runs, not one picture element: films with this road hold nothing of the television pictures."""
import json
import os
import shutil

import numpy as np
from scipy import ndimage as nd

ASPHALT, WHITE, RED = (98, 98, 101), (214, 214, 210), (168, 36, 34)


def lines(lin, seen, cell):
    """White lines along the road: narrow, brighter than what is beside them, colourless, at least 3 m long (1.2 m where they are bright: broken lines). Returns a mask one line wide (.15 m)."""
    low = nd.gaussian_filter1d(lin.min(2), .15 / cell, axis=0)
    ridge = low - nd.grey_opening(low, size=(1, int(.6 / cell) | 1))
    ok = nd.binary_erosion(seen, iterations=4) & (lin.min(2) > .6 * lin.max(2))
    mark, n = nd.label(nd.binary_closing((ridge > .025) & ok, np.ones((int(.5 / cell) | 1, 3))), np.ones((3, 3)))
    if not n:
        return np.zeros(seen.shape, bool)
    box = nd.find_objects(mark)
    top = nd.maximum(ridge, mark, np.arange(1, n + 1))
    long = np.array([(b[0].stop - b[0].start) * cell for b in box])
    mark = np.r_[False, (long > 3) & (top > .055) | (long > 1.2) & (top > .1)][mark]
    # the middle of each crossing, smoothed along the line, as wide as a line is
    d = np.diff(np.pad(mark.astype(np.int8), ((0, 0), (1, 1))), axis=1)
    (r, a), b = np.nonzero(d == 1), np.nonzero(d == -1)[1]
    slim = (b - a) * cell < .8
    thin = np.zeros(seen.shape, np.float32)
    thin[r[slim], ((a + b) // 2)[slim]] = 1
    return nd.gaussian_filter(thin, (.2 / cell, 1.1)) > .15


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


def draw(rgba, cell, seed=0):
    """The pictures' road (even light, alpha: seen) as a drawing of it."""
    lin, seen = (rgba[..., :3].astype(np.float32) / 255) ** 2.2, rgba[..., 3] > 127
    rng = np.random.default_rng(seed)
    noise = lambda s: (lambda v: v / v.std())(nd.gaussian_filter(rng.standard_normal(seen.shape).astype(np.float32), s))  # noqa: E731
    out = np.asarray(ASPHALT, np.float32) + (5 * noise(.7) + 3 * noise((60, 8)) + 2 * noise((400, 5)))[..., None]
    kerb, line = kerbs(lin, seen, cell), lines(lin, seen, cell)
    line &= ~nd.binary_dilation(kerb > 0, iterations=4)
    soft = lambda m: nd.gaussian_filter(m.astype(np.float32), .6)[..., None]  # noqa: E731
    for m, c in ((line, WHITE), (kerb == 1, WHITE), (kerb == 2, RED)):
        a = soft(m)
        out = out * (1 - a) + (np.asarray(c, np.float32) + 4 * noise(.7)[..., None]) * a
    return np.dstack([np.clip(out, 0, 255).astype(np.uint8), rgba[..., 3]])


def scene(folder, cell):
    """``tex_drawn`` beside ``tex_road`` of a scene."""
    from PIL import Image
    names = [p["tex"] for p in json.loads((folder / "road.json").read_text())["parts"]]
    parts = [np.asarray(Image.open(folder / "tex_road" / n).convert("RGBA")) for n in names]
    out = draw(np.vstack(parts), cell)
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
