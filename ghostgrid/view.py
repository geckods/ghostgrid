"""Which camera is a picture from? The car's own body stands still in the picture and looks different from every mount.

``front``: over the driver's head, looking forward. ``rear``: the same place, looking back over the rear wing. ``helmet``: inside the
visor. Everything else (nose, side pod, hand-held, graphics) is ``unknown``. Only front and rear are measured; the rest is left empty."""
import subprocess

import numpy as np

SIZE = (64, 36)                      # width, height of the thumbnails
CELLS, BINS = (8, 6), 8              # picture cells and edge directions
KINDS = ("front", "rear", "helmet")


def thumb(path, t, seconds=0.0, count=1):
    """Grey thumbnails (count, 36, 64) from time ``t`` on, spread over ``seconds``."""
    rate = [] if count == 1 else ["-vf", f"fps={count / max(seconds, 1e-3):.4f},scale={SIZE[0]}:{SIZE[1]}:flags=area"]
    one = ["-vf", f"scale={SIZE[0]}:{SIZE[1]}:flags=area"] if count == 1 else rate
    b = subprocess.run(["ffmpeg", "-v", "error", "-threads", "1", "-ss", f"{t:.3f}", "-i", str(path), "-frames:v", str(count), *one, "-f", "rawvideo",
                        "-pix_fmt", "gray", "-"], capture_output=True).stdout
    a = np.frombuffer(b, np.uint8)
    n = len(a) // (SIZE[0] * SIZE[1])
    return a[:n * SIZE[0] * SIZE[1]].reshape(n, SIZE[1], SIZE[0]).astype(float)


def features(img):
    """Edge directions (without sign, so livery colours matter little) per picture cell, each cell scaled to length one."""
    gy, gx = np.gradient(np.log(img + 12.0))
    m, a = np.hypot(gx, gy), (np.arctan2(gy, gx) % np.pi) / np.pi * BINS
    out = np.zeros((CELLS[1], CELLS[0], BINS))
    yy, xx = np.indices(img.shape)
    cy, cx = yy * CELLS[1] // img.shape[0], xx * CELLS[0] // img.shape[1]
    lo = np.floor(a).astype(int)
    for k, w in ((lo % BINS, 1 - (a - lo)), ((lo + 1) % BINS, a - lo)):
        np.add.at(out, (cy, cx, k), m * w)
    out /= np.sqrt((out ** 2).sum(2, keepdims=True) + .05)
    return out[2:].ravel()           # the upper third is sky and scenery


class Views:
    """Nearest examples: the kind most of the nearest five agree on, unless even the nearest is too far away."""

    def __init__(self, x, y, far):
        self.x, self.y, self.far = np.asarray(x, float), np.asarray(y), float(far)

    def distances(self, f, skip=None):
        d = np.sqrt(np.maximum((f ** 2).sum() + (self.x ** 2).sum(1) - 2 * self.x @ f, 0))
        if skip is not None:
            d[skip] = 1e9
        return d

    def kind(self, img, skip=None):
        """(kind, distance to the nearest example)."""
        d = self.distances(features(img), skip)
        k = np.argsort(d)[:5]
        if d[k[0]] > self.far:
            return "unknown", float(d[k[0]])
        names, n = np.unique(self.y[k], return_counts=True)
        return (str(names[n.argmax()]) if n.max() >= 4 else "unknown"), float(d[k[0]])

    def save(self, path):
        np.savez_compressed(path, x=self.x.astype(np.float16), y=self.y, far=self.far)

    @classmethod
    def load(cls, path):
        with np.load(path) as z:
            return cls(z["x"], z["y"], z["far"])


def default():
    from pathlib import Path
    return Views.load(Path(__file__).resolve().parents[1] / "data" / "views.npz")
