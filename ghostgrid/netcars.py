"""Cars ahead found by a general-purpose detector (torchvision Faster R-CNN, trained on COCO), measured by the known width over the
tyres. Needs torch and an NVIDIA card; the rest of the package does not. Pictures not from the front camera (``view.py``) are skipped."""
import json
import queue
import subprocess
import threading
from pathlib import Path

import numpy as np

from . import channels as ch
from . import view
from .onboard import CX, CY, Camera

EVERY = 5
WIDTH = 2.10       # m: a car is 1.90 m over the tyres, but the detector's box is wider. 2.1 closes the along-track gap to the seen car's own track
                   # (Austria, 4,300 pairs) and nearly the 16 m between grid slots of one side (Austria and Monaco)
KINDS = {3: 1.0, 4: .9, 6: .8, 8: 1.0}           # COCO car, motorcycle, bus, truck: a racing car is any of these to it
TOP, ROWS = 120, 352                             # rows of the 1812 x 1017 picture that are searched
LEAST = .3


def pictures(path, first, count, every=EVERY):
    """(small grey picture or None, colour strip) per picture."""
    vf = f"select='not(mod(n,{every}))',scale_cuda=1812:1016:interp_algo=bicubic,hwdownload,format=nv12"
    cmd = ["ffmpeg", "-v", "error", "-threads", "1", "-hwaccel", "cuda", "-hwaccel_output_format", "cuda", "-ss", f"{(first + .5) / ch.FPS:.4f}", "-i", str(path),
           "-frames:v", str(count), "-vf", vf, "-vsync", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    size = 1812 * 1016 * 3
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size) as p:
        for k in range(count):
            b = p.stdout.read(size)
            if len(b) < size:
                break
            a = np.frombuffer(b, np.uint8).reshape(1016, 1812, 3)
            small = None
            if k % 5 == 0:                       # twice a second is enough to know the camera
                g = a[4:1012, 10:1802].astype(np.float32) @ np.array([.299, .587, .114], np.float32)
                small = g.reshape(36, 28, 64, 28).mean((1, 3))
            yield small, a[TOP:TOP + ROWS]


def measure(box, cam):
    """(distance to the rear axle from the width, metres left of the camera, distance from the contact row) of a box in the
    pictures of the race modules (1818 x 1032 with a border of 6 and 9)."""
    x0, y0, x1, y1 = box
    depth = cam.f * WIDTH / (x1 - x0)
    cp, sp = np.cos(cam.pitch), np.sin(cam.pitch)
    z = (depth - (cam.h - .3) * sp) / cp
    b = (y1 - CY) / cam.f
    ground = cam.h * (cp - b * sp) / max(sp + b * cp, 1e-3)
    return z, -((x0 + x1) / 2 - CX) / cam.f * depth, ground


def plausible(box, cam):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    if w < 45 or not .42 < h / w < .95 or x0 < 14 or x1 > 1800 or y1 > TOP + ROWS - 4:
        return None
    z, left, ground = measure(box, cam)
    if not (2.5 < z < 40) or not .62 < ground / z < 1.6:
        return None
    return z, left, ground


class Finder:
    def __init__(self):
        import torch
        from torchvision.models.detection import FasterRCNN_ResNet50_FPN_V2_Weights, fasterrcnn_resnet50_fpn_v2
        self.torch = torch
        self.net = fasterrcnn_resnet50_fpn_v2(weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT, box_score_thresh=.2).eval().cuda().half()

    def boxes(self, strips):
        """Vehicle boxes [(x0, y0, x1, y1, score)] per strip, in race-module pixels."""
        torch = self.torch
        with torch.no_grad():
            r = self.net([torch.from_numpy(s.copy()).cuda().permute(2, 0, 1).half() / 255 for s in strips])
        out = []
        for q in r:
            b, k, s = q["boxes"].float().cpu().numpy(), q["labels"].cpu().numpy(), q["scores"].float().cpu().numpy()
            sel = np.isin(k, list(KINDS)) & (s > LEAST)
            out.append(np.column_stack([b[sel] + [6, 9 + TOP, 6, 9 + TOP], s[sel]]))
        return out


def cars(boxes, cam):
    """One entry per car, nearest first: [(Z, left, score, x0, x1, bottom, Z from the contact row)]."""
    keep = []
    for b in sorted(boxes.tolist(), key=lambda b: -b[4]):
        m = plausible(b[:4], cam)
        if m and all(min(b[2], k[4]) - max(b[0], k[3]) < .5 * min(b[2] - b[0], k[4] - k[3]) for k in keep):
            keep.append((m[0], m[1], 100 * b[4], b[0], b[2], b[3], m[2]))
    return sorted(keep)


def run(source, lights, lights_t, windows, folder, codes=None, batch=16, log=print, jobs=None):
    """Ten pictures a second of ``windows`` [(from, to)] for all ``codes``, or of ``jobs`` [(from, to, camera car)]. Writes DONE at the end."""
    from .convoy import chains
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    finder, views, cams = Finder(), view.default(), ch.calibrations()
    wanted = jobs if jobs is not None else [(a, b, c) for a, b in windows for c in (codes or lights)]
    todo = [(a, b, c) for a, b, c in wanted if not (folder / f"{c}_{int(a):05d}.npz").exists()]
    lines, work = queue.Queue(maxsize=48), iter(todo)
    lock, readers = threading.Lock(), 5

    def read():
        while True:
            with lock:
                j = next(work, None)
            if j is None:
                lines.put(None)
                return
            a, b, c = j
            first = int(np.ceil((lights[c] + (a - lights_t) * ch.FPS) / EVERY)) * EVERY
            n, buf, kind = int((b - a) * ch.FPS / EVERY), [], "unknown"
            for k, (small, strip) in enumerate(pictures(Path(source) / f"{c}.mp4", first, n)):
                kind = views.kind(small)[0] if small is not None else kind
                buf.append((k, kind, strip.copy()))
                if len(buf) == batch:
                    lines.put((j, first, n, buf))
                    buf = []
            lines.put((j, first, n, buf + [None]))
    for _ in range(readers):
        threading.Thread(target=read, daemon=True).start()
    ended, store = 0, {}
    while ended < readers:
        q = lines.get()
        if q is None:
            ended += 1
            continue
        j, first, n, buf = q
        last = bool(buf) and buf[-1] is None
        buf = [x for x in buf if x is not None]
        got = store.setdefault(j, {})
        front = [x for x in buf if x[1] == "front"]
        cam = Camera(**cams[j[2]]["camera"])
        for x, b in zip(front, finder.boxes([x[2] for x in front]) if front else []):
            got[x[0]] = ("front", cars(b, cam))
        for x in buf:
            got.setdefault(x[0], (x[1], []))
        if last:
            m = len(got)
            t = (first + EVERY * np.arange(m) - lights[j[2]]) / ch.FPS + lights_t
            c = chains(t, [[r for r in got[k][1]] for k in range(m)])
            rows = np.vstack([np.column_stack([np.full(len(s), i), s, r]) for i, (s, r) in enumerate(c)]) if c else np.zeros((0, 9))
            np.savez_compressed(folder / f"{j[2]}_{int(j[0]):05d}.npz", rows=rows, t=t, view=np.array([got[k][0] for k in range(m)]), raw=np.array([len(got[k][1]) for k in range(m)]))
            del store[j]
            log(f"{j[2]} {j[0]:.0f}: {m} pictures, {len(rows)} sightings in {len(c)} chains", flush=True)
    (folder / "windows.json").write_text(json.dumps(windows if jobs is None else jobs))
    (folder / "DONE").write_text(f"{len(todo)} parts\n")


def stored(folder, out, batch=24, log=print):
    """The same detector on the grey strips kept by ``sightings.py``: a second, better judge. Rows as in ``sightings.json``."""
    from .sightings import ROWS as KEPT
    finder, cams, res = Finder(), ch.calibrations(), []
    files = sorted(Path(folder).glob("???_*.npz"))
    for n, p in enumerate(files):
        c = p.stem.split("_")[0]
        cam = Camera(**cams[c]["camera"])
        with np.load(p) as z:
            img, t, ahead, gap = z["img"], z["t"], z["ahead"], z["gap"]
        for k in range(0, len(img), batch):
            strips = [np.repeat(i[:, :, None], 3, 2) for i in img[k:k + batch]]
            for i, b in enumerate(finder.boxes(strips)):
                b[:, [0, 2]] -= 6                          # boxes() adds the offset of the colour strips
                b[:, [1, 3]] += KEPT[0] - TOP - 9
                for q in cars(b, cam):
                    res.append((c, str(ahead[k + i]), float(t[k + i]), float(gap[k + i]), *[float(v) for v in q[:6]]))
        if n % 200 == 0:
            log(f"{n}/{len(files)} {len(res)}", flush=True)
    Path(out).write_text(json.dumps(sorted(res)))
    log(f"DONE {len(res)}", flush=True)
