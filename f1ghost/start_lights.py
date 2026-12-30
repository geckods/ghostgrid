"""The picture of every car's video in which the start lights go out: it ties the videos to the timing feed. Looks for a patch of strong red above the
road that has stood still for a second and is gone from one picture to the next. The session file's ``lights.search_s`` = [from, to] s of the
videos in which to look (all videos of a race begin within half a second of each other, so one car looked at by eye is enough).
A help, not a certainty: it finds Monaco (10 of 22 cars clear) and says of Austria that it does not know."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.ndimage import minimum_filter1d

W, H, HOLD = 640, 180, 30                  # the upper half of the picture at half size; pictures the lights must have burnt


def score(path, a, b, fps=50):
    """(first picture's number, for every picture the red pixels that burnt until just before it and are dark after it)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-ss", f"{a:.3f}", "-i", str(path), "-t", f"{b - a:.3f}", "-vf", f"crop=iw:ih/2:0:0,scale={W}:{H}", "-vsync", "passthrough",
                        "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE).stdout
    p = np.frombuffer(r, np.uint8)
    p = p[:len(p) // (W * H * 3) * W * H * 3].reshape(-1, H, W, 3)
    red = np.array([q[..., 0].astype(np.int16) - np.maximum(q[..., 1], q[..., 2]) > 90 for q in p])
    red = red[:, :, red.any((0, 1))]                                     # columns without any red are of no use
    grey = p[:, ::6, ::6, 1].astype(np.int16)
    move = np.array([np.abs(grey[k + 5] - grey[k]).mean() for k in range(len(grey) - 5)])
    still = np.median(move[:int(2 * fps)])
    off = np.flatnonzero(minimum_filter1d(move > 3 * still + 1, 25, origin=-12))      # the car sets off: from here on everything moves
    off = int(off[0]) if len(off) else len(red)
    c, gone = np.cumsum(red, 0, dtype=np.int16), np.zeros(len(red))
    for k in range(HOLD + 1, len(red) - 4):
        on = c[k - 1] - c[k - 1 - HOLD] >= .9 * HOLD
        after = c[k + 4] - c[k]
        gone[k] = (on & (after == 0)).sum() - (on & (after > 0)).sum()
    gone[off + 5:] = 0                                                  # what vanishes later is a car ahead driving away
    gone[:max(0, off - int(1.5 * fps))] = 0
    return int(round(a * fps)), np.maximum(gone, 0)


def together(scores, near=20, least=14):
    """({car: (picture, red pixels gone)}, middle or None). Cars in which nothing clear is seen get 0 pixels and the middle of the others. None: the
    clear ones do not agree (two thirds within ``near`` pictures of their middle), so nothing is known."""
    own = {c: (a + int(np.argmax(g)), int(g.max())) for c, (a, g) in scores.items() if len(g) and g.max() >= least}
    if len(own) < 5:
        return own, None
    k = np.array([v[0] for v in own.values()])
    m = int(np.median(k))
    if np.mean(np.abs(k - m) <= near) < 2 / 3:
        return own, None
    return {c: own[c] if c in own and abs(own[c][0] - m) <= near else (m, 0) for c in scores}, m


def run(circuit, write=True, log=print):
    f = circuit.facts["lights"]
    if "search_s" not in f:
        raise SystemExit(f"sessions/{circuit.name}.json: lights.search_s = [from, to] is not given (s of the video, about 10 s around the start)")
    a, b = f["search_s"]
    with ThreadPoolExecutor(4) as pool:
        got, middle = together(dict(zip(circuit.codes, pool.map(lambda c: score(circuit.video / f"{c}.mp4", a, b, circuit.fps), circuit.codes))))
    for c, (k, n) in got.items():
        log(f"{c}: picture {k}" + (f" ({n} red pixels vanish)" if n else "   not seen, taken from the others: LOOK AT IT (the videos start up to 0.35 s apart)"))
    if middle is None:
        log("the cars do not agree: nothing written; look at the videos and write the file by hand")
    elif write:
        from .circuits import data
        p = data(f["file"])
        if p.exists():
            log(f"{p} is already there: not overwritten")
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({c: v[0] for c, v in got.items()}, indent=1))
    return got


__all__ = ["score", "together", "run"]
