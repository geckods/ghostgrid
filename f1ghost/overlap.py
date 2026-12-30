"""Two cars cannot be in the same place. Wherever the tables put one car's body into another's, at least one of the two places is wrong: a check that
needs no other camera and works at every moment, also where no car is seen. Bodies are rectangles of a 2026 car's size, turned by their heading."""
import numpy as np

LONG, WIDE = 5.3, 1.9              # m
DEEP = .3                          # m: bodies this far into each other cannot be explained by the size being a little smaller or a light touch


def depth(along, side, ha, hb, long=LONG, wide=WIDE):
    """How far two bodies are in each other (m; negative: free space between them along the best separating direction). ``along``, ``side``: middle of b seen from
    a on the road's axes; ``ha``, ``hb``: headings against the road."""
    best = np.full(np.shape(along), np.inf)
    for h, o in ((ha, hb), (hb, ha)):
        c, s, r = np.cos(h), np.sin(h), np.abs(o - h)
        for x, own in ((along * c + side * s, long), (-along * s + side * c, wide)):
            other = (long * np.abs(np.cos(r)) + wide * np.abs(np.sin(r))) if own == long else (long * np.abs(np.sin(r)) + wide * np.abs(np.cos(r)))
            best = np.minimum(best, (own + other) / 2 - np.abs(x))
    return best


def apart(d, length):
    """Difference of two places on a lap, NaN where either is not known."""
    with np.errstate(invalid="ignore"):
        return (d + length / 2) % length - length / 2


def find(tabs, length, skip=None, deep=DEEP):
    """[(t, car, car, depth, along, side)] of all samples in which two cars with a known place overlap by more than ``deep``. ``tabs`` = {car: columns of
    street_check.read}; ``skip`` = {car: samples not to look at} (pit lane, race stopped)."""
    names, n = list(tabs), max(len(v["t_s"]) for v in tabs.values())
    S, D, H = (np.full((len(names), n), np.nan) for _ in range(3))
    for i, c in enumerate(names):
        v = tabs[c]
        ok = (v["basis"] != "gap") & np.isfinite(v["lateral_offset_m"])
        if skip is not None:
            ok &= ~skip[c]
        for M, k in ((S, "dist_m"), (D, "lateral_offset_m"), (H, "heading_rad")):
            M[i, :len(ok)][ok] = v[k][ok]
    H = np.where(np.isfinite(S), np.nan_to_num(H), np.nan)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            g = apart(S[j] - S[i], length)
            e = D[j] - D[i]
            k = np.flatnonzero((np.abs(g) < 6) & (np.abs(e) < 6))
            if len(k):
                p = depth(g[k], e[k], H[i, k], H[j, k])
                out += [(q / 10, names[i], names[j], float(x), float(g[q]), float(e[q])) for q, x in zip(k, p) if x > deep]
    return sorted(out)


def marks(tabs, length, skip=None):
    """{car: for every sample the car it overlaps with, or nothing}."""
    out = {c: np.full(len(v["t_s"]), "", object) for c, v in tabs.items()}
    for t, a, b, *_ in find(tabs, length, skip):
        i = int(round(t * 10))
        out[a][i], out[b][i] = b, a
    return out


def report(tabs, length, skip=None):
    """Numbers for the score, and the longest cases as [from, to, car, car, deepest]."""
    hits = find(tabs, length, skip)
    names, n = list(tabs), max(len(v["t_s"]) for v in tabs.values())
    S = np.full((len(names), n), np.nan)
    for i, c in enumerate(names):
        ok = (tabs[c]["basis"] != "gap") & (True if skip is None else ~skip[c])
        S[i, :len(ok)][ok] = tabs[c]["dist_m"][ok]
    near = sum(int(np.sum(np.abs(apart(S[j] - S[i], length)) < LONG)) for i in range(len(names)) for j in range(i + 1, len(names)))
    runs = []
    for t, a, b, d, *_ in sorted(hits, key=lambda x: (x[1], x[2], x[0])):
        if runs and runs[-1][2:4] == [a, b] and t - runs[-1][1] < .55:
            runs[-1][1], runs[-1][4] = t, max(runs[-1][4], round(d, 2))
        else:
            runs.append([t, t, a, b, round(d, 2)])
    return dict(side_by_side_s=round(near / 10, 1), overlapping_s=round(len(hits) / 10, 1), share=round(len(hits) / max(near, 1), 4), cases=len(runs), longest=sorted(runs, key=lambda r: r[0] - r[1])[:25])


__all__ = ["depth", "find", "marks", "report"]
