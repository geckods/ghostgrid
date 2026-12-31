"""ctypes wrapper of fast.c, compiled on first use (gcc). Falls back to nothing: without a compiler use onboard.py."""
import ctypes as ct
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from . import fetch
from .onboard import H, W

SRC = Path(__file__).with_suffix(".c")
OUT = 37
PARTS = dict(ok=0, x=slice(1, 6), sd=slice(6, 11), score=11, explained=12, n=slice(13, 16), info=slice(16, 31), left=31, pull=slice(32, 37))
_D, _U = ct.POINTER(ct.c_double), ct.POINTER(ct.c_uint8)


class _Map(ct.Structure):
    _fields_ = [("n", ct.c_int), ("nc", ct.c_int), ("sides", ct.c_int), ("L", ct.c_double), ("turn", ct.c_double),
                ("xy", _D), ("seg", _D), ("seglen", _D), ("arc", _D), ("head", _D),
                ("edge", _D * 3), ("zs", _D * 3), ("valid", _U * 3), ("hidden", ct.c_double)]


class _Cam(ct.Structure):
    _fields_ = [(k, ct.c_double) for k in ("f", "k1", "h", "pitch", "roll")]


def _library():
    tag = hashlib.sha1(SRC.read_bytes()).hexdigest()[:12]
    lib = fetch.DATA_ROOT / "work" / f"fast_{tag}.so"
    if not lib.exists():
        lib.parent.mkdir(parents=True, exist_ok=True)
        tmp = lib.with_suffix(f".{np.random.randint(1 << 30)}.tmp")
        subprocess.run(["gcc", "-O3", "-march=native", "-fno-math-errno", "-shared", "-fPIC", "-o", str(tmp), str(SRC), "-lm"], check=True)
        tmp.rename(lib)
    return ct.CDLL(str(lib))


LIB = _library()


def _p(a, kind=_D):
    return a.ctypes.data_as(kind)


class Fitter:
    """Fits poses in one picture after another for one camera and one line map."""

    def __init__(self, lmap, cam, mask, hidden=1.0):
        t = lmap.track
        self.keep = dict(xy=np.ascontiguousarray(t.xy, float), seg=np.ascontiguousarray(t.seg, float), seglen=np.ascontiguousarray(t.seg_len, float),
                         arc=np.ascontiguousarray(t.arc, float), head=np.ascontiguousarray(lmap._h, float))
        m = _Map(n=lmap.n, nc=len(t.xy), sides=len(lmap.sides), L=t.length, turn=lmap.turn, hidden=hidden, **{k: _p(v) for k, v in self.keep.items()})
        for i, side in enumerate(lmap.sides):
            e, z, v = (np.ascontiguousarray(q) for q in (lmap.edge[side], lmap.zs[side], lmap.valid[side].astype(np.uint8)))
            self.keep[side] = e, z, v
            m.edge[i], m.zs[i], m.valid[i] = _p(e), _p(z), _p(v, _U)
        self.map, self.mask = m, np.ascontiguousarray(mask, np.uint8)
        self.camera(cam)

    def camera(self, cam):
        self.cam = _Cam(cam.f, cam.k1, cam.h, cam.pitch, cam.roll)

    def fit(self, img, starts, sigma, searches, sides=7, means=None, min_white=165.0, score=True):
        """One row of ``OUT`` values per start; index with ``PARTS``. ``sides``: bit 0 left, 1 right, 2 pit-entry line."""
        starts = np.atleast_2d(np.asarray(starts, float)).copy()
        means = starts if means is None else np.ascontiguousarray(np.broadcast_to(np.asarray(means, float), starts.shape))
        sigma, q = np.ascontiguousarray(sigma, float), np.asarray(searches, np.int32)
        img = np.ascontiguousarray(img)
        assert img.shape == (H, W) and img.dtype == np.uint8 and max(searches) <= 170
        out = np.empty((len(starts), OUT))
        LIB.fit_many(_p(img, _U), _p(self.mask, _U), ct.byref(self.cam), ct.byref(self.map), len(starts), _p(starts), _p(means), _p(sigma),
                     len(q), q.ctypes.data_as(ct.POINTER(ct.c_int)), sides, ct.c_double(min_white), int(score), _p(out))
        return out

    def rows(self, img, x, search, min_white=165.0):
        """Edge points near pose ``x`` with derivatives (see fast.c, observe_rows)."""
        out, x = np.empty((210, 14)), np.ascontiguousarray(x, float)
        img = np.ascontiguousarray(img)
        n = LIB.observe_rows(_p(img, _U), _p(self.mask, _U), ct.byref(self.cam), ct.byref(self.map), _p(x), int(search), ct.c_double(min_white), _p(out))
        return out[:n].copy()


def min_rgb(buf):
    a = np.frombuffer(buf, np.uint8)
    out = np.empty(len(a) // 3, np.uint8)
    LIB.min_rgb(_p(a, _U), _p(out, _U), ct.c_long(len(out)))
    return out


def full(info):
    """15 upper-triangle values to 5x5."""
    m = np.zeros((5, 5))
    m[np.triu_indices(5)] = info
    return m + np.triu(m, 1).T
