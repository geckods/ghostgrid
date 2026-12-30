"""The same map for the camera that looks back over the rear wing. Signs and houses look different from behind, so it needs laps of its own.
It is built in the first map's frame as far as speed and the road's line allow, then moved onto it by the walls both maps contain."""
from types import SimpleNamespace

import numpy as np

from . import street_map, street_sfm, visual

LAPS = ("GAS12", "SAI36", "HAD20", "COL28", "GAS30", "ANT3")


class Rear(street_sfm.Laps):
    def __init__(self, circuit, laps, work, drift=None):
        """``drift`` = (places, metres): how far the first map's places run ahead of the driven distance."""
        super().__init__(circuit, laps, work)
        self.circuit, self.road = circuit, street_map.Road.load(circuit.work / "road.npz")
        self.L, self.back, self.horizon, self.pitch = self.road.length, True, 373.0, -.01
        self.c = SimpleNamespace(line=self.road.line)
        if drift is not None:
            self.offset = {n: drift for n in self.names}


def extract(q, log=print):
    todo = [n for n in q.names if not (q.work / f"{n}.f.npy").exists()]
    if not todo:
        return
    net = visual.Points(street_sfm.N, visual.rear_mask())
    for n in todo:
        c, k = n[:3], int(n[3:])
        a, b = q.circuit.lap(c, k)
        first, count = int(q.circuit.frame(c, a - 1.0)), int((b - a + 2.0) * 50)
        s = q.circuit.place(c, q.circuit.time(c, first + np.arange(count))) * q.L / q.circuit.length
        keep, last, gap = [], -1e9, 2.5 if n == q.names[0] else 5.0
        for i in range(count):
            if s[i] - last >= gap:
                keep.append(i)
                last = s[i]
        want, out, buf, got = set(keep), [], [], 0
        for i, g in enumerate(visual.pictures(q.circuit.video / f"{c}.mp4", first, count, 1, card=False)):
            if i in want:
                buf.append(g.copy())
                got += 1
            if len(buf) == 16 or (i == count - 1 and buf):
                out.append([v.cpu().numpy() for v in net(np.array(buf))])
                buf = []
        kp, de, sc = (np.concatenate([o[j] for o in out]) for j in range(3))
        keep = np.array(keep[:len(kp)])
        np.savez(q.work / f"{n}.npz", kp=kp.astype(np.float32), de=de, sc=sc, s=s[keep], frame=first + keep)
        np.save(q.work / f"{n}.s.npy", s[keep])
        np.save(q.work / f"{n}.f.npy", first + keep)
        log(f"{n}: {len(kp)} pictures", flush=True)


def run(q, log=print):
    extract(q, log)
    for step in (street_sfm.match, street_sfm.solve, street_sfm.adjust):
        step(q, log=log)


__all__ = ["Rear", "LAPS", "run"]
