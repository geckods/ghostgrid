"""Offline tests of the whole-race parts: chain, smoother, car detector, map correction, export table."""
import unittest

import numpy as np

from ghostgrid import fetch, race_export, race_solve as rs
from ghostgrid.fast import OUT


def made_up(n=120, rival=False):
    """A car drifting left at 50 m/s with noisy pictures; optionally a wrong, slightly better answer 2 m away in 20 of them."""
    rng = np.random.default_rng(4)
    t = np.arange(n) * .08
    yaw = .01 * np.ones(n)
    d = 50 * np.sin(.01) * t
    rows, which = [], []
    for i in range(n):
        for off, score in [(0, 20.)] + ([(2.0, 22.)] if rival and 50 <= i < 70 and i % 2 else []):
            r = np.zeros(OUT)
            r[0], r[1:6] = 1, [50 * t[i] + rng.normal(0, .5), d[i] + off + rng.normal(0, .05), yaw[i] + rng.normal(0, .001), 0, 0]
            r[6:11] = [3, .2, .01, .005, .005]
            r[11:13], r[13:16] = score, [8, 8, 0]
            m = np.diag([.1, 1 / .1 ** 2, 1 / .002 ** 2, 1 / .003 ** 2, 1 / .003 ** 2]) / rs.PAINT
            r[16:31] = m[np.triu_indices(5)]
            rows.append(r)
            which.append(i)
    return dict(t=t, s=50 * t, v=np.full(n, 50.), lost=np.zeros(n, bool), which=np.array(which), rows=np.array(rows), camera=np.zeros(6)), d


class Solver(unittest.TestCase):
    def test_follows_the_car(self):
        c, d = made_up()
        pick = rs.chain(c)
        self.assertEqual(len(pick), 120)
        t, m, sd, w = rs.smooth(c, pick)
        self.assertLess(np.abs(m[:, 1] - d).max(), .15)

    def test_a_better_looking_but_impossible_answer_is_not_taken(self):
        c, d = made_up(rival=True)
        pick = rs.chain(c)
        x = c["rows"][pick][:, 2] - d[c["which"][pick]]
        self.assertLess(np.abs(x).max(), .5)

    def test_short_stretches_are_dropped(self):
        t = np.r_[np.arange(5) * .1, 10 + np.arange(20) * .1]
        self.assertEqual(rs.runs(t).sum(), 20)


class Detector(unittest.TestCase):
    def test_finds_a_drawn_car(self):
        from ghostgrid import sightings as S
        from ghostgrid.onboard import CX, CY, H, W, Camera
        cam = Camera(926, .0043, 1.04, .35, 0)
        img = np.full((H, W), 120, np.uint8)
        Z, left = 12.0, 1.0
        row = lambda up: CY + cam.f * np.tan(np.arctan((cam.h - up) / Z) - cam.pitch)  # noqa: E731
        depth = Z * np.cos(.35) + (cam.h - .3) * np.sin(.35)
        a, b = (int(CX + cam.f * (-left + q) / depth) for q in (-.95, .95))
        img[int(row(.7)):int(row(0)), a:b] = 30
        z, y, *_ = S.detect(img[S.ROWS[0]:S.ROWS[1]], cam)
        self.assertAlmostEqual(z, Z, delta=.4)
        self.assertAlmostEqual(y, left, delta=.06)

    def test_empty_road(self):
        from ghostgrid import sightings as S
        from ghostgrid.onboard import W, Camera
        self.assertIsNone(S.detect(np.full((S.ROWS[1] - S.ROWS[0], W), 120, np.uint8), Camera(926, .0043, 1.04, .35, 0)))


class Table(unittest.TestCase):
    def test_basis_is_honest(self):
        class Line:
            class track:
                length = 4000.0

            def at(self, side, s, col):
                return np.full(np.shape(s), 6.0 * side)

        class Feed:
            end = 10.0

            def at(self, t):
                return 50 * np.asarray(t), np.full(np.shape(t), 50.)
        t = np.r_[np.arange(0, 3, .08), np.arange(3.6, 5, .08), np.arange(8, 10, .08)]       # holes of 0.6 s and 3 s
        tr = dict(t=t, s=50 * t, d=np.ones(len(t)), yaw=0 * t, sd=.1 + 0 * t, w=1 + 0 * t, all_t=np.arange(0, 10, .08), all_s=50 * np.arange(0, 10, .08), lost=np.zeros(125, bool))
        grid = np.arange(0, 10, .1)
        r = race_export.table(None, "NOR", tr, [], grid, (np.full(100, 99.), np.full(100, "VER")), Feed(), Line())
        at = lambda q: r["basis"][int(round(q * 10))]  # noqa: E731
        self.assertEqual((at(1), at(3.3), at(6.5), at(9)), ("measured", "inferred", "gap", "measured"))
        self.assertTrue(np.isnan(r["d"][65]) and r["reason"][65])
        self.assertFalse((r["basis"] == "synthetic").any())
        self.assertAlmostEqual(r["left"][10] - r["right"][10] + 2 * r["d"][10], 0, places=6)      # distances and offset describe one car centre


class RearView(unittest.TestCase):
    @unittest.skipUnless((fetch.DATA_ROOT / "out/11315/centerline.json").exists(), "needs the fitted line of session 11315 (scripts/run.py)")
    def test_reversed_map_is_the_same_road(self):
        from ghostgrid import race_rear
        from ghostgrid import race
        lmap = race.race_map(11315)
        rev = race_rear.reverse(lmap)
        for s in (300.0, 1500.0, 2700.0, 3900.0):
            p = lmap.edge_points(1, np.array([s]))[0]
            back, d = rev.track.project(p[None, :2])
            self.assertAlmostEqual(float(rev.at(-1, back[0], 0)), float(d[0]), delta=.03)   # left line seen from behind is the right line
            self.assertAlmostEqual(float(rev.at(-1, back[0], 2)), float(p[2]), delta=.05)

    def test_spans_ignore_short_losses(self):
        from ghostgrid import race_rear
        t = np.arange(1000) * .08
        lost = np.zeros(1000, bool)
        lost[100:110] = True
        self.assertFalse(race_rear.spans(t, lost).any())
        lost[400:700] = True
        k = race_rear.spans(t, lost)
        self.assertTrue(k[400:700].all())
        self.assertFalse(k[:300].any())


if __name__ == "__main__":
    unittest.main()
