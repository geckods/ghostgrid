"""The picture map's geometry, without videos or a graphics card."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from f1ghost import street_export, street_map, street_sfm  # noqa: E402


def ring(r=200.0):
    n = int(round(2 * np.pi * r))
    a = np.arange(n) * 2 * np.pi / n
    line = np.column_stack([r * np.cos(a), r * np.sin(a), 0 * a])
    return street_map.Road(line, 2 * np.pi * r, np.zeros(n), np.full(n, 9.), np.full(n, -9.)), r


class Street(unittest.TestCase):
    def test_project(self):
        road, r = ring()
        a = np.array([.1, 1.0, 3.0, 6.0])
        for d in (-3.0, 0.0, 2.5):                      # left of an anticlockwise circle is inwards
            p = np.column_stack([(r - d) * np.cos(a), (r - d) * np.sin(a), np.full(4, 1.035)])
            s, got, h = road.project(p)
            np.testing.assert_allclose(got, d, atol=.01)
            np.testing.assert_allclose(h, 1.035, atol=1e-6)
            np.testing.assert_allclose(s, a * r, atol=.1)

    def test_walls(self):
        road, r = ring()
        rng = np.random.default_rng(0)
        a = rng.uniform(0, 2 * np.pi, 30000)
        left = rng.random(30000) < .5
        q = np.where(left, r - 4.0, r + 6.0) + rng.normal(0, .05, 30000)
        X = np.column_stack([q * np.cos(a), q * np.sin(a), rng.uniform(.2, 1.2, 30000)])
        _, wl, wr = street_export.walls(road, X)
        self.assertLess(abs(np.nanmedian(wl) - 4), .1)
        self.assertLess(abs(np.nanmedian(wr) + 6), .1)

    def test_clean_drops_a_jump_and_keeps_the_rest(self):
        t = np.arange(0, 10, .2)
        A = np.column_stack([t, 50 * t, .3 * np.sin(t), 0 * t, 0 * t + 60, 0 * t + 1.035])
        A[20, 2] += 1.5
        got = street_export.clean(A)
        self.assertNotIn(t[20], got[:, 0])
        self.assertGreaterEqual(len(got), len(t) - 2)

    def test_points_below_the_horizon_must_move_outwards(self):
        y = np.array([300.0, 300.0, 90.0])
        ok = street_sfm.plausible(y, np.array([400.0, 301.0, 85.0]), 3.0, True)
        self.assertEqual(ok.tolist(), [True, False, True])


if __name__ == "__main__":
    unittest.main()
