"""The picture map's geometry, without videos or a graphics card."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import street_export, street_map, street_sfm, street_tie  # noqa: E402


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
        A = np.column_stack([t, 50 * t, .3 * np.sin(t), 0 * t, 0 * t + 60, 0 * t + 1.035, 0 * t])
        A[20, 2] += 1.5
        got = street_export.clean(A)
        self.assertNotIn(t[20], got[:, 0])
        self.assertGreaterEqual(len(got), len(t) - 2)

    def test_points_below_the_horizon_must_move_outwards(self):
        y = np.array([300.0, 300.0, 90.0])
        ok = street_sfm.plausible(y, np.array([400.0, 301.0, 85.0]), 3.0, True)
        self.assertEqual(ok.tolist(), [True, False, True])

    def test_files_are_read_as_they_are_written(self):
        """The detector's list has the feed's gap between time and distance; the paint tables call the basis lateral_basis."""
        import json
        import tempfile
        from pathlib import Path

        from ghostgrid import street_check, street_tie
        with tempfile.TemporaryDirectory() as d:
            net, table = Path(d) / "net.json", Path(d) / "ALB.csv"
            net.write_text(json.dumps([["ALB", "ALO", 1619.0, 29.0, 15.6, -1.5, 50.7, 1472.0, 1603.0, 240.1]]))
            self.assertEqual(list(street_check.sighted(net, ["ALB", "ALO"])), [(0, 1619.0, 15.6, -1.5)])
            table.write_text("t_s,lap,s_m,lateral_offset_m,lateral_basis\n0.1,1,4076.5,-5.38,measured\n0.2,1,4077.5,,gap\n")
            got = street_tie.paint(table)
            self.assertEqual(list(got["basis"]), ["measured", "gap"])
            self.assertAlmostEqual(got["lateral_offset_m"][0], -5.38)

    def test_merge_says_where_each_value_comes_from(self):
        from ghostgrid import street_merge
        grid = np.arange(0, 1000, 5.0)
        tie = dict(grid=grid, side=0 * grid + .5, along=0 * grid, length=1000.0, feed=1000.0)
        a = lambda t, b, d: dict(t_s=str(t), dist_m="1100.0", lateral_offset_m=d, heading_rad="0.01" if d else "", sigma_m="0.1" if d else "", basis=b, gap_reason="", camera="top")  # noqa: E731
        b = lambda b, d, route="track", s="1100.0": dict(dist_m=s, lateral_offset_m=d, heading_rad="0.03" if d else "", sigma_m="0.1" if d else "", lateral_basis=b, route=route)  # noqa: E731
        A = [a(0, "measured", "1.0"), a(.1, "measured", "1.0"), a(.2, "gap", ""), a(.3, "gap", ""), a(.4, "inferred", "1.0"), a(.5, "gap", ""), a(.6, "measured", "1.0")]
        B = [b("measured", "1.7"), b("measured", "3.5"), b("measured", "2.0", s="1097.0"), b("measured", "-5.0"), b("measured", "2.0"), b("gap", ""), b("measured", "-20", "pit")]
        m, own = street_merge.merge(A, B, tie)
        # the fourth: the paint method alone, but far off the map's path before and after
        self.assertEqual(list(m["source"]), ["both", "map_not_paint", "paint", "", "paint", "", "paint"])
        self.assertEqual(list(m["basis"]), ["measured"] * 3 + ["gap", "measured", "gap", "measured"])
        np.testing.assert_allclose(m["d"], [1.55, 1.5, 2.0, np.nan, 2.0, np.nan, -20])
        np.testing.assert_allclose(own["d"], [1.05, 1.0, 1.5, np.nan, 1.5, np.nan, -20.5])
        self.assertAlmostEqual(m["sig"][1], 1.0)            # half the difference
        self.assertAlmostEqual(m["s"][0], 1100)

    def test_tie_finds_the_line(self):
        rng, L, F = np.random.default_rng(1), 1000.0, 990.0
        dist, d = rng.uniform(0, 5000, 20000), rng.normal(0, 1, 20000)
        line = lambda s: 2 * np.sin(2 * np.pi * s / L)  # noqa: E731
        s = dist % L
        R = np.column_stack([0 * d, 0 * d, dist, d, (s * F / L + 1.5) % F, d + line(s) + rng.normal(0, .2, len(d))])
        R[::10, 5] += 3                                 # one in ten wrong
        tie = street_tie.fit(R, L, F)
        far, side = street_tie.apply(tie, np.array([250.0, 1250.0]), np.zeros(2))
        np.testing.assert_allclose(side, 2.0, atol=.1)
        np.testing.assert_allclose(far, [250 * .99 + 1.5, 990 + 250 * .99 + 1.5], atol=.1)


if __name__ == "__main__":
    unittest.main()
