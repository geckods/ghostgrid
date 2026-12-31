"""The road from above, the tie between two frames, and cars seen only by the car behind."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import scene, street_merge, street_pairs, street_seen, street_tie, surface  # noqa: E402


class Surface(unittest.TestCase):
    def test_a_lap_that_lies_beside_the_others_is_found(self):
        rng = np.random.default_rng(1)
        from scipy.ndimage import gaussian_filter
        ref = 90 + 60 * gaussian_filter(rng.standard_normal((800, 360)), 2)
        off = surface.drift(np.roll(np.roll(ref, 4, 1), -6, 0), ref)
        np.testing.assert_allclose(off[:, 0], 4 * surface.CELL, atol=.01)
        np.testing.assert_allclose(off[:, 1], -6 * surface.CELL, atol=.001)

    def test_the_middle_of_laps_leaves_out_what_was_not_seen(self):
        laps = [np.full((5, 4, 3), v, np.uint8) for v in (10, 50, 60, 200)]
        laps[0][2] = 0
        m = surface.median(laps, least=4)
        self.assertEqual(int(m[0, 0, 0]), 50)
        self.assertEqual(int(m[2, 0, 0]), 0)


class Bends(unittest.TestCase):
    def test_a_drawing_whose_bend_lies_too_early_is_matched_bend_by_bend(self):
        t = np.linspace(0, 2 * np.pi, 20001)
        r = 200 + 25 * np.cos(3 * t) + 25 * np.cos(9 * t)       # bends of a street: radius down to 11 m
        p = np.column_stack([r * np.cos(t), r * np.sin(t)])
        way = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
        L = way[-1]
        n = int(L / 2)
        s = np.arange(n) * L / n
        at = lambda x: np.column_stack([np.interp(x % L, way, p[:, k]) for k in range(2)])  # noqa: E731
        true = 9 * np.sin(2 * np.pi * s / L)               # the match one starts from is up to 9 m off
        found = scene.along(at(s), L / n, at(np.arange(int(L)) * L / int(L)), L / int(L), (s - true) % L)
        self.assertLess(np.percentile(np.abs(found - true), 95), 2.0)


class Tie(unittest.TestCase):
    def test_a_few_wrong_moments_do_not_bend_the_lap(self):
        rng, L = np.random.default_rng(0), 1000.0
        r = L / 2 / np.pi
        def point_at(s, d):  # a round circuit
            a = np.asarray(s) / r
            return np.column_stack([(r - d) * np.cos(a), (r - d) * np.sin(a)])
        s = rng.uniform(0, L, 40000)
        s = s[(s < 500) | (s > 550) | (rng.random(len(s)) < .12)]
        wrong = (s > 500) & (s < 550)
        d = rng.normal(0, 1, len(s))
        R = np.zeros((len(s), 6))
        R[:, 2], R[:, 3], R[:, 4], R[:, 5] = s, d, s + 1, d + .5 + 4 * wrong
        at = np.arange(0, L, 1.0)
        old, new = street_tie.fit(R, L, L), street_tie.fit(R, L, L, point_at(at + 1, 0 * at + .5), point_at)
        k = (new["grid"] > 505) & (new["grid"] < 545)
        self.assertLess(np.abs(new["side"] - .5).max(), .1)
        self.assertFalse(new["used"][k].any())
        self.assertGreater(np.abs(old["side"][k] - .5).max(), 2)


class Seen(unittest.TestCase):
    def setUp(self):
        t = np.arange(0, 20, .1)
        car = lambda s, d, basis: dict(t=t, s=s, d=d, yaw=0 * t, basis=np.array([basis] * len(t), object), cam=0 * t.astype(int))  # noqa: E731
        self.t = t
        self.tabs = {"AAA": car(50 * t, 0 * t, "measured"), "BBB": car(50 * t + 27, np.full(len(t), np.nan), "gap"), "CCC": car(50 * t + 60, 0 * t + 1, "measured")}
        q = np.arange(3, 9, .1)
        self.R = np.column_stack([q, 50 * q + 20, 0 * q - 2, 0 * q, 0 * q + 18])
        self.lost = {c: r["basis"] == "gap" for c, r in self.tabs.items()}

    def test_the_car_without_a_place_gets_the_sightings(self):
        f = street_seen.paths(self.R, self.tabs, list(self.tabs), 5000.0, self.lost)
        self.assertEqual(list(f), ["BBB"])
        i, s, d = street_seen.places(f["BBB"], self.tabs["BBB"], self.lost["BBB"])
        np.testing.assert_allclose(s, 50 * self.t[i] + 20, atol=.05)
        np.testing.assert_allclose(d, -2, atol=.01)
        self.assertGreater(self.t[i].min(), 2.9)                     # nothing where nobody saw it
        self.assertLess(self.t[i].max(), 9.1)

    def test_a_sighting_of_a_placed_car_is_not_given_to_another(self):
        R = self.R.copy()
        R[:, 1], R[:, 2] = 50 * R[:, 0] + 58, 1
        self.assertEqual(street_seen.paths(R, self.tabs, list(self.tabs), 5000.0, self.lost), {})

    def test_two_cars_without_a_place_close_together_stay_unknown(self):
        self.tabs["DDD"] = dict(self.tabs["BBB"], s=50 * self.t + 14)
        self.lost["DDD"] = self.lost["BBB"]
        self.assertEqual(street_seen.paths(self.R, self.tabs, list(self.tabs), 5000.0, self.lost), {})


class Pairs(unittest.TestCase):
    def test_one_sighting_per_car_and_picture(self):
        R = np.array([[1.0, 100, -3.0, 0, 20], [1.0, 101, 0.9, 0, 21], [1.1, 100, -3.0, 0, 20], [2.0, 100, -3.0, 0, 20], [2.0, 100.3, -2.6, 0, 20]])      # two cars side by side; one alone; one seen twice
        near, cost = np.ones((1, 5), bool), np.array([[.1, .9, .1, .1, .2]])
        self.assertEqual(street_seen.shared(near, cost, R).tolist(), [True, False, True, True, True])

    def test_a_wrong_distance_is_settled_between_the_two(self):
        rng, t = np.random.default_rng(3), np.arange(10, 20, .1)
        off = 2 * np.sin(t / 3)
        P = np.column_stack([t, 0 * t, 0 * t + 1, off - .2 + rng.normal(0, .3, len(t)), 0 * t + 10])
        P[::9, 3] += 5                                         # false ones
        found, bias = street_pairs.solve(P, 3)
        self.assertNotIn(2, found)
        moved = street_pairs.add(found, 1, t) - street_pairs.add(found, 0, t)
        self.assertLess(np.median(np.abs(moved + bias - off + .2)), .25)
        np.testing.assert_allclose(street_pairs.add(found, 1, np.array([0.0, 40.0])), 0, atol=1e-6)


class Merge(unittest.TestCase):
    def test_another_cars_view_is_the_last_choice(self):
        n = 40
        a = [dict(t_s=f"{i / 10}", dist_m=f"{100 + 5 * i}", lateral_offset_m="1.0", heading_rad="0", sigma_m=".35", basis="inferred", camera="other_car") for i in range(n)]
        b = [dict(dist_m=f"{100 + 5 * i}", lateral_offset_m="1.2" if i < 20 else "", heading_rad="0", sigma_m=".2", lateral_basis="measured" if i < 20 else "gap", route="track") for i in range(n)]
        g = np.arange(0, 1000, 5.0)
        m, _ = street_merge.merge(a, b, dict(grid=g, side=0 * g, along=0 * g, length=1000.0, feed=1000.0))
        self.assertEqual(set(m["source"][:20]), {"paint"})
        self.assertEqual(set(m["source"][20:]), {"other_car"})
        self.assertEqual(set(m["basis"][20:]), {"inferred"})


if __name__ == "__main__":
    unittest.main()
