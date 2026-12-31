"""Clocks of the videos, and two cars in one place."""
import unittest

import numpy as np


class Clock(unittest.TestCase):
    def test_slow_clock_from_sightings_and_feed(self):
        from ghostgrid import street_clock as K
        rng, names = np.random.default_rng(2), ["AAA", "BBB", "CCC"]
        true = lambda i, t: np.array([0, .06, 0])[i] * np.sin(2 * np.pi * t / 1500)  # noqa: E731    s to add to the car's times
        t = np.sort(rng.uniform(0, 1500, 900))
        me, seen, v = rng.integers(0, 3, 900), rng.integers(1, 3, 900), rng.uniform(20, 70, 900)
        seen = (me + seen) % 3
        along = -v * (true(seen, t) - true(me, t)) + rng.normal(0, .8, 900)
        far = rng.uniform(6, 30, 900)
        e = np.column_stack([t, 0 * t, along, 0 * t, far, 0 * t, me, seen])
        q = np.arange(10, 1490, 2.5)
        feed = {c: np.column_stack([q, .1 * i + true(i, q) + rng.normal(0, .04, len(q))]) for i, c in enumerate(names)}      # any constant of its own
        W = dict(names=names, seen=e, v=v, speed=feed, position={}, laps={})
        d = K.solve(W)
        at = np.arange(d.shape[1]) * K.KNOT
        b = d[1] - (d[0] + d[2]) / 2
        self.assertLess(np.std((b - true(1, at))[2:-3]), .015)
        self.assertLess(K.mad(K.moved(W, d)), .6 * K.mad(along))

    def test_solid_cars_push_the_clocks_apart(self):
        """BBB follows AAA at 50 m/s, truly 7 m behind, but its video's clock is 0.1 s early: the tables put them into each other."""
        from ghostgrid import street_clock as K
        t = np.arange(6000) / 10
        one = lambda s: dict(t_s=t, dist_m=s, lateral_offset_m=0 * t, heading_rad=0 * t, basis=np.full(len(t), "measured"))  # noqa: E731
        apart = np.where((t > 200) & (t < 220), 20, 7)   # clearly apart for a moment: who is ahead is known
        C = K.contacts(dict(AAA=one(1000 + 50 * t), BBB=one(1000 + 50 * t - apart + 4)), 5000.0)
        self.assertTrue(len(C) and np.all(C[:, 4] == -1))
        W = dict(names=["AAA", "BBB"], seen=np.zeros((0, 8)), v=np.zeros(0), speed={}, position={}, laps={}, contacts=C)
        self.assertLess(np.median(C[:, 3]), 4)
        self.assertGreater(np.median(K.room(C, K.solve(W))), 5)

    def test_tables_on_a_corrected_clock(self):
        from ghostgrid import street_tie
        n = 40
        t = np.arange(n) / 10
        q = dict(t_s=t, x=50 * t, basis=np.array(["measured"] * 20 + ["gap"] + ["measured"] * 19))
        late = np.linspace(-.15, .15, n)
        r = street_tie.later(q, late, ())
        np.testing.assert_allclose(r["x"][3:-3], (50 * (t - late))[3:-3], atol=1e-3)
        self.assertIn("gap", r["basis"][19:22])
        self.assertTrue(np.all(street_tie.later(q, 0.0, ())["basis"] == q["basis"]))


class Overlap(unittest.TestCase):
    def tabs(self, along, side):
        n = 50
        one = lambda s, d: dict(t_s=np.arange(n) / 10, dist_m=s + 5.0 * np.arange(n), lateral_offset_m=np.full(n, d), heading_rad=np.zeros(n), basis=np.full(n, "measured"))  # noqa: E731
        return dict(AAA=one(980.0, 0.0), BBB=one(980.0 + along, side))

    def test_two_cars_in_one_place(self):
        from ghostgrid import overlap
        r = overlap.report(self.tabs(3.0, 1.0), 1000.0)
        self.assertEqual((r["overlapping_s"], r["side_by_side_s"], r["cases"]), (5.0, 5.0, 1))
        self.assertAlmostEqual(r["longest"][0][4], .9)
        self.assertEqual(set(overlap.marks(self.tabs(3.0, 1.0), 1000.0)["AAA"]), {"BBB"})
        self.assertEqual(overlap.report(self.tabs(3.0, 2.0), 1000.0)["overlapping_s"], 0)      # beside each other
        self.assertEqual(overlap.report(self.tabs(6.0, 0.0), 1000.0)["side_by_side_s"], 0)     # behind each other
        self.assertEqual(overlap.report(self.tabs(3.0, 1.0), 1000.0, dict(AAA=np.ones(50, bool), BBB=np.zeros(50, bool)))["overlapping_s"], 0)

    def test_turned_car_needs_more_room(self):
        from ghostgrid import overlap
        self.assertLess(overlap.depth(0.0, 2.2, 0.0, 0.0), 0)
        self.assertGreater(overlap.depth(0.0, 2.2, 0.0, .3), 0)


class Steady(unittest.TestCase):
    def test_a_slip_on_the_straight_is_undone(self):
        """Pictures of 2 s that are all 12 m too far forward agree with each other, but not with the distance driven."""
        from ghostgrid import street_steady as Y
        rng = np.random.default_rng(3)
        q = np.arange(0, 200, .25)
        v = 50 + 25 * np.sin(q / 6)
        way = lambda t: np.interp(t, np.arange(0, 200, .01), np.cumsum(np.interp(np.arange(0, 200, .01), q, v)) * .01)  # noqa: E731
        t = np.arange(1, 190, .2)
        slip = np.where((t > 100) & (t < 102), 12, 0)
        A = np.column_stack([t, way(t) * 1.02 + rng.normal(0, .3, len(t)) + slip])
        feed = (q + .3, v)                              # the feed comes 0.3 s late
        P = Y.pace(A)
        late = Y.delay(P, feed)
        self.assertAlmostEqual(late, .3, delta=.03)
        line = Y.scale(np.repeat(Y.stretch(P, feed, late, 3000.0), 20, 0), 3000.0)      # as if from many cars
        self.assertAlmostEqual(float(np.median(line[1])), 1.02, delta=.005)
        T, x = Y.path(A, feed, late, line, 3000.0, lambda m: np.interp(m, A[:, 0], A[:, 1]))
        e = np.interp(t, T, x) - way(t) * 1.02
        self.assertLess(np.abs(e).max(), 2.5)
        self.assertLess(np.median(np.abs(e)), .3)


class Frozen(unittest.TestCase):
    """The feed repeats an old speed with new times when telemetry drops out: LEC beside HAM in turn 6 of the first lap in Austria."""
    def test_a_repeated_reading_is_told_from_a_kept_speed(self):
        from ghostgrid import street_steady as Y
        t = np.arange(10) * .3
        braking = np.array([64, 62, 52, 52, 52, 52, 52, 39, 38, 38.])
        self.assertEqual(np.flatnonzero(Y.frozen(t, braking, 0 * t)).tolist(), [3, 4, 5, 6])
        self.assertFalse(Y.frozen(t, np.array([84, 85, 86, 86, 86, 86, 86, 75, 60, 50.]), 0 * t + 100).any())      # flat out, then the brakes
        self.assertFalse(Y.frozen(t, np.array([30, 22, 22, 22, 22, 22, 22, 26, 30, 34.]), 0 * t + 40).any())        # behind the pit limiter
        self.assertFalse(Y.frozen(t, np.array([64, 62, 60, 60, 60, 60, 60, 59, 58, 57.]), 0 * t + 50).any())        # ends without a jump

    def test_the_pictures_win_over_a_frozen_speed(self):
        from ghostgrid import street_steady as Y
        rng, T = np.random.default_rng(3), np.arange(0, 20, .01)
        v = np.interp(T, [0, 6, 8, 11, 14, 20], [64, 64, 40, 38, 55, 60])
        s = np.cumsum(v) * .01
        t = np.arange(0, 20, .27)
        q = np.interp(t, T, v)
        q[(t > 6.6) & (t < 9)] = np.interp(6.6, T, v)      # held, then a jump of some 15 m/s
        k = ~Y.frozen(t, q, 0 * t)
        self.assertLess(k.sum(), len(k))
        at = np.arange(.1, 19.8, .2)
        A = np.column_stack([at, np.interp(at, T, s) + rng.normal(0, .5, len(at))])
        far = [np.abs(x - np.interp(g, T, s)).max() for g, x in (Y.path(A, (t[w], q[w]), 0.0, (np.array([0, 9e3]), np.ones(2)), 9e3, lambda m: 0 * m) for w in (k | True, k))]
        self.assertGreater(far[0], 5)
        self.assertLess(far[1], 1.6)


class OffTheRoad(unittest.TestCase):
    def test_run_off_is_not_thrown_away(self):
        """The road's surface is only known on the road: a car ten metres beside it may seem half a metre too high, one on the road may not."""
        from ghostgrid import street_export

        class Road:
            def project(self, p):
                return p[:, 0], p[:, 1], p[:, 2]

            def heading(self, s):
                return 0 * s
        n = 60
        r = np.zeros((n, 19))
        r[:, 0], r[:, 2], r[:, 4], r[:, 14], r[:, 16] = np.arange(n) / 5, 10 * np.arange(n), 1.03, 100, 10 * np.arange(n)
        r[:, 5:14] = np.array([[0, -1, 0], [0, 0, -1], [1, 0, 0]], float).ravel()
        r[30:36, 3], r[30:36, 4] = 10, 1.5              # on the run-off
        r[45, 4] = 1.5                                  # on the road: a false place
        A = street_export.place(r, Road(), 1e6)
        self.assertEqual(len(A), n - 1)
        self.assertNotIn(45, np.round(A[:, 0] * 5))

    def test_the_grid_is_a_ruler(self):
        import tempfile
        from pathlib import Path
        from ghostgrid import street_check
        rng = np.random.default_rng(1)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "start.csv"
            p.write_text("car,t_s,dist_m,basis\n" + "".join(f"C{k:02d},{t},{-31.7 - 8 * k + e:.2f},measured\n" for k, e in enumerate(rng.normal(0, .3, 20)) if k != 7 for t in range(-20, -5)))
            r = street_check.ladder(p, 0.0)
            self.assertEqual(r["cars"], 19)
            self.assertAlmostEqual(r["spacing_m"], 8, delta=.05)
            self.assertLess(abs(r["scatter_m"] - .3), .2)
            self.assertIsNone(street_check.ladder(p, -30.0))

    def test_a_car_on_the_grid_has_one_place(self):
        from ghostgrid import street_export
        t = np.arange(-7, 3, .2)
        rng = np.random.default_rng(0)
        A = np.column_stack([t, np.where(t > 0, 25 * t ** 2 / 5, 0) - 100 + rng.normal(0, 1, len(t)), 0 * t + 3, 0 * t, 0 * t + 90, 0 * t + 1, 0 * t])
        B = street_export.standing(A, 0.0)
        self.assertEqual(np.std(B[B[:, 0] < .1, 1]), 0)
        self.assertLess(abs(B[0, 1] + 100), .6)
        np.testing.assert_array_equal(B[B[:, 0] > .1], A[A[:, 0] > .1])
        C = street_export.standing(A[(t < .1) | (t > .9)], 0.0)        # no picture when it matters: still there a moment after the lights
        np.testing.assert_allclose(C[C[:, 0] == street_export.REACT][0, 1:4], C[0, 1:4])
        self.assertTrue(np.all(street_export.standing(A[(t < -4.7) | (t > .1)], 0.0)[:, 0] > 0))     # two pictures do not tell


if __name__ == "__main__":
    unittest.main()
