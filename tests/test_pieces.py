"""Offline tests for the pure pieces. Run: python3 -m unittest discover -s tests -v"""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid.centerline import Track, fit_centerline  # noqa: E402
from ghostgrid.timeline import (backward_events, clean_samples, crossing_time,  # noqa: E402
                              find_holes, resample, retirement_time, unwrap)
from ghostgrid.transform import Similarity, fit_loops, fit_similarity  # noqa: E402


def circle(n=400, r=200.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def blob(n=500):
    """An asymmetric loop, so direction and start point are unambiguous."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    r = 300 + 90 * np.cos(a) + 50 * np.sin(2 * a) + 30 * np.cos(3 * a + 1)
    return np.column_stack([r * np.cos(a), r * np.sin(a)])


def rot(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


class TransformFit(unittest.TestCase):
    def test_recovers_rotation_scale_translation(self):
        truth = Similarity(0.1, rot(37), np.array([12.0, -5.0]))
        got = fit_similarity(blob(), truth.apply(blob()))
        self.assertAlmostEqual(got.scale, 0.1)
        self.assertAlmostEqual(got.angle_deg, 37)
        np.testing.assert_allclose(got.translation, [12, -5], atol=1e-9)
        self.assertFalse(got.mirrored)

    def test_detects_mirroring_and_can_forbid_it(self):
        flipped = blob() * [1, -1]
        self.assertTrue(fit_similarity(blob(), flipped).mirrored)
        self.assertFalse(fit_similarity(blob(), flipped, allow_mirror=False).mirrored)

    def test_loop_fit_without_known_start_or_direction(self):
        truth = Similarity(2.5, rot(-110), np.array([1000.0, 2000.0]))
        dst = np.roll(truth.apply(blob())[::-1], 123, axis=0)
        tf, rms, reverse = fit_loops(blob(), dst, n=250)
        self.assertLess(rms, 4.0)  # limited by the 250-point phase step
        self.assertTrue(reverse)
        self.assertAlmostEqual(tf.scale, 2.5, places=2)


class TrackGeometry(unittest.TestCase):
    def test_project_and_point_at_round_trip(self):
        track = Track(circle())
        pts = track.point_at(np.array([10.0, 500.0, 900.0]), np.array([3.0, -4.0, 0.0]))
        s, d = track.project(pts)
        np.testing.assert_allclose(s, [10, 500, 900], atol=0.2)
        np.testing.assert_allclose(d, [3, -4, 0], atol=0.02)

    def test_left_is_positive(self):
        s, d = Track(circle()).project(np.array([[195.0, 0.0]]))  # inside a CCW circle
        self.assertGreater(d[0], 0)

    def test_origin_can_be_moved(self):
        track = Track(circle())
        np.testing.assert_allclose(track.rotated_to(300).point_at(0.0), track.point_at(300.0), atol=0.05)

    def test_centerline_fit_ignores_outliers(self):
        rng = np.random.default_rng(1)
        a = rng.uniform(0, 2 * np.pi, 40000)
        r = 200 + rng.normal(0, 1.0, len(a))
        cloud = np.column_stack([r * np.cos(a), r * np.sin(a)])
        pit = 170 * np.column_stack([np.cos(a[:800] / 6), np.sin(a[:800] / 6)])
        track, stats = fit_centerline(np.vstack([cloud, pit]), circle(r=206))
        self.assertLess(np.abs(np.hypot(*track.xy.T) - 200).max(), 0.6)
        self.assertEqual(stats["rejected"], 800)
        self.assertAlmostEqual(stats["rms_m"], 1.0, delta=0.1)


class StartFinishWrap(unittest.TestCase):
    def test_forward_across_the_line(self):
        np.testing.assert_allclose(unwrap([990, 998, 5, 20], 1000), [-10, -2, 5, 20])

    def test_jitter_backwards_across_the_line_does_not_add_a_lap(self):
        np.testing.assert_allclose(unwrap([2, 998, 4], 1000), [2, -2, 4])

    def test_many_laps(self):
        dist = np.arange(0, 3500, 70.0)
        np.testing.assert_allclose(unwrap(dist % 1000, 1000), dist)

    def test_crossing_time_is_interpolated(self):
        t = np.arange(5.0)
        self.assertAlmostEqual(crossing_time(t, np.array([990, 995, 999, 1003, 1008.0]), 1000), 2.25)


class Interpolation(unittest.TestCase):
    def test_constant_speed_is_exact_on_irregular_samples(self):
        t = np.array([0, 0.3, 0.4, 0.95, 1.2, 1.9, 2.0])
        grid = np.arange(0, 2.01, 0.1)
        cum, off = resample(t, 50 * t, np.zeros(len(t)), grid)
        np.testing.assert_allclose(cum, 50 * grid, atol=1e-9)

    def test_never_reverses_on_monotone_input(self):
        t = np.arange(8) * 0.5
        dist = np.array([0, 1, 30, 31, 32, 90, 90, 90.0])
        cum, _ = resample(t, dist, dist * 0, np.linspace(0, 3.5, 200))
        self.assertGreaterEqual(np.diff(cum).min(), -1e-9)

    def test_interpolates_along_distance_not_chord(self):
        track = Track(circle())
        t = np.array([0.0, 0.9])
        cum, off = resample(t, np.array([0.0, 200.0]), np.zeros(2), np.array([0.45]))
        xy = track.point_at(cum, off)[0]
        self.assertAlmostEqual(float(np.hypot(*xy)), 200, delta=0.1)  # chord midpoint would be ~176


class Gaps(unittest.TestCase):
    def setUp(self):
        self.t = np.array([0, 0.5, 1.0, 4.0, 4.5])
        self.cum = 40 * self.t
        self.grid = np.arange(0, 6.01, 0.25)

    def test_hole_is_found(self):
        self.assertEqual(find_holes(self.t), [(1.0, 4.0)])

    def test_nothing_is_filled_inside_or_beyond(self):
        cum, off = resample(self.t, self.cum, self.cum * 0, self.grid)
        empty = ((self.grid > 1.0) & (self.grid < 4.0)) | (self.grid > 4.5)
        self.assertTrue(np.isnan(cum[empty]).all() and np.isnan(off[empty]).all())
        self.assertFalse(np.isnan(cum[~empty]).any())

    def test_crossing_inside_a_hole_is_unknown(self):
        cum, _ = resample(self.t, self.cum, self.cum * 0, self.grid)
        self.assertIsNone(crossing_time(self.grid, cum, 100.0))
        self.assertIsNotNone(crossing_time(self.grid, cum, 20.0))

    def test_zero_rows_and_window_are_counted(self):
        t = np.array([-5.0, 1, 2, 3, 99])
        xyz = np.array([[0, 0, 0], [1, 1, 1], [0, 0, 0], [2, 2, 2], [3, 3, 3.0]])
        kept, _, dropped = clean_samples(t, xyz, 0, 10)
        np.testing.assert_allclose(kept, [1, 3])
        self.assertEqual((dropped["zero_rows"], dropped["zero_rows_outside_window"],
                          dropped["outside_window"]), (1, 1, 1))

    def test_backwards_motion_is_reported_not_hidden(self):
        self.assertEqual(backward_events(np.array([0, 50, 30, 60, np.nan, 100, 98.0])), (1, 20.0))

    def test_retirement(self):
        t = np.arange(0, 200, 0.5)
        xy = np.column_stack([np.minimum(t, 60) * 10, t * 0])
        self.assertAlmostEqual(retirement_time(t, xy, 10.0), 58.0, delta=2.5)


if __name__ == "__main__":
    unittest.main()
