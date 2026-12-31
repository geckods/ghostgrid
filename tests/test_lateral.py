"""Offline tests for the lateral model's pure pieces."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid.lateral import (CAR_LENGTH, SEPARATION, close_breaks, find_episodes,  # noqa: E402
                             make_consistent, runs, solve_offsets, taper, wrap)


def ep(left, right, start, end, source="guessed"):
    return dict(left=left, right=right, start=start, end=end, side_source=source, side_note="")


class Episodes(unittest.TestCase):
    def test_a_pass_is_found_with_its_direction(self):
        gap = np.linspace(-30, 30, 121)  # first car starts behind and ends ahead
        found = find_episodes(gap)
        self.assertEqual(len(found), 1)
        self.assertTrue(found[0]["passed"])
        self.assertEqual((found[0]["before"], found[0]["after"]), (-1, 1))
        self.assertTrue(np.all(np.abs(gap[found[0]["start"]:found[0]["end"]]) < CAR_LENGTH))

    def test_following_closely_is_not_alongside(self):
        self.assertEqual(find_episodes(np.full(100, 7.0)), [])
        self.assertEqual(find_episodes(np.full(100, 4.5)), [])  # inside noise, never close

    def test_gap_wraps_so_lapping_counts(self):
        self.assertAlmostEqual(wrap(4290.0 + 3, 4290.0), 3)
        self.assertAlmostEqual(wrap(4288.0, 4290.0), -2)

    def test_short_breaks_are_joined_long_ones_kept(self):
        mask = np.array([1, 0, 0, 1, 0, 0, 0, 0, 1], bool)
        self.assertEqual(runs(close_breaks(mask, 2)), [(0, 4), (8, 9)])


class Placement(unittest.TestCase):
    def solve(self, target, pairs, lo=-6.0, hi=6.0):
        target = np.array(target, float)
        return solve_offsets(target, np.full(target.shape, lo), np.full(target.shape, hi), pairs)

    def test_pair_is_separated_and_mover_moves_most(self):
        x = self.solve(np.zeros((2, 5)), [(0, 1, 0, 5, np.full(5, SEPARATION), 0.75)])
        np.testing.assert_allclose(x[0] - x[1], SEPARATION)
        np.testing.assert_allclose(x[0], 0.75 * SEPARATION)

    def test_cars_with_no_evidence_are_not_moved(self):
        x = self.solve(np.zeros((3, 5)), [(0, 1, 1, 3, np.full(2, SEPARATION), 0.5)])
        self.assertTrue(np.all(x[2] == 0))
        self.assertTrue(np.all(x[:, [0, 3, 4]] == 0))

    def test_edge_pushes_the_other_car_over(self):
        x = self.solve(np.zeros((2, 1)), [(0, 1, 0, 1, np.array([SEPARATION]), 0.75)], hi=0.5)
        self.assertAlmostEqual(x[0, 0], 0.5, places=3)
        self.assertAlmostEqual(x[1, 0], 0.5 - SEPARATION, places=3)

    def test_three_abreast(self):
        sep = np.array([SEPARATION])
        x = self.solve(np.zeros((3, 1)), [(0, 1, 0, 1, sep, 0.5), (1, 2, 0, 1, sep, 0.5)])
        self.assertGreater(x[0, 0] - x[1, 0], SEPARATION - 0.01)
        self.assertGreater(x[1, 0] - x[2, 0], SEPARATION - 0.01)

    def test_taper_is_full_inside_and_zero_far_away(self):
        w = taper(100, 40, 50, 20)
        self.assertTrue(np.all(w[40:50] == 1))
        self.assertTrue(np.all(w[:20] == 0) and np.all(w[70:] == 0))
        self.assertTrue(np.all(np.diff(w[:41]) >= 0))


class Sides(unittest.TestCase):
    def test_guess_yields_to_a_reported_neighbour(self):
        guess, report = ep("A", "B", 0, 30), ep("B", "A", 35, 60, "reported")
        make_consistent([guess, report], 20)
        self.assertEqual((guess["left"], report["left"]), ("B", "B"))

    def test_no_circular_order(self):
        third = ep("C", "A", 10, 20)
        make_consistent([ep("A", "B", 0, 20), ep("B", "C", 5, 20), third], 5)
        self.assertEqual((third["left"], third["right"]), ("A", "C"))

    def test_separate_moments_may_use_different_sides(self):
        later = ep("B", "A", 200, 220)
        make_consistent([ep("A", "B", 0, 20), later], 20)
        self.assertEqual(later["left"], "B")


if __name__ == "__main__":
    unittest.main()
