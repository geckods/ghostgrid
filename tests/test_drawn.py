"""The camera that looks back: solving a pose from known places, the one way through several pictures, no picture lost between blocks."""
import unittest

import numpy as np

from ghostgrid import street_drawn as D

LENS = (1080.0, 640.5, 359.7, -.083)
R0 = np.array([[0, 1.0, 0], [0, 0, -1.0], [-1.0, 0, 0]])                     # looks back along -x, right in the picture is left of the car (+y)


def pixels(X, R, C):
    q = (X - C) @ R.T
    a = q[:, :2] / q[:, 2:]
    a = a * (1 + LENS[3] * np.sum(a * a, 1))[:, None]
    return np.column_stack([(a[:, 0] * LENS[0] + LENS[1]) * D.K - .5, (a[:, 1] * LENS[0] + LENS[2]) * D.K - D.TOP - .5])


def scene(n=200, seed=1):
    g = np.random.default_rng(seed)
    x = -g.uniform(5, 40, n)
    side = g.integers(0, 3, n)
    return np.column_stack([x, np.choose(side, [np.full(n, 6.0), np.full(n, -5.0), g.uniform(-5, 6, n)]), np.where(side < 2, g.uniform(0, 1.2, n), 0)]), side < 2


class Solve(unittest.TestCase):
    def test_finds_the_place_despite_wrong_points(self):
        X, wall = scene()
        C = np.array([2.0, .7, 1.1])
        xy = pixels(X, D._turned(R0, [0, 0, .03, 0, 0, 0]), C)
        xy[::4] += np.random.default_rng(2).normal(0, 200, xy[::4].shape)
        R, c, good, x, sure = D.solve(xy, X, wall, LENS, R0, np.array([0, 0, 1.1]), np.array([1.0, 0, 0]))
        self.assertLess(np.abs(c - C).max(), .03)
        self.assertGreater(good.mean(), .7)

    def test_wide_start(self):
        X, wall = scene()
        C = np.array([14.0, -1.5, 1.1])
        X[:, 0] += 14
        _, c, good, _, _ = D.solve(pixels(X, R0, C), X, wall, LENS, R0, np.array([0, 0, 1.1]), np.array([1.0, 0, 0]), rounds=D.WIDE)
        self.assertLess(np.abs(c - C).max(), .05)
        self.assertGreater(good.mean(), .95)


class Way(unittest.TestCase):
    def test_a_lone_wrong_place_is_left_out(self):
        t = np.arange(20) * .4
        cand = [(i, 2 + .1 * i, .5, 60) for i in range(20) if i != 9] + [(9, 17.0, -3.0, 60)]
        self.assertEqual(sorted(cand[k][0] for k in D.follow(t, 0 * t, cand)), [i for i in range(20) if i != 9])

    def test_blocks_lose_nothing(self):
        self.assertEqual(sum(D.blocks(iter(range(1000)), 150), []), list(range(1000)))


if __name__ == "__main__":
    unittest.main()
