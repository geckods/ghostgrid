import unittest

import numpy as np

from ghostgrid import street_settle as S


class Settle(unittest.TestCase):
    def test_a_known_displacement_is_found_and_ends_at_a_joint(self):
        rng = np.random.default_rng(1)
        parts = [(0.0, 480.0), (520.0, 1000.0)]
        true = lambda s: np.where(s < 500, .8 * np.sin(s / 150), -1.2)  # noqa: E731
        s = rng.uniform(0, 1000, 6000)
        run = rng.integers(0, 12, 6000)
        e = true(s) + rng.normal(0, .2, 12)[run] + rng.normal(0, .15, 6000)
        x = np.r_[np.arange(5, 475, 10.0), np.arange(525, 995, 10.0)]
        v, _, u = S.at(S.fit(s, e, run, parts, .4, 4.0, 4.0, 1.5), x)
        self.assertLess(np.median(np.abs(v - true(x))), .12)
        self.assertLess(np.abs(v - true(x)).max(), .35)
        self.assertTrue((u < .3).all())
        self.assertEqual(S.at(S.fit(s, e, run, parts, .4, 4.0, 4.0, 1.5), np.array([500.0]))[0][0], 0)

    def test_one_car_elsewhere_does_not_move_the_map(self):
        rng = np.random.default_rng(2)
        s, run = rng.uniform(0, 600, 4000), rng.integers(0, 10, 4000)
        e = .5 + rng.normal(0, .1, 4000) + np.where(run == 3, 3.0, 0)              # car 3 drives 3 m farther left than everybody else
        v = S.at(S.fit(s, e, run, [(0.0, 600.0)], .4, 4.0, 4.0, 1.5), np.arange(20, 580, 20.0))[0]
        self.assertLess(np.abs(v - .5).max(), .15)


if __name__ == "__main__":
    unittest.main()
