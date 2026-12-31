import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import view  # noqa: E402


class Views(unittest.TestCase):
    def test_noise_and_flat_pictures_are_refused(self):
        v = view.default()
        self.assertEqual(v.kind(np.random.default_rng(0).uniform(0, 255, (36, 64)))[0], "unknown")
        self.assertEqual(v.kind(np.full((36, 64), 90.))[0], "unknown")

    def test_livery_brightness_does_not_matter(self):
        img = np.random.default_rng(1).uniform(40, 200, (36, 64))
        a, b = view.features(img), view.features(.8 * img)
        self.assertLess(np.abs(a - b).max(), .12)


if __name__ == "__main__":
    unittest.main()
