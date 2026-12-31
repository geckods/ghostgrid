"""The road as a drawing: where a line and a kerb run is kept, nothing of the picture itself."""
import unittest

import numpy as np

from ghostgrid import drawn_road as D


class Drawing(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        im = np.full((1200, 360, 4), 100, np.uint8)
        im[..., :3] += rng.integers(0, 6, (1200, 360, 1), np.uint8)
        im[..., 3] = 255
        im[:, :20, 3] = 0
        im[:, 120:123, :3] = 220                                 # a white line
        for k in range(0, 1200, 40):                             # a kerb: 1 m red, 1 m white
            im[k:k + 20, 300:320, :3], im[k + 20:k + 40, 300:320, :3] = (190, 50, 50), (225, 225, 225)
        im[500:600, 180:240, :3] = (40, 90, 220)                 # an advert, or a car
        self.im, self.out = im, D.draw(im, .05)

    def test_line_and_kerb_are_where_they_were(self):
        o = self.out[100:1100].astype(int)
        self.assertGreater(np.mean(o[:, 121, :3].min(1) > 170), .95)
        self.assertLess(np.mean(o[:, 128, :3].min(1) > 170), .02)
        red = o[:, 310, 0] > 1.8 * o[:, 310, 1]
        self.assertTrue(.35 < red.mean() < .65)

    def test_nothing_else_of_the_picture_is_left(self):
        patch = self.out[510:590, 190:230, :3].astype(int)
        self.assertLess(np.ptp(patch.reshape(-1, 3).mean(0)), 8)       # grey, not blue
        self.assertTrue((self.out[..., 3] == self.im[..., 3]).all())

    def test_the_brightness_of_the_picture_does_not_come_through(self):
        other = self.im.copy()
        other[700:760, 40:100, :3] = 60                          # a shadow
        self.assertTrue((D.draw(other, .05)[690:770, 40:100] == self.out[690:770, 40:100]).all())


if __name__ == "__main__":
    unittest.main()
