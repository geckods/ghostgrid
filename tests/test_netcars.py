import unittest

import numpy as np

from ghostgrid import netcars
from ghostgrid.onboard import CX, CY, Camera


class TestMeasure(unittest.TestCase):
    def box(self, cam, z, left):
        """What the camera sees of a car whose box is WIDTH wide, tyres on a flat road."""
        cp, sp = np.cos(cam.pitch), np.sin(cam.pitch)
        depth = z * cp + (cam.h - .3) * sp
        x = [CX - (left + k * netcars.WIDTH / 2) * cam.f / depth for k in (1, -1)]
        b = (cam.h * cp - z * sp) / (z * cp + cam.h * sp)
        return x[0], CY, x[1], CY + b * cam.f

    def test_distance_and_side(self):
        cam = Camera(926, .0043, 1.0, .35, 0)
        for z in (6., 14., 30.):
            for left in (-3., 0., 2.):
                got = netcars.measure(self.box(cam, z, left), cam)
                np.testing.assert_allclose(got, (z, left, z), atol=1e-6)

    def test_a_billboard_is_refused(self):
        cam = Camera(926, .0043, 1.0, .35, 0)
        x0, _, x1, y1 = self.box(cam, 14., 0.)
        self.assertIsNone(netcars.plausible((x0, y1 - 20, x1, y1), cam))
        self.assertIsNotNone(netcars.plausible((x0, y1 - .6 * (x1 - x0), x1, y1), cam))


if __name__ == "__main__":
    unittest.main()
