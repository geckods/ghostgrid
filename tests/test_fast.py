"""The C fit must give what the Python fit gives, on a synthetic picture (no video needed)."""
import unittest

import numpy as np

from ghostgrid.centerline import Track
from ghostgrid.onboard import Camera, H, LineMap, W, car_mask, fit_frame, pose_axes, project


def scene():
    a = np.linspace(0, 2 * np.pi, 600, endpoint=False)
    track = Track(np.column_stack([400 * np.cos(a), 250 * np.sin(a)]))
    n = int(np.ceil(track.length))
    z = 2 * np.sin(np.arange(n) / 90)
    left = np.column_stack([np.full(n, 6.0), np.full(n, 6.3), z])
    right = np.column_stack([np.full(n, -6.0), np.full(n, -6.3), z - .1])
    return LineMap(track, left, right)


def picture(lmap, cam, x):
    """Road grey, everything outside the inner line edges white for 0.3 m."""
    img = np.full((H, W), 90, np.uint8)
    axes = pose_axes(lmap, cam, x)
    for side in (1, -1):
        for u in np.linspace(0, .3, 60):
            s = x[0] + np.geomspace(1, 70, 6000)
            p = lmap.track.point_at(s, lmap.at(side, s, 0) + side * u)
            q, _ = project(cam, axes, np.column_stack([p, lmap.at(side, s, 2)]))
            q = q[np.isfinite(q).all(1)].round().astype(int)
            q = q[(q[:, 0] >= 0) & (q[:, 0] < W) & (q[:, 1] >= 0) & (q[:, 1] < H)]
            img[q[:, 1], q[:, 0]] = 220
    return img


class FastFit(unittest.TestCase):
    def test_same_answer_as_python(self):
        from ghostgrid.fast import PARTS, Fitter
        lmap, cam, mask = scene(), Camera(926, .0043, 1.04, .355, .006), car_mask()
        fit = Fitter(lmap, cam, mask)
        sigma = np.array([4.0, 1.5, .06, .009, .009])
        for truth in ([300, 1.0, .02, .002, .001], [900, -2.5, -.04, 0, -.003]):
            img = picture(lmap, cam, truth)
            start = np.array(truth) + [1, .4, -.01, 0, 0]
            x, cov, obs, _, w = fit_frame(img, mask, cam, lmap, start, sigma, (36, 18, 9))
            row = fit.fit(img, start, sigma, (36, 18, 9))[0]
            self.assertEqual(row[PARTS["ok"]], 1)
            np.testing.assert_allclose(row[PARTS["x"]], x, atol=1e-4)
            np.testing.assert_allclose(row[PARTS["sd"]], np.sqrt(np.diag(cov)), rtol=1e-3)
            self.assertLess(abs(row[2] - truth[1]), .08)


if __name__ == "__main__":
    unittest.main()
