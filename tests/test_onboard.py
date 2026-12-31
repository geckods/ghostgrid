import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid.centerline import Track  # noqa: E402
from ghostgrid.onboard import H, W, Camera, LineMap, fit_frame, pose_axes, project  # noqa: E402
from ghostgrid.onboard_check import chord, flat_ground  # noqa: E402
from ghostgrid.onboard_merge import fill  # noqa: E402


def oval():
    a = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
    track = Track(np.column_stack([600 * np.cos(a), 600 * np.sin(a)]))
    n = int(track.length)
    flat = np.zeros(n)
    return LineMap(track, np.column_stack([flat + 5.5, flat + 5.75, flat]), np.column_stack([flat - 5.5, flat - 5.75, flat]))


def paint(lmap, cam, x):
    """A synthetic picture: grey road, white lines."""
    from PIL import Image, ImageDraw
    im = Image.new("L", (W, H), 110)
    dr, axes, s = ImageDraw.Draw(im), pose_axes(lmap, cam, x), x[0] + np.arange(0.5, 90, .5)
    for side in (1, -1):
        a, _ = project(cam, axes, lmap.edge_points(side, s, 0))
        b, _ = project(cam, axes, lmap.edge_points(side, s, 1))
        ok = np.isfinite(a).all(1) & np.isfinite(b).all(1)
        dr.polygon([tuple(p) for p in a[ok]] + [tuple(p) for p in b[ok][::-1]], fill=230)
    return np.array(im)


class Onboard(unittest.TestCase):
    def test_pose_is_recovered_from_a_drawn_picture(self):
        lmap, cam = oval(), Camera(f=926, k1=.0043, h=1.04, pitch=.355, roll=.006)
        nothing = np.zeros((H, W), bool)
        for d in (-3.5, 0.0, 2.8):
            true = np.array([500.0, d, .03, .004, -.003])
            img = paint(lmap, cam, true)
            x, cov, obs, _, _ = fit_frame(img, nothing, cam, lmap, [500, d + .5, .01, 0, 0], np.array([3, 1.5, .06, .009, .009]))
            self.assertIsNotNone(cov)
            self.assertEqual(set(obs[:, 0]), {1.0, -1.0})
            self.assertAlmostEqual(x[1], d, delta=.08)
            self.assertAlmostEqual(x[2], .03, delta=.01)

    def test_flat_ground_undoes_the_projection(self):
        lmap, cam = oval(), Camera(f=926, k1=0, h=1.04, pitch=.355, roll=.01)
        axes = pose_axes(lmap, cam, [100, 0, 0, 0, 0])
        o, fwd, left, _ = lmap.road_frame(100, 0)
        for z, y in ((4, 2), (9, -3)):
            px, _ = project(cam, axes, (o + z * fwd + y * left)[None])
            np.testing.assert_allclose(flat_ground(cam, *px[0]), (z, y), atol=1e-6)

    def test_chord_sign(self):
        self.assertAlmostEqual(chord(np.array([1.0, 2.0]), np.array([5.0, 2.0])), 2.0)
        self.assertAlmostEqual(chord(np.array([1.0, -2.0]), np.array([5.0, -2.0])), -2.0)

    def test_gaps_never_become_measured(self):
        def row(i, d=None):
            r = dict(t_s=i / 10, previous_model_offset_m="0.5", previous_model_basis="feed_line")
            if d is not None:
                r.update(lateral_offset_m=d, lateral_basis="measured", sigma_m=.3)
            return r
        rows = [row(0, 1.0)] + [row(i) for i in range(1, 5)] + [row(5, 2.0)] + [row(i) for i in range(6, 30)] + [row(30, 0.0)]
        fill(rows)
        self.assertEqual([r["lateral_basis"] for r in rows[1:5]], ["inferred"] * 4)
        self.assertAlmostEqual(rows[1]["lateral_offset_m"], 1.2)
        self.assertGreater(rows[2]["sigma_m"], .3)
        self.assertEqual({r["lateral_basis"] for r in rows[6:30]}, {"synthetic"})
        self.assertEqual(rows[10]["lateral_detail"], "previous_model:feed_line")


if __name__ == "__main__":
    unittest.main()
