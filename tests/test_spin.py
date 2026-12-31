"""Cars followed in their own pictures, and the map laid smoothly on the game's road."""
import csv
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import scene, street_export, street_map, street_spin  # noqa: E402


def ring(radius=200.0):
    n = int(2 * np.pi * radius)
    a = np.arange(n) / n * 2 * np.pi
    line = np.column_stack([radius * np.cos(a), radius * np.sin(a), 0 * a + 3])
    return street_map.Road(line, 2 * np.pi * radius, np.zeros(n), np.full(n, 6.0), np.full(n, -6.0))


class Spin(unittest.TestCase):
    def test_locked_wheels_do_not_stop_a_car(self):
        t = np.arange(0, 3, .02)
        v, true = street_spin.slides(t, np.where(t < 1, 40.0, 0.0))
        self.assertAlmostEqual(v[np.searchsorted(t, 2)], 40 - street_spin.BRAKE, delta=.6)
        self.assertTrue(true[:40].all() and not true[60:].any())

    def test_far_beside_the_road(self):
        road = ring()
        s, d = np.array([30.0, 400, 1100]), np.array([-45.0, 12, 0])
        h = road.heading(s)
        n = len(road.arc)
        p = np.column_stack([np.interp(s, road.arc, road.line[:n, k]) for k in range(3)]) + d[:, None] * np.column_stack([-np.sin(h), np.cos(h), 0 * h])
        S, D, _ = street_spin.exact(road, p, (s + 3, d + 1))
        np.testing.assert_allclose(S, s, atol=.1)
        np.testing.assert_allclose(D, d, atol=.1)

    def test_a_camera_that_looks_back(self):
        road = ring()
        row = street_spin._backward(road, 5.0, 100.0, 2.0, .1, (4, -2.0, 1.0))
        self.assertEqual((len(row), row[0], row[14]), (15, 5.0, 4))
        z = row[10:13]
        way = np.arctan2(-z[1], -z[0]) - road.heading(np.array([100.0]))[0]
        self.assertAlmostEqual(float(np.angle(np.exp(1j * way))), .1, delta=.01)
        r = row[4:13].reshape(3, 3)
        np.testing.assert_allclose(r @ r.T, np.eye(3), atol=1e-9)
        self.assertGreater(np.linalg.det(r), 0)
        s, d, _ = road.project(row[None, 1:4])
        self.assertAlmostEqual(float(d[0]), 2.0, delta=.05)

    def _lay(self, sure):
        road = ring()
        t = np.arange(0, 10, .02)
        s = np.interp(t, [0, 4, 10], [100, 160, 160])
        d = np.interp(t, [0, 2, 4, 10], [0, 0, -8, -8])
        turn = np.interp(t, [0, 2, 4, 10], [0, 0, 2 * np.pi * .9, 2 * np.pi * .9])
        h = road.heading(s)
        n = len(road.arc)
        p = np.column_stack([np.interp(s, road.arc, road.line[:n, k]) for k in range(3)]) + d[:, None] * np.column_stack([-np.sin(h), np.cos(h), 0 * h])
        rows = np.column_stack([t, p, h + turn, np.full(len(t), .3), np.ones(len(t)), np.ones(len(t))])
        k = np.arange(120) / 10
        r = dict(t=k, s=np.full(120, 100.0), d=np.zeros(120), yaw=np.zeros(120), basis=np.full(120, "gap", object), reason=np.full(120, "not_recognised", object),
                 cam=np.full(120, -1), sigma=np.full(120, np.nan), points=np.full(120, np.nan))
        with tempfile.TemporaryDirectory() as f:
            work = Path(f) / "map"
            (Path(f) / "spin").mkdir()
            np.savez(Path(f) / "spin" / "AAA_00000.npz", rows=rows, sure=np.array(sure))
            c = types.SimpleNamespace(work=work, facts={"spins": [{"car": "AAA", "from": 0, "to": 10}]})
            done = street_spin.lay(c, {"AAA": r}, road)
        return r, done

    def test_a_chain_in_the_tables(self):
        r, done = self._lay([1.0])
        self.assertEqual(done, {"AAA": 100})
        self.assertEqual(r["basis"][10], "measured")                                # a recognised picture
        self.assertEqual((r["basis"][50], r["cam"][50]), ("inferred", street_export.CAMERAS.index("own_motion")))
        self.assertEqual(r["basis"][110], "gap")                                    # nothing is made up after its end
        self.assertAlmostEqual(r["yaw"][80], 2 * np.pi * .9, delta=.02)             # a full turn stays a full turn
        self.assertAlmostEqual(r["d"][80], -8, delta=.3)
        self.assertAlmostEqual(r["s"][80], 160, delta=.3)


class Smooth(unittest.TestCase):
    def test_a_rough_tie_is_not_seen(self):
        road, rng = ring(), np.random.default_rng(0)
        rough = np.repeat(rng.normal(0, .05, 700), 2)                               # the tie turns its normals by some degrees every 2 m
        n = len(road.arc)

        def place(s, d):
            s, d = np.asarray(s, float) % road.length, np.broadcast_to(np.asarray(d, float), np.shape(s))
            h = road.heading(s) + rough[s.astype(int)]
            p = np.column_stack([np.interp(s, road.arc, road.line[:n, k], period=road.length) for k in range(2)])
            return (p + d[:, None] * np.column_stack([-np.sin(h), np.cos(h)])) * [1, -1]
        ease = scene.Eased(road, place)
        s = np.arange(20, 1200, .5)
        jerk = lambda p: np.abs(np.diff(p, 3, axis=0)).max()  # noqa: E731
        a, b = place(s, 0 * s + 8), ease(*ease.smooth(s, 0 * s + 8))
        self.assertLess(jerk(b), .1 * jerk(a))
        np.testing.assert_allclose(b, place(s, 0 * s) + 8 * (place(s, 0 * s) / -200.0), atol=.6)

    def test_a_line_in_pieces_is_driven_without_jolts(self):
        way = np.r_[np.linspace(0, 1, 160, endpoint=False), 1] * 2 * np.pi          # a circle of 40 m drawn in straight pieces of 1.6 m
        P = 40 * np.column_stack([np.cos(way), np.sin(way)])
        lap = np.hypot(*np.diff(P, axis=0).T).sum()

        def place(s, d):
            u = np.asarray(s, float) % lap / lap * 160
            i, f = np.minimum(u.astype(int), 159), (u % 1)[:, None]
            e = P[i + 1] - P[i]
            e /= np.hypot(*e.T)[:, None]
            return P[i] * (1 - f) + P[i + 1] * f + np.asarray(d)[:, None] * np.column_stack([-e[:, 1], e[:, 0]])
        r, s = scene.Rounded(place, lap), np.arange(0, 2 * lap, .5)
        jerk = lambda p: np.abs(np.diff(p, 3, axis=0)).max()  # noqa: E731
        self.assertLess(jerk(r(s, 0 * s + 5)), .05 * jerk(place(s, 0 * s + 5)))
        self.assertLess(r.moved.max(), .1)
        np.testing.assert_allclose(np.hypot(*r(s, 0 * s + 5).T), 35, atol=.15)

    def test_joint_of_a_single_map(self):
        text = (Path(__file__).resolve().parents[1] / "sessions" / "monaco.json").read_text()
        import json
        self.assertEqual(json.loads(text)["map_joints"], [[1229, 1252]])

    def test_white_lines_say_how_far_away_they_are(self):
        from ghostgrid import street_lines
        high, horizon, f = 1.0, 350.0, 900.0                                       # any lens must do
        for right, left in ((3.0, 7.5), (5.5, 5.5)):                               # m from the camera to the lines
            I = np.full((720, 1280, 3), 120.0)
            y, x = np.mgrid[0:720, 0:1280]
            below = np.maximum(y - horizon, .01)
            side = (x - 640) * high / below                                        # m to the right in the picture, on the ground
            grass = (side < -right) | (side > left)                                # it looks back: the picture's left is the car's right
            I[grass & (y > horizon)] = 60, 110, 50
            I[(np.abs(side + right) * f / (f * high / below) < 2.5) | (np.abs(side - left) * f / (f * high / below) < 2.5)] = 235
            l, r = street_lines.line(I, True), street_lines.line(I, False)
            self.assertAlmostEqual(high / abs(l[0]), right, delta=.1)
            self.assertAlmostEqual(high / abs(r[0]), left, delta=.25)
        self.assertIsNone(street_lines.line(np.full((720, 1280, 3), 120.0), True))


if __name__ == "__main__":
    unittest.main()
