"""Session files and what is read from them: no videos, no network, no graphics card."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ghostgrid import circuits, rough_place, start_lights, street, street_regimes  # noqa: E402


class Sessions(unittest.TestCase):
    def test_every_session_file_is_usable(self):
        for name in circuits.names():
            with self.subTest(name):
                c = circuits.Circuit(name)
                self.assertEqual(c.name, name)
                self.assertEqual(len(set(c.codes)), len(c.codes))
                self.assertIn(c.facts["rough_place"], rough_place.KINDS)
                self.assertIn(c.main, c.laps)
                self.assertTrue(all(x[:3] in c.codes and int(x[3:]) > 0 for x in c.laps))
                self.assertTrue(all(b > a for a, b in c.spans))
                self.assertTrue(all(k in c.codes and 0 <= v < len(street.LENSES) for k, v in c.top.items()))

    def test_no_circuit_is_named_in_the_code_of_the_picture_map(self):
        root = Path(__file__).resolve().parents[1]
        for p in [*root.glob("ghostgrid/street*.py"), root / "ghostgrid/circuits.py", root / "ghostgrid/rough_place.py", *root.glob("scripts/street*.py"), root / "scripts/scene.py", root / "scripts/session.py"]:
            text = p.read_text()
            for word in ('"monaco"', '"austria"', "11299", "11315", "11377"):
                self.assertNotIn(word, text, p.name)

    def test_unknown_session_says_which_exist(self):
        with self.assertRaisesRegex(ValueError, "monaco"):
            circuits.Circuit("nowhere")

    def test_start_lights_are_only_given_when_cars_agree(self):
        def car(k, n=400):
            g = np.zeros(n)
            g[k] = 50
            return 1000, g
        dark = (1000, np.zeros(400))
        got, m = start_lights.together({**{f"A{i}": car(200 + i) for i in range(6)}, "B": dark})
        self.assertEqual(got["A3"], (1203, 50))
        self.assertEqual(got["B"], (m, 0))
        self.assertIsNone(start_lights.together({f"A{i}": car(50 * i + 20) for i in range(7)})[1])
        self.assertIsNone(start_lights.together({"A": car(200), "B": dark})[1])

    def test_camera_places_are_shared_unless_a_session_has_its_own(self):
        import json
        import tempfile
        from types import SimpleNamespace

        from ghostgrid import street_export
        with tempfile.TemporaryDirectory() as d:
            c = SimpleNamespace(work=Path(d))
            left, ahead, _ = street_export.offsets(c, "OCO")
            self.assertAlmostEqual(left[2], -.07)
            self.assertAlmostEqual(ahead[1], -2.2)
            self.assertAlmostEqual(left[3], .05)            # the camera looking back
            (Path(d) / "offsets.json").write_text(json.dumps(dict(all=dict(visor=.2))))
            self.assertTrue(np.isnan(street_export.offsets(c, "OCO")[0][3]))        # not in the session's own file: no place
            self.assertAlmostEqual(street_export.offsets(c, "OCO")[0][2], .2)

    def test_situations(self):
        t = np.arange(0, 100, .1)
        car = lambda ahead: dict(t_s=t, dist_m=50 * t + ahead, basis=np.full(len(t), "measured"))  # noqa: E731
        said = street_regimes.label(dict(A=car(0), B=car(3), C=car(300)), 5000.0, {"C": [(40, 50)]}, dict(start=[[-10, 10]], safety_car=[[60, 70]], stopped_race=[[90, 95]]))
        at = lambda c, s: said[c][int(s * 10)]  # noqa: E731
        self.assertEqual([at("A", s) for s in (5, 20, 65, 92, 97)], ["start", "side_by_side", "safety_car", "stopped_race", "side_by_side"])
        self.assertEqual([at("C", s) for s in (20, 45)], ["lone", "pit_lane"])


if __name__ == "__main__":
    unittest.main()
