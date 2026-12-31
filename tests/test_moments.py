"""Scenes of any seconds of the race, and the circuit built from our own map."""
import csv
import json
import lzma
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import own_track, scene, street_export, street_map, street_steady  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
COLUMNS = "t_s lap s_m dist_m lateral_offset_m basis sigma_m heading_rad speed_mps situation".split()


def ring(radius=200.0):
    n = int(2 * np.pi * radius)
    a = np.arange(n) / n * 2 * np.pi
    line = np.column_stack([radius * np.cos(a), radius * np.sin(a), 0 * a + 3])
    return street_map.Road(line, 2 * np.pi * radius, np.zeros(n), np.full(n, 6.0), np.full(n, -6.0))


def table(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)


class Moments(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d, self.road = Path(self.dir.name), ring()
        self.own, self.lap = own_track.Own(self.road), self.road.length

    def tearDown(self):
        self.dir.cleanup()

    def scene(self, codes, a=500.0, b=510.0):
        return scene.moment(self.d, codes, self.own, self.own, a, b, self.lap, self.own.height, log=lambda *q, **k: None)

    def test_left_is_left_and_the_measured_heading_is_drawn(self):
        t = np.round(np.arange(480, 520, .1), 1)
        table(self.d / "AAA.csv", [(x, 1, 0, 20 * (x - 480), 2.0, "measured", .1, .1, 20, "") for x in t])
        c = self.scene(["AAA"])["AAA"]
        self.assertTrue(np.allclose(np.hypot(c["x"], c["z"]), 198, atol=.1))            # the ring turns left: left is inside
        self.assertTrue(np.allclose(c["y"], 3, atol=.05))
        path = np.unwrap(np.arctan2(np.gradient(c["x"]), np.gradient(c["z"])))
        self.assertTrue(np.allclose((c["yaw"] - path)[20:-20] % (2 * np.pi), .1, atol=.01))      # .1 rad to the left of where it goes

    def test_a_crashed_car_stays_a_ghost_where_the_speed_channel_ends(self):
        t = np.round(np.arange(480, 505.05, .1), 1)
        rows = [(x, 1, 0, 20 * (x - 480), 0.0, "measured", .1, .2, 20, "") if x < 504 else (x, 1, 0, 480 + 20 * (min(x, 504.5) - 504), "", "gap", "", "", "", "") for x in t]
        table(self.d / "AAA.csv", rows)
        c = self.scene(["AAA"])["AAA"]
        end = len(c["s"]) - 1
        self.assertAlmostEqual(c["s"][end], 480 + 10 * np.cos(.2), delta=1.0)
        self.assertAlmostEqual(c["d"][end], 10 * np.sin(.2), delta=.6)
        self.assertEqual(c["basis"][end], 0)
        self.assertEqual(c["basis"][50], 1)

    def test_cars_out_before_are_not_there(self):
        table(self.d / "AAA.csv", [(x, 1, 0, 1, 0, "measured", .1, 0, 0, "") for x in np.arange(480, 499, .1)])
        self.assertEqual(self.scene(["AAA"]), {})

    def test_roofs_cover_the_outline(self):
        p = np.array([[0, 0], [10, 0], [10, 10], [6, 10], [6, 4], [4, 4], [4, 10], [0, 10.0]])
        area = sum(abs(np.cross(p[b] - p[a], p[c] - p[a])) / 2 for a, b, c in own_track.ears(p))
        self.assertAlmostEqual(area, 88)

    def test_the_list_is_five_a_race(self):
        m = json.loads((Path(__file__).resolve().parents[1] / "data" / "moments.json").read_text())
        for r in ("monaco", "austria", "azerbaijan"):
            self.assertEqual(sum(q["race"] == r for q in m["moments"]), 5)
        for q in m["moments"]:
            self.assertTrue(q["what"] and q["why"] and q["source"] and q["t_s"][0] < q["t_s"][1])


class Carried(unittest.TestCase):
    """A car without a picture of its own after some moment: the feed's place, corrected by what it is off by at the same place on other laps."""

    def test_the_error_that_comes_back_every_lap_is_taken_off(self):
        import numpy as np
        from ghostgrid.street_export import carried
        L, t = 5000.0, np.arange(0, 600, .1)
        true = 60 * t
        feed = true - 40 * np.sin(2 * np.pi * true / L) + 7
        seen = t < 430
        A = np.column_stack([t[seen], true[seen]])
        x = carried(t, feed, A, feed[seen], L)
        self.assertLess(np.abs(x - true)[t > 440].max(), 2.5)                      # the last error alone, kept: up to 80 m
        self.assertGreater(np.abs(feed + (A[-1, 1] - feed[seen][-1]) - true)[t > 440].max(), 30)

    def test_with_few_laps_the_last_error_is_kept(self):
        import numpy as np
        from ghostgrid.street_export import carried
        t = np.arange(0, 100, .1)
        x = carried(t, 60 * t - 5, np.column_stack([t[:600], 60 * t[:600]]), 60 * t[:600] - 5, 5000.0)
        self.assertLess(np.abs(x - 60 * t).max(), 1e-6)

    def test_no_car_gets_farther_sideways_than_it_drove(self):
        s, d = np.r_[np.arange(0, 60, 2.0), np.full(60, 60.0) + np.arange(60) * .02, np.arange(62, 160, 2.0)], np.zeros(139)
        d[50:58] = np.linspace(-9, -13, 8)                     # false matches while the car stands
        d[100:] = np.linspace(0, 9, 39)                       # a real change of line at speed
        w = street_export.farther(s, d, np.ones(139, bool))
        self.assertEqual(list(np.flatnonzero(w)), list(range(50, 58)))

    def test_after_a_spin_nothing_counts_until_the_car_drives_again(self):
        t = np.arange(0, 30, .1)
        yaw, speed, known = np.where(t > 9.5, -.8, 0) * (t < 10), np.interp(t, [0, 10, 12, 20, 25], [30, 8, 3, 3, 40]), (t < 10) | (t > 13)
        w = street_export.turned(t, known, yaw, speed)
        self.assertTrue(w[(t > 13.05) & (t < 21)].all())
        self.assertFalse(w[(t < 10) | (t > 22)].any())
        self.assertFalse(street_export.turned(t, known, 0 * yaw, speed).any())


class Detour(unittest.TestCase):
    def test_an_escape_road_does_not_move_the_places_before_and_after(self):
        """PIA at Baku's first corner: 60 m into the escape road and back while the place along the road stood still."""
        t = np.arange(0, 60, .1)
        v = np.interp(t, [0, 20, 24, 34, 38, 60], [80, 80, 12, 12, 60, 60])
        s = np.cumsum(np.where((t > 24) & (t < 34), 0, v)) * .1
        seen = (t < 24) | (t > 33)
        A = np.column_stack([t, s])[seen]
        g = np.arange(0, 6000, 25.0)
        free = street_steady.detours(A, (t, v), 0.0)
        self.assertEqual(len(free), 1)
        q, x = street_steady.path(A, (t, v), 0.0, (g, np.ones(len(g))), 6000.0, lambda m: np.interp(m, t, s), free=free)
        self.assertLess(np.abs(np.interp(t, q, x) - s).max(), 4.0)
        v2 = np.where((t > 24) & (t < 34), 12, v)
        self.assertEqual(street_steady.detours(np.column_stack([t, np.cumsum(v2) * .1])[seen], (t, v2), 0.0), [])


@unittest.skipUnless((ROOT / "dataset" / "austria_2026_race_pointmap").exists(), "needs the tables")
class Dead(unittest.TestCase):
    def test_a_car_whose_feed_died_does_not_drive_on(self):
        """SAI in Austria: the feed holds 52 m/s to the end of the race; the car stood beside the pit wall from 1744 s on."""
        with lzma.open(ROOT / "dataset" / "austria_2026_race_pointmap" / "SAI.csv.xz", "rt") as f:
            s = {float(r["t_s"]): float(r["dist_m"]) for r in csv.DictReader(f) if r["dist_m"] and float(r["t_s"]) > 1735}
        self.assertLess(abs(s[1800.0] - s[1746.0]), 5)
        self.assertTrue(200 < s[1746.0] - s[1736.0] < 260)          # start line and grid boxes in the picture: 234 m


@unittest.skipUnless((ROOT / "dataset" / "austria_2026_race_pointmap").exists(), "needs the tables")
class Start(unittest.TestCase):
    def test_no_car_jumps_when_the_race_clock_starts(self):
        """The seconds before t = 0 and the tables from t = 0 on are two files; a car stood in its grid slot in one and 12 to 34 m further in the other."""
        for race in ("monaco", "austria", "azerbaijan"):
            folder, last = ROOT / "dataset" / f"{race}_2026_race_pointmap", {}
            with lzma.open(folder / "start.csv.xz", "rt") as f:
                for r in csv.DictReader(f):
                    last[r["car"]] = float(r["dist_m"])
            for car, x in last.items():
                with lzma.open(folder / f"{car}.csv.xz", "rt") as f:
                    self.assertLess(abs(float(next(csv.DictReader(f))["dist_m"]) - x), 3.0, (race, car))


if __name__ == "__main__":
    unittest.main()
