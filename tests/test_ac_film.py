"""The replay file says for every car and row exactly what the scene says; models written and patched read back the same."""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ghostgrid import ac_film, kn5  # noqa: E402


def scene_files(folder, n=100):
    t = np.arange(n) / 25
    F = np.zeros((2, n, 10), "<f4")
    for c in range(2):
        a = .02 * t * (c + 1) + 3.1                       # a slow bend through the jump of the angle at pi
        F[c, :, 0], F[c, :, 1], F[c, :, 2] = 300 + 40 * t, 5 + .1 * t, -200 + 3 * t ** 2 + 4 * c
        F[c, :, 3], F[c, :, 4], F[c, :, 5] = np.angle(np.exp(1j * a)), .03, -.02
        F[c, :, 6], F[c, :, 7], F[c, :, 9] = 40, 40 * t - 10 * c, 1
    F[1, 40:60, 9] = 0
    (folder / "cars.bin").write_bytes(F.tobytes())
    team = dict(team="A", tag="#F47600", body="#f06a00", trim="#15171a", number=1)
    (folder / "cars.json").write_text(json.dumps(dict(codes=["AAA", "BBB"], rate=25, start=-1.0, lap=4000.0, end=[3, 3], first=0, tv=[], teams=dict(AAA=team, BBB=team))))
    (folder / "cuts.json").write_text(json.dumps([[-9, "chase", 1, {}], [1, "real", "BBB"]]))


def template(path, wings=9, things=2, rows=10):
    S = lambda v: struct.pack("<I", len(v)) + v.encode()  # noqa: E731
    b = struct.pack("<Id", 16, 30) + S("clear") + S("ring") + S("gp") + struct.pack("<4I", 1, rows, rows, things) + bytes(rows * (4 + 12 * things))
    b += S("car") + S("x") + S("") + S("") + S("skin") + struct.pack("<2I", rows, wings) + bytes(rows * (276 + 4 * wings) + 4) + struct.pack("<6I", 1, 0, 0, 0, 0, 0)
    path.write_bytes(b)


class Film(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.d = Path(self.dir.name)
        scene_files(self.d)
        self.s = ac_film.Scene(self.d)

    def tearDown(self):
        self.dir.cleanup()

    def test_replay_has_every_car_where_the_scene_has_it(self):
        template(self.d / "t")
        ac_film.write_replay(self.d / "r", self.s, self.d / "t", dict(AAA="a", BBB="b"), sun=32)
        b, n, p = (self.d / "r").read_bytes(), len(self.s.t), 12

        def text():
            nonlocal p
            k = struct.unpack_from("<I", b, p)[0]
            p += 4 + k
            return b[p - k:p].decode()
        self.assertEqual([text(), text(), text()], ["clear", "ring", "gp"])
        self.assertEqual(struct.unpack_from("<4I", b, p), (2, n, n, 2))
        p += 16
        self.assertEqual(np.frombuffer(b, "<f2", 2, p)[1], 32)
        p += n * 28
        for c, code in enumerate(("AAA", "BBB")):
            self.assertEqual([text() for _ in range(5)][1], code)
            m, w = struct.unpack_from("<2I", b, p)
            size = 276 + 4 * w
            A = np.frombuffer(b, np.uint8, size * (n - 1), p + 28).reshape(-1, size)
            body, turn = A[:, :12].copy().view("<f4"), Rotation.from_euler("YXZ", -A[:, 12:18].copy().view("<f2").astype(float))
            np.testing.assert_allclose(body - turn.apply(np.tile(ac_film.ORIGIN, (n - 1, 1))), self.s.F[c, :-1, :3], atol=3e-3)
            wheel = A[:, 92:104].copy().view("<f4") - self.s.F[c, :-1, :3]
            np.testing.assert_allclose(turn.inv().apply(wheel), np.tile(ac_film.HUBS[0], (n - 1, 1)), atol=5e-3)
            hub = (turn.inv() * Rotation.from_euler("YXZ", -A[:, 68:74].copy().view("<f2").astype(float))).as_euler("YXZ")[:, 0]
            self.assertTrue((hub[5:-5] > 0).all())        # the bend goes left: so do the front wheels,
            self.assertTrue((A[5:-5, 212:214].copy().view("<f2") < 0).all())    # and the steering wheel, which the game counts to the other side
            p += 8 + m * size + 4
        self.assertEqual(len(b) - p, 4 + 2 * 20)          # nothing is left over but the order of the cars

    def test_places_come_from_the_scene_and_gaps_stay_gaps(self):
        F = np.fromfile(self.d / "cars.bin", "<f4").reshape(2, -1, 10)
        np.testing.assert_allclose(self.s.F[:, ::2, :3], F[:, :self.s.F[:, ::2].shape[1], :3], atol=1e-4)
        self.assertTrue((self.s.known[1, 82:118] == 0).all() and (self.s.known[0] == 1).all())

    def test_onboard_view_rides_with_the_car(self):
        cam = ac_film.Cameras(self.s)
        for t in (0., 1.5, 2.5):
            v, i = cam.view("real", 1, t), self.s.row(t)
            own = self.s.rotation(1)[i].inv().apply(v["at"] - self.s.F[1, i, :3])
            self.assertLess(np.abs(own[[0, 2]] - [0, -.15]).max(), .05)
        self.assertEqual((cam.film(1.2)["kind"], cam.film(1.2)["car"], cam.film(0)["kind"]), ("real", 1, "chase"))

    def test_trackside_camera_stands_still_and_holds_its_cars(self):
        at = [330., 15., -230.]
        cuts = [[-9, "feed", 1, dict(set="A", camera=0, cars=[1, 2])], [1.5, "feed", 2, dict(set="A", camera=0)]]
        cam = ac_film.Cameras(self.s, cuts, sets=dict(A=[dict(at=at)]))
        words, first = ac_film.Words(self.s), cam.film(-.5)["car"]
        for t in np.arange(-.9, 1.5, .1):
            v = cam.film(t)
            np.testing.assert_allclose(v["at"], at)
            self.assertEqual(v["car"], first)             # chosen at the cut, kept until the next one
            x, y, far = words.seen(v)[first]
            self.assertTrue(300 < x < 1770 and 100 < y < 980 and far > 0, (t, x, y, far))
            self.assertTrue(1.4 < v["fov"] < 50.1)
        self.assertNotEqual(cam.film(1.6)["car"], first)

    def test_broadcast_camera_goes_through_its_solved_views(self):
        path = [[10. * k, -k, .5, 4. * 1.5 ** k, 100. + k, 5., 2. * k] for k in range(5)]
        cam = ac_film.Cameras(self.s, [[-9, "broadcast", 1, dict(at=[0, 0, 0], since=0., every=.5, path=path, hide=["fence"])], [1.2, "broadcast", 1, dict(at=[7, 8, 9], since=1., every=.5, path=[q[:4] for q in path])]])
        for k, q in enumerate(path[:3]):
            v = cam.film(.5 * k)
            np.testing.assert_allclose(v["at"], q[4:], atol=1e-6)
            self.assertAlmostEqual(v["fov"], q[3], places=6)
            self.assertAlmostEqual(np.degrees(np.arctan2(v["look"][0], v["look"][2])), q[0], places=6)
            self.assertAlmostEqual(np.degrees(np.arcsin(v["look"][1])), q[1], places=6)
        self.assertEqual((v["hide"], round(np.degrees(v["roll"]), 6)), (["fence"], .5))
        self.assertAlmostEqual(cam.film(.25)["at"][0], 100.5, places=6)         # it travels in between
        self.assertEqual((cam.film(1.3)["at"].tolist(), cam.film(1.3)["hide"]), ([7, 8, 9], []))
        self.assertAlmostEqual(cam.film(99)["fov"], path[-1][3], places=6)      # after the last view it stays

    def test_broadcast_cameras_are_well_formed(self):
        for p in (Path(__file__).resolve().parents[1] / "web").glob("broadcast_*.json"):
            cuts = json.loads(p.read_text())
            when = [q[0] for q in cuts]
            self.assertTrue(when == sorted(set(when)) and when[0] < -4, p.name)
            for (a, kind, _, o), b in zip(cuts, when[1:] + [None]):
                q = np.array([r[:4] for r in o["path"]])
                self.assertEqual((kind, len({len(r) for r in o["path"]})), ("broadcast", 1))
                self.assertTrue(o["since"] <= max(a, -4) + .5 and (b is None or o["since"] + o["every"] * (len(q) - 1) > b - .1), (p.name, a))
                self.assertTrue((q[:, 3] > 1).all() and (q[:, 3] < 60).all() and np.abs(q[:, 1:3]).max() < 30, (p.name, a))
                self.assertLess(np.abs(np.diff(q[:, 0])).max(), 25, (p.name, a))                        # no jump by a whole turn

    def test_cut_lists_of_the_trackside_films_are_well_formed(self):
        for p in (Path(__file__).resolve().parents[1] / "web").glob("feed_*.json"):
            cuts = json.loads(p.read_text())
            when = [q[0] for q in cuts]
            self.assertTrue(when == sorted(set(when)) and when[0] < -4, p.name)
            for _, kind, who, o in cuts:
                self.assertEqual((kind, o["cars"][0] <= who <= o["cars"][1]), ("feed", True))
                self.assertLessEqual(set(o), {"set", "camera", "cars", "close", "wide", "room"})

    def test_model_written_read_and_patched(self):
        ac_film.halo(self.d / "halo.kn5")
        k = kn5.load(self.d / "halo.kn5")
        self.assertEqual((k["left"], len(k["mesh"])), (0, 2))
        k["mesh"][0]["pos"][5] += [1, 2, 3]
        kn5.patch(self.d / "halo.kn5", self.d / "new.kn5", k["mesh"])
        q = kn5.load(self.d / "new.kn5")
        for a, b in zip(k["mesh"], q["mesh"]):
            np.testing.assert_allclose(a["pos"], b["pos"], atol=1e-5)
            np.testing.assert_array_equal(a["idx"], b["idx"])


if __name__ == "__main__":
    unittest.main()
