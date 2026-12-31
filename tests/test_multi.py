"""The multi-source code against made-up inputs with known answers."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from ghostgrid import channels, cross, multi_merge, onboard_track, ortho, refine_map  # noqa: E402
from ghostgrid.onboard import Camera, pose_axes, project  # noqa: E402
from test_onboard import oval  # noqa: E402


def nal(kind, size=40):
    body = bytes([kind]) + (b"\x01" if kind == 6 else b"\x4d") + bytes([kind % 7 + 1]) * size
    return struct.pack(">I", len(body)) + body


def film(pictures, group=4, front=b""):
    data = b""
    for k in range(pictures):
        if k % group == 0:
            data += nal(0x67) + nal(0x68)
        data += nal(6) + nal(0x65 if k % group == 0 else 0x41) + b"\x21\x11\x45\x00" + bytes([200]) * 9   # sound between pictures
    return struct.pack(">I", 8) + b"ftyp" + front + struct.pack(">I4sQ", 1, b"mdat", len(data) + 16) + data


class Multi(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.store = Path(folder.name)
        for name in ("SOURCE", "WORK"):
            patch = mock.patch.object(channels, name, self.store)
            patch.start()
            self.addCleanup(patch.stop)

    def test_cut_starts_on_key_picture_and_survives_a_moved_header(self):
        store = self.store
        path = store / "AAA.mp4"
        path.write_bytes(film(20))
        assert channels.cut("AAA", 5, 11, store / "a") == 8
        first = (store / "a").read_bytes()
        path.write_bytes(film(20, front=struct.pack(">I", 108) + b"moov" + bytes(100)))     # finished download
        assert channels.cut("AAA", 5, 11, store / "b") == 8
        assert (store / "b").read_bytes() == first

    def test_cut_says_when_pictures_are_not_there_yet(self):
        store = self.store
        (store / "AAA.mp4").write_bytes(film(6))
        assert channels.cut("AAA", 4, 30, store / "a") is None

    def test_road_point_seen_by_another_camera(self):
        lm = oval()
        clip = SimpleNamespace(map=lm, camera=Camera())
        pose = np.array([40.0, 0.8, .03, .004, -.003])
        want = np.array([52.0, -1.7])
        (px, py), = project(clip.camera, pose_axes(lm, clip.camera, pose), lm.world(*want))[0]
        assert np.allclose(cross.on_road(clip, pose, px, py), want, atol=.01)

    def test_map_correction_ignores_the_car_left_out_and_single_cars(self):
        lm = oval()
        n = int(lm.track.length // refine_map.BIN) + 1
        prof = {s: {("AAA", "x"): np.full(n, .2), ("BBB", "x"): np.full(n, .2), ("OUT", "x"): np.full(n, 5.0)} for s in (1, -1)}
        prof[-1].pop(("BBB", "x"))
        new, moved = refine_map.corrected(lm, prof, skip=("OUT",))
        assert np.allclose(moved[1], .2) and np.allclose(moved[-1], 0)
        assert np.allclose(new.edge[1][:, 0] - lm.edge[1][:, 0], .2)

    def test_chains_joins_pieces_split_by_a_long_hole(self):
        def longest(clip, res):
            runs, run = [], []
            for i in sorted(res):
                run = run + [i] if run and i - run[-1] < 5 else [i]
                runs.append(run)
            return {i: res[i] for i in max(runs, key=len)}
        res = {i: i for i in [*range(10), *range(30, 50), *range(90, 93)]}
        with mock.patch.object(onboard_track, "best_path", longest):
            self.assertEqual(sorted(channels.chains(None, res)), [*range(10), *range(30, 50)])

    def test_own_channel_needs_agreeing_pictures(self):
        clip = SimpleNamespace(edges=lambda s: (6.0, -6.0))
        row = lambda t, d: dict(t=t, x=[0, d, 0, 0, 0], n={"1": 9, "-1": 0})  # noqa: E731
        good = multi_merge.own_channel(clip, [row(.96, 1.1), row(1.0, 1.12), row(1.04, 1.14)], 1.0)
        self.assertAlmostEqual(good["d"], 1.12 - multi_merge.CAMERA_LEFT)
        assert .2 < good["sigma"] < .4
        self.assertAlmostEqual(good["left"], 6 - 1.01)
        self.assertAlmostEqual(good["right"], 6 + 1.01)
        assert multi_merge.own_channel(clip, [row(1, 1.1), row(1, 3.1), row(1, 1.1)], 1.0) is None
        assert multi_merge.own_channel(clip, [row(1, 1.1)], 1.0) is None

    def test_shift_path_follows_the_bright_ridge_round_the_lap(self):
        n, m = 200, 61
        want = np.round(30 + 12 * np.sin(np.arange(n) / n * 2 * np.pi)).astype(int)
        score = np.random.default_rng(1).uniform(0, .3, (n, m))
        score[np.arange(n), want] = 1
        score[60:70] = 0                                             # no paint visible here
        got = ortho.best_shift(score, .15)
        self.assertLessEqual(np.abs(got - want).max(), 2)

    def test_disagreement_is_learned_only_from_enough_cars_at_the_same_place(self):
        a = np.array([[100.0, .3], [500.0, .3]])
        train = [np.array([[104.0, .2]]), np.array([[95.0, .4], [505.0, .4]])]
        p = refine_map.predict(a, train, 2)
        self.assertAlmostEqual(p[0], .3)
        self.assertTrue(np.isnan(p[1]))


if __name__ == "__main__":
    unittest.main()
