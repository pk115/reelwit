"""Offline checks for adaptive sampling using generated pixels and a lossless clip."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

import av
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import adaptive
import vision


class SamplerTest(unittest.TestCase):
    def test_static_shots_keep_only_observed_endpoints(self):
        sampler = adaptive.Sampler()
        for start, value in [(0, 40), (19, 170)]:
            frame = np.full((54, 96, 3), value, np.uint8)
            for i in range(91):
                # A one-level fluctuation should still count as a duplicate.
                sampler.push(start + i / 5, frame + i % 2, cut=i == 0)
            # The actual last frame can fall between probes, well before the cut.
            sampler.push(start + 18.037, frame, cut=False)

        points, stats = sampler.select(duration=38)
        self.assertEqual([p.t for p in points], [0, 18.037, 19, 37.037])
        self.assertEqual(stats["near_duplicates"], stats["probes"] - 2)

    def test_motion_inside_fixed_border_keeps_context_and_limits_cells(self):
        sampler = adaptive.Sampler()
        frame = np.zeros((54, 96, 3), np.uint8)
        for i in range(91):
            frame[8:46, 16:80] = 32 + (i * 37) % 180
            sampler.push(i / 5, frame, cut=i == 0)

        points, stats = sampler.select(duration=18.2, max_cells=8)
        self.assertEqual(stats["near_duplicates"], 0)
        self.assertGreater(len(points), 2)
        self.assertLessEqual(len(points), 8)
        self.assertEqual([p.t for p in points], sorted({p.t for p in points}))
        self.assertEqual(points[0].crop, adaptive.FULL)
        self.assertEqual(points[-1].crop, adaptive.FULL)
        left, top, right, bottom = stats["viewport"]
        self.assertTrue(0 < left <= 16 / 96 and 80 / 96 <= right < 1)
        self.assertTrue(0 < top <= 8 / 54 and 46 / 54 <= bottom < 1)
        self.assertIn(stats["viewport"], [p.crop for p in points[1:-1]])

    def test_corner_detail_crop_stays_in_bounds(self):
        sampler = adaptive.Sampler()
        frame = np.zeros((54, 96, 3), np.uint8)
        for i in range(40):
            if i == 10:
                frame[:10, 80:] = 240
            if i == 20:
                frame[34:46, 28:44] = 240
            sampler.push(i / 5, frame, cut=i == 0)

        points, _ = sampler.select(duration=8)
        self.assertEqual([p.t for p in points], [0, 2, 4])
        left, top, right, bottom = points[1].crop
        self.assertTrue(0 < left <= 80 / 96 and right == 1)
        self.assertTrue(top == 0 and 10 / 54 <= bottom < 1)

    def test_portrait_crop_removes_overview_padding(self):
        frame = np.zeros((54, 24, 3), np.uint8)
        frame[:, 12:] = (60, 100, 180)
        # The portrait occupies columns 36 to 59 of a 96-wide overview.
        tile = adaptive.fit(frame, (48 / 96, 0, 60 / 96, 1), size=(12, 54))
        np.testing.assert_array_equal(tile, frame[:, 12:])

    def test_fast_shot_keeps_wide_context_before_and_after_close_detail(self):
        sampler = adaptive.Sampler()
        for i, val in enumerate([40, 120, 210, 50, 150, 240]):
            sampler.push(i / 5, np.full((54, 96, 3), val, np.uint8), i == 0)
        points, _ = sampler.select(duration=1.2, max_cells=3)
        self.assertEqual([p.reason for p in points], ["short", "close", "transition"])
        self.assertEqual(points[0].crop, adaptive.FULL)
        self.assertNotEqual(points[1].crop, adaptive.FULL)
        self.assertEqual(points[-1].crop, adaptive.FULL)
        self.assertTrue(all(p.refine for p in points))

    def test_short_cuts_survive_probe_interval_and_cell_budget(self):
        sampler = adaptive.Sampler()
        times = [0, 0.08, 0.15, 0.23]
        for i, t in enumerate(times):
            sampler.push(t, np.full((54, 96, 3), i * 60, np.uint8), cut=True)
        points, _ = sampler.select(duration=0.3, max_cells=1)
        self.assertEqual([(p.shot, p.t) for p in points], list(enumerate(times)))


class RefinementTest(unittest.TestCase):
    def test_auto_switch_invalidates_cache_and_picks_sharp_frames_within_cuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "detail.mkv"
            out = Path(tmp) / "index"
            with av.open(str(src), "w") as movie:
                stream = movie.add_stream("ffv1", rate=20)
                stream.width, stream.height, stream.pix_fmt = 192, 108, "bgr0"
                for i in range(25):
                    frame = np.full((108, 192, 3), 120 if i < 9 else 30, np.uint8)
                    # Sharp detail one frame after each target. Stronger detail
                    # just before the cut must never stand in for the second shot.
                    if i in (1, 8, 10):
                        frame[40:60:2, 80:100:2] += 130 if i == 8 else 60
                    video_frame = av.VideoFrame.from_ndarray(frame, format="bgr24")
                    movie.mux(stream.encode(video_frame))
                movie.mux(stream.encode())

            plain = vision.index(src, out, auto=False)
            self.assertEqual(plain["times"], [0, 0.45])
            self.assertEqual(plain["selection"]["refined"], 0)
            self.assertTrue(vision.index(src, out, auto=False)["cache_hit"])

            refined = vision.index(src, out, auto=True)
            self.assertFalse(refined["cache_hit"])
            self.assertEqual(refined["scenes"], [0, 0.45])
            self.assertEqual(refined["times"], [0.05, 0.5])
            self.assertEqual(refined["selection"]["refined"], 2)
            trace = json.loads((out / "selection.json").read_bytes())
            self.assertEqual([p["target"] for p in trace], plain["times"])
            self.assertEqual([p["t"] for p in trace], refined["times"])
            self.assertTrue(vision.index(src, out, auto=True)["cache_hit"])
            reset = vision.index(src, out, auto=False)
            self.assertFalse(reset["cache_hit"])
            self.assertEqual(reset["times"], plain["times"])


if __name__ == "__main__":
    unittest.main()
