"""CPU-only generated media. No personal clips or downloaded assets are used."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import av
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import vision


class VisionTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name) / "ภาพ ทดสอบ"
        self.folder.mkdir()
        self.output = self.folder / "ดัชนี"
        self.src = self.folder / "คลิปทดสอบ.mp4"

    def make(self, colors, vf="null", fps=24):
        raw = np.broadcast_to(
            np.array(colors, dtype=np.uint8)[:, None, None, :],
            (len(colors), 90, 160, 3),
        )
        args = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "160x90",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
            "-vf",
            vf,
            "-fps_mode",
            "vfr",
            "-c:v",
            "libx264",
            "-threads:v",
            "2",
            "-pix_fmt",
            "yuv420p",
            str(self.src),
        ]
        subprocess.run(args, input=raw.tobytes(), check=True)

    def test_pose_flash_caching_and_rewatch(self):
        a, b, c = (32, 25, 18), (65, 190, 20), (10, 20, 200)
        self.make([a] * 10 + [(250, 250, 250)] * 3 + [a] * 11 + [b] * 7 + [c] * 17)
        result = vision.index(self.src, self.output)
        self.assertEqual(result["frames"], 48)
        self.assertEqual(result["scenes"], [0, 1, round(31 / 24, 7)])
        self.assertEqual(len(result["grids"]), 1)
        compact = json.loads(Path(result["compact"]).read_bytes())
        self.assertEqual([r[1] for r in compact["rows"]], [0, 1, 2])
        self.assertFalse(10 / 24 <= result["times"][0] < 13 / 24)
        self.assertTrue(vision.index(self.src, self.output)["cache_hit"])
        path = vision.rewatch(self.src, self.output, 1.03)
        frame_times = json.loads(path.with_suffix(".json").read_bytes())["times"]
        self.assertTrue(any(abs(t - 1.03) < 0.022 for t in frame_times))
        self.assertEqual(frame_times, sorted(set(frame_times)))
        image = cv.imdecode(np.fromfile(str(path), dtype=np.uint8), cv.IMREAD_COLOR)
        self.assertLessEqual(image.shape[1], 1536)
        self.assertEqual(vision.rewatch(self.src, self.output, 1.03), path)
        with self.assertRaises(ValueError):
            vision.rewatch(self.src, self.output, 2)

    def test_vfr_and_repeated_cells_on_long_shot(self):
        self.make(
            [(8, 20, 32)] * 320 + [(125, 40, 240)] * 80,
            vf=r"select=if(lt(n\,200)\,1\,not(mod(n\,3)))",
        )
        with av.open(str(self.src)) as c:
            source_times = [round(f.time, 7) for f in c.decode(video=0)]
        result = vision.index(self.src, self.output)
        self.assertEqual(result["frames"], len(source_times))
        self.assertGreater(len(result["times"]), len(result["scenes"]))
        self.assertEqual(result["scenes"], [0, round(321 / 24, 7)])
        self.assertTrue(set(result["times"]).issubset(source_times))
        path = vision.rewatch(self.src, self.output, 14.1)
        times = json.loads(path.with_suffix(".json").read_bytes())["times"]
        self.assertTrue(set(times).issubset(source_times))

    def test_pagination_and_changed_source(self):
        colors = [(15, 40, 200), (170, 20, 105)]
        self.make([colors[i % 2] for i in range(65) for _ in range(10)])
        before = vision.index(self.src, self.output)
        self.assertEqual(len(before["grids"]), 2)
        self.assertEqual(len(before["scenes"]), 65)
        self.make([(10, 10, 10)] * 12)
        after = vision.index(self.src, self.output)
        self.assertFalse(after["cache_hit"])
        self.assertEqual(len(after["grids"]), 1)
        self.assertEqual(after["frames"], 12)


if __name__ == "__main__":
    unittest.main()
