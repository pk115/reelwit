"""Verify the reading page against index positions and crop boundaries."""

import sys, json, unittest, tempfile
from pathlib import Path
import numpy as np
import cv2 as cv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_preview
import vision


class PreviewTest(unittest.TestCase):
    def test_uneven(self):
        times = [*range(100), 5000, 5001, 8000]
        chosen = rw_preview.sample(times)
        self.assertEqual(len(set(chosen)), 64)
        self.assertEqual(chosen, sorted(chosen))
        self.assertEqual((chosen[0], chosen[-1]), (0, len(times) - 1))
        self.assertEqual(rw_preview.sample([1, 2]), [0, 1])

    def test_pagination_and_citations(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d)
            grids = []
            for pg in range(2):
                frames = [
                    (k, np.full((108, 192, 3), 2 * k, np.uint8), k)
                    for k in range(pg * 64, min(73, (pg + 1) * 64))
                ]
                p = base / f"{pg}.jpg"
                vision._montage(p, frames, 8, 15, 0.39)
                grids.append(str(p))
            compact = base / "compact.json"
            vision._json(compact, dict(rows=[[i * 1000, i] for i in range(73)]))
            v = dict(
                times=list(range(73)),
                cells=64,
                compact=str(compact),
                grids=grids,
                stamp=[1],
            )
            meta = dict(id="Test1234_id", start=33)
            result = rw_preview.build(base, v, meta)
            self.assertEqual(len(result), 1)
            idx = json.loads((base / "preview.json").read_bytes())["rows"]
            self.assertEqual(len(idx), 64)
            self.assertEqual((idx[-1]["page"], idx[-1]["cell"]), (2, 9))
            self.assertTrue(idx[-1]["url"].endswith("&t=105s"))
            im = cv.imdecode(np.fromfile(result[0], dtype=np.uint8), cv.IMREAD_COLOR)
            for k, row in enumerate(idx):
                y, x = divmod(k, 8)
                self.assertAlmostEqual(
                    float(im[y * 123 + 40, x * 192 + 50, 0]), 2 * row["shot"], delta=2
                )
            self.assertEqual(
                rw_preview.build(base, dict(v, cache_hit=True), meta), result
            )
            self.assertEqual(rw_preview.build(base, dict(v, times=[0, 1]), meta), grids)
