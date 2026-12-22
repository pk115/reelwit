import unittest, sys, json
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify


class Verification(unittest.TestCase):
    def test_rechecks_uncertain(self):
        rows = [
            {"id": 1, "text": "ฝนตกจึงกางร่ม", "raw": "ฝนตกจึงกางร่ม", "t": 1, "end": 5}
        ]
        memo = {"segments": rows, "characters": []}
        req = {
            "question": "เกิดอะไรขึ้น",
            "choices": {"A": "กางร่ม", "B": "ฝนหยุด"},
            "key": "unused",
        }
        first = json.dumps(
            {
                "q1": {
                    "basis": "test",
                    "check": "uncertain",
                    "answer": "B",
                    "evidence": [1, 42],
                }
            }
        )
        second = json.dumps(
            {"basis": "raining", "visual": "umbrella", "answer": "A", "evidence": [1]}
        )
        with patch.object(
            verify, "ask", side_effect=[first, second]
        ) as calls, patch.object(
            verify.vision, "rewatch", return_value=Path("evidence.jpg")
        ) as frames:
            result = verify.answer(
                None, None, {"duration": 10, "grids": []}, memo, [req], "model"
            )
            self.assertEqual(result[0]["answer"], "A")
            self.assertEqual(result[0]["evidence"][0]["t"], 1)
            self.assertNotIn("unused", str(calls.call_args_list))
            frames.assert_called_once_with(None, None, 3.0)

    def test_alias(self):
        rows = [dict(id=1, text="ช่างทาสี"), dict(id=2, text="คุณมะลิกินข้าว")]
        self.assertEqual(
            verify.find_evidence(
                "คุณตะวัน", rows, [dict(name="มะลิ", aliases=["ตะวัน"])]
            )[0],
            2,
        )

    def test_open_uses_primary_text(self):
        rows = [dict(id=1, text="รถหยุดเพราะเจอทางตัน")]
        body = verify.context(rows, {"overview": "FAKE"}, [{"question": "ทำไม"}], [[1]])
        self.assertIn("ทางตัน", body)
        self.assertNotIn("FAKE", body)

    def test_guide_contains_raw_sources(self):
        import tempfile
        from reelwit import source_guide

        rows = [dict(id=1, raw="original", text="changed", t=12.5, end=15.0)]
        chapter = dict(
            id=1,
            t=12.5,
            first_segment=1,
            last_segment=1,
            summary="fabricated",
            highlight=True,
        )
        with tempfile.TemporaryDirectory() as folder:
            path, highlights = source_guide(
                Path(folder), dict(chapters=[chapter], segments=rows)
            )
            self.assertEqual(highlights, ["[00:12] original"])
            self.assertNotIn("fabricated", path.read_text(encoding="utf8"))
            self.assertIn("original", path.read_text(encoding="utf8"))

    def test_invalid(self):
        self.assertRaises(ValueError, verify.guard, {"question": " "})


if __name__ == "__main__":
    unittest.main()
