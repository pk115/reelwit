"""Run with python -X utf8 scripts/test_story.py. No network, downloads or GPU."""

import json
import re
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import story


def mock_chat(prompt, model, max_tokens, schema):
    if schema is story.PEOPLE:
        return json.dumps(
            dict(
                characters=[
                    dict(
                        name="เมลิน",
                        role="นักสำรวจ",
                        aliases=["นางฟ้า"],
                        misspellings=["เมลินท์", "เมลิน", "เมลีน", "ทะเลลึก"],
                    ),
                    dict(name="โนรา", role="ช่างภาพ", aliases=[], misspellings=[]),
                    dict(name="มั่วชื่อ", role="", aliases=[], misspellings=[]),
                ]
            )
        )
    if any(k.startswith("ch") for k in schema["properties"]):
        items = []
        for no, segs in re.findall(
            r"CHAPTER (\d+)\n(.*?)(?=CHAPTER |$)", prompt, flags=re.S
        ):
            index = int(re.search(r"\[(\d+)\]", segs)[1])
            items.append(
                dict(
                    id=int(no),
                    title="การเดินทาง",
                    summary="ตามหาเกาะ",
                    period="past" if no == "2" else "present",
                    evidence=[index, index, 99999],
                    cause="พายุ",
                    effect="ซ่อนตัว",
                )
            )
        return {"ch" + str(r["id"]): r for r in items}
    if schema is story.RECAP:
        return {
            "highlights": [1, 2],
            "links": [
                dict(source=2, target=1, cause="โนรา", effect="ทะเลลึก"),
                dict(source=99, target=3, relation="นอกข้อมูล"),
            ],
        }
    raise AssertionError("unexpected call")


class StoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.scenes = [0, 5, 20, 60, 100, 120]
        self.segs = [
            dict(t=t, end=t + 8, text="เมลินพบโนรา") for t in range(0, 120, 10)
        ]
        self.segs[0]["text"] = "เมลีนพบโนราในทะเลลึก"
        self.segs[1]["text"] = "นางฟ้า"
        self.transcript = dict(duration=120, segments=self.segs)

    def build(self):
        return story.build(self.root, self.transcript, self.scenes, "mock")

    @patch.dict("sys.modules", local_llm=types.SimpleNamespace(ask=mock_chat))
    def test_linkage_and_cache(self):
        doc = self.build()
        self.assertEqual(doc["warnings"], [])
        self.assertEqual(doc["segments"][0]["text"], "เมลินพบโนราในทะเลลึก")
        self.assertEqual(doc["segments"][0]["raw"], self.segs[0]["text"])
        self.assertEqual(doc["segments"][1]["text"], "นางฟ้า")
        self.assertEqual([p["name"] for p in doc["characters"]], ["เมลิน", "โนรา"])
        self.assertEqual(doc["characters"][0]["aliases"], ["นางฟ้า"])
        self.assertEqual(len(doc["links"]), 1)
        self.assertEqual(doc["chapters"][1]["links"], [1])
        self.assertEqual(doc["timeline"][1]["period"], "past")
        self.assertEqual(doc["causes"][0]["evidence"], [1])
        shots = json.loads((self.root / "shots.json").read_text(encoding="utf8"))
        self.assertEqual(len(shots), 5)
        self.assertEqual(shots[1]["evidence"], [1, 2])
        with patch.object(story, "_ask", side_effect=AssertionError("cache miss")):
            self.assertEqual(self.build(), doc)
        self.segs[1]["text"] = "changed"
        self.assertNotEqual(doc["fingerprint"], self.build()["fingerprint"])

    def test_silent_tail(self):
        self.transcript["segments"] = []
        with patch.object(story, "_ask", side_effect=AssertionError("no speech")):
            data = self.build()
            self.assertFalse(data["chapters"])
            self.assertTrue(data["warnings"])
            shots = json.loads((self.root / "shots.json").read_text(encoding="utf8"))
            self.assertEqual(shots[-1]["end"], 120)

    @patch.dict(
        "sys.modules", local_llm=types.SimpleNamespace(ask=lambda *a, **kw: "malformed")
    )
    def test_fallback(self):
        result = self.build()
        self.assertTrue(result["warnings"])
        self.assertTrue(result["chapters"][0]["extractive"])
        self.assertFalse(result["links"])
        self.assertIn(self.segs[0]["text"], result["overview"])

    def test_large_gaps(self):
        self.transcript["segments"] = [
            dict(t=60, end=65, text="Rain"),
            dict(t=0, end=10, text="Sun"),
        ]
        with patch.dict("sys.modules", local_llm=types.SimpleNamespace(ask=mock_chat)):
            doc = self.build()
        self.assertEqual(len(doc["chapters"]), 2)
        self.assertEqual(doc["segments"][0]["text"], "Sun")
        shots = json.loads((self.root / "shots.json").read_text(encoding="utf8"))
        self.assertFalse(shots[-1]["evidence"])


if __name__ == "__main__":
    unittest.main()
