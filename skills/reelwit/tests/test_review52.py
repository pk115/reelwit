import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_review as rr


class AdaptiveReview(unittest.TestCase):
    def test_skip_stable_batch(self):
        items = [dict(question="Who arrived?", answer="Jane", needs_review=False,
                      evidence=[{"id": 1}], retrieved=[1]) for _ in range(5)]
        ask = Mock()
        rr.review(items, [], "local", ask, [], 0, 20, rr.DEFAULT_BUDGET)
        ask.assert_not_called()
        self.assertTrue(all(i["evidence_check"]["status"] == "skipped" for i in items))

    def test_protect_multipart(self):
        item = dict(question="ใครมาและมาทำไม", answer="เด็กมาซื้อของให้แม่")
        decision = dict(answer="เด็ก", partial_match=False, matched_quotes=["เด็ก"])
        self.assertTrue(rr._protect(item, decision))
        self.assertFalse(rr._protect(dict(item, answer="ไม่ทราบ"), decision))

    def test_partial(self):
        self.assertTrue(rr._protect(dict(answer="A"), dict(answer="B", partial_match=True)))

    def test_second_scene(self):
        rows = [dict(id=i, t=i-1, end=i, text="เสียงลม") for i in range(1,101)]
        rows[79]["text"] = "เครื่องดนตรีสีทองถูกซ่อนไว้"
        item = dict(question="เครื่องดนตรีสีทองอยู่ไหน", answer="ไม่ทราบ")
        groups, _ = rr._thai_context(item, rows, 10, 1700, True)
        ids = {r["id"] for g in groups.values() for r in g}
        self.assertTrue({10,80} <= ids)
        self.assertNotIn(45, ids)
