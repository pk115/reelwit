"""Offline evidence and budgeting regressions. Do not depend on video fixtures."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_review as rr
import verify


class SpeechCheck(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(id=i, t=i - 1, end=i, text="corrected", raw=raw)
            for i, raw in enumerate(
                [
                    "the bridge",
                    "closed due to rain",
                    "weight 1.5 kg",
                    "south gate",
                    "sky blue",
                    "new batteries",
                    "cold night",
                ],
                1,
            )
        ]
        self.item = dict(
            evidence=[{"id": 1}],
            question="What happened?",
            answer="draft",
            retrieved=[2],
            needs_review=False,
        )
        self.doc = dict(
            quotes=["bridge closed"],
            evidence=[7, -1, True],
            answer="The bridge closed during rain.",
        )
        self.groups = rr.passages(self.item, self.rows, 1200)

    def test_unrelated_model_id_cannot_become_evidence(self):
        out = rr._ground(self.doc, self.groups, "What?")
        self.assertEqual(out["passage_ids"], [1])
        self.assertEqual(out["evidence"][0]["text"], "the bridge")
        self.assertFalse(out["partial_match"])

    def test_match_crosses_only_consecutive_passages(self):
        item = dict(self.doc, quotes=["batteries cold"])
        self.assertEqual(rr._ground(item, self.groups, "What?")["passage_ids"], [1, 7])
        self.groups[1].pop()
        self.assertIsNone(
            rr._ground(dict(item, quotes=["blue cold"]), self.groups, "What?")
        )

    def test_preserve_numbers(self):
        for wrong in ["weight 15 kg", "5 kg", "weight 1", "-1.5 kg"]:
            with self.subTest(wrong=wrong):
                self.assertIsNone(
                    rr._ground(dict(self.doc, quotes=[wrong]), self.groups, "What?")
                )
        self.assertTrue(
            rr._ground(dict(self.doc, quotes=["weight 1.5 kg"]), self.groups, "What?")
        )

    def test_unmatched_or_partial(self):
        for doc in (
            False,
            {},
            dict(self.doc, quotes=["not a real citation"]),
            dict(self.doc, answer="What?"),
            dict(self.doc, quotes="bridge"),
        ):
            self.assertIsNone(rr._ground(doc, self.groups, "What?"))
        checked = rr._ground(
            dict(self.doc, quotes=["bridge closed", "not there"]), self.groups, "What?"
        )
        self.assertTrue(checked["partial_match"])
        self.assertEqual(checked["matched_quotes"], ["bridge closed"])

    def test_budget_reserves_index_and_qa_without_double_counting(self):
        usage = [dict(input=810, output=190), dict(input=300, output=40)]

        def ask(prompt, *a, **k):
            self.assertIn("the bridge", prompt)
            self.assertNotIn("corrected", prompt)
            self.assertNotIn("draft", prompt)
            usage.append(dict(input=680, output=170))
            return json.dumps(self.doc)

        items = [dict(self.item), dict(self.item, needs_review=True, question="why?")]
        out = rr.review(items, self.rows, "local", ask, usage, 1, 1000, 2590)
        self.assertEqual(out[0]["answer"], "draft")
        self.assertEqual(out[0]["evidence_check"]["status"], "budget")
        self.assertEqual(out[1]["answer"], self.doc["answer"])
        self.assertEqual(out[1]["evidence_check"]["tokens"], 850)
        self.assertEqual(rr.counted(usage), 2190)

    def test_skip_on_unknown_usage_and_tight_budget(self):
        for index, usage, budget in (
            (500, [], 501),
            (None, [], 79999),
            (300, [dict(input=40, output=None)], 79999),
        ):
            ask = Mock()
            rr.review([self.item], self.rows, "local", ask, usage, 0, index, budget)
            ask.assert_not_called()
            self.assertEqual(self.item["answer"], "draft")

    def test_failed_review_keeps_flagged_draft_and_stops_if_unmetered(self):
        ask = Mock(side_effect=ValueError("bad json"))
        other = dict(self.item)
        rr.review([self.item, other], self.rows, "local", ask, [], 0, 300, 79999)
        ask.assert_called_once()
        self.assertTrue(self.item["needs_review"])
        self.assertEqual(self.item["answer"], "draft")
        self.assertEqual(other["evidence_check"]["status"], "missing_usage")

    def test_no_rewatch_and_extraneous_keys(self):
        memo = dict(
            segments=self.rows, graph=dict(events=[1]), chapters=[], index_tokens=7000
        )
        for follow in (True, False):
            with patch.object(verify, "ask", return_value=json.dumps(self.doc)) as fake:
                results = verify.answer(
                    None,
                    None,
                    dict(duration=7),
                    memo,
                    [dict(question="Why?", solution="FAKE KEY")],
                    "test",
                    follow,
                    token_budget=7100,
                )
                self.assertEqual(fake.call_count, 1)
                self.assertNotIn("FAKE KEY", str(fake.call_args))
                self.assertEqual("evidence_check" in results[0], follow)

    def test_cached_index_cost_is_persisted_once(self):
        import tempfile
        import local_llm
        import story

        def fake(*args, **kwargs):
            local_llm.usage.append(dict(input=30, output=40))
            return {}

        transcript = dict(segments=[dict(t=0, end=8, text="ผิดสังเกตุ")], duration=8)
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            local_llm, "usage", [dict(input=1000, output=222)]
        ), patch.object(story, "_ask", side_effect=fake) as calls:
            cold = story.build(Path(tmp), transcript, [0], "test")
            count = calls.call_count
            self.assertGreater(count, 0)
            warm = story.build(Path(tmp), transcript, [0], "test")
            self.assertEqual(calls.call_count, count)
            self.assertEqual(warm["index_tokens"], 70 * count)
            self.assertEqual(warm, cold)
            self.assertEqual(warm["segments"][0]["raw"], "ผิดสังเกตุ")
            self.assertEqual(warm["segments"][0]["text"], "ผิดสังเกต")

    def test_thai_missed_quotes_retry_once_without_the_draft(self):
        calls = []
        item = dict(self.item, question="ใครดูแลร้าน")
        rows = [dict(id=1, t=0, end=1, text="changed", raw="มะลิดูแลร้าน")]
        usage = []

        def ask(prompt, *args, **kwargs):
            calls.append(prompt)
            usage.append(dict(input=240, output=50))
            if len(calls) == 1:
                return json.dumps(dict(quotes=["ไม่มีในหลักฐาน"], answer="พลอย"))
            return json.dumps(dict(quotes=["มะลิดูแลร้าน"], answer="มะลิ"))

        rr.review([item], rows, "local", ask, usage, 0, 1000, 79999)
        self.assertEqual(len(calls), 2)
        self.assertIn("draft", calls[0])
        self.assertNotIn("draft", calls[1])
        self.assertNotIn("changed", calls[1])
        self.assertEqual(item["answer"], "มะลิ")
        self.assertEqual(item["evidence_check"]["tokens"], 580)
        self.assertEqual(item["evidence_check"]["calls"], 2)

    def test_retry_requires_metered_headroom(self):
        item = dict(self.item, question="ใครเป็นคนซื้อ")
        usage = []

        def ask(*args, **kwargs):
            usage.append(dict(input=790, output=280))
            return json.dumps(dict(quotes=["not in the source"], answer="invented"))

        rr.review([item], self.rows, "local", ask, usage, 0, 1000, 2450)
        self.assertEqual(len(usage), 1)
        self.assertEqual(item["answer"], "draft")
        self.assertTrue(item["needs_review"])

    def test_long_quote_requires_continuity(self):
        groups = {
            i: [dict(id=i, text=t)]
            for i, t in enumerate(
                ["มาลี", "ไป", "ซื้อ", "ของ", "ที่", "ตลาด", "ท้ายหมู่บ้าน"], 1
            )
        }
        doc = dict(quotes=["มาลีไปซื้อของที่ตลาด"], answer="ตลาด")
        self.assertEqual(
            rr._ground(doc, groups, "ที่ไหน")["passage_ids"], list(range(1, 7))
        )
        del groups[4]
        self.assertIsNone(rr._ground(doc, groups, "ที่ไหน"))

    def test_temporal_repair_does_not_sort_unordered_requests(self):
        jobs = [
            dict(evidence=[dict(id=i)], retrieved=[j])
            for i, j in zip(
                [10, 60, 110, 310, 210, 260, 310, 360, 410, 460], range(10, 461, 50)
            )
        ]
        self.assertEqual(rr._anchors(jobs)[3], 160)
        self.assertEqual(rr._anchors(jobs[::-1])[6], 310)

    def test_two_part_answer_requires_both_quotes(self):
        q = "ใครเดินทางมาและมาถึงเมื่อใด"
        self.assertTrue(rr._multipart(q))
        self.assertFalse(rr._multipart("ใครดูแลแม่และน้อง"))
        groups = {1: [dict(id=1, text="นวลมาถึงท่าเรือตอนเที่ยง")]}
        doc = dict(
            first=dict(quote="นวลมาถึง", answer="นวล"),
            second=dict(quote="ตอนเที่ยง", answer="ตอนเที่ยง"),
        )
        ask = Mock(return_value=json.dumps(doc))
        check = rr._two_parts("test", groups, q, "local", ask)
        self.assertEqual(check["answer"], "นวล ตอนเที่ยง")
        doc["second"]["quote"] = "เมื่อคืน"
        self.assertIsNone(
            rr._two_parts(
                "test", groups, q, "local", Mock(return_value=json.dumps(doc))
            )
        )

    def test_last_check_counts_all_attempts_and_preserves_unsupported_draft(self):
        item = dict(self.item, question="ใครเดินทางมาและมาถึงเมื่อใด", answer="นวล")
        item.update(
            evidence_check=dict(
                status="matched", calls=1, tokens=220, draft="ลุง", quotes=["นวลมาถึง"]
            )
        )
        usage = [dict(input=180, output=40)]

        def fake(*args, **kw):
            usage.append(dict(input=130, output=70))
            return "{}"

        rr._last_check([item], self.rows, "local", fake, usage, 0, 4500, 5000)
        self.assertEqual(len(usage), 1)
        rr._last_check([item], self.rows, "local", fake, usage, 0, 4500, 79999)
        self.assertEqual(len(usage), 2)
        self.assertEqual(item["answer"], "นวล")
        self.assertEqual(item["evidence_check"]["tokens"], 420)
        self.assertEqual(item["evidence_check"]["calls"], 2)
        self.assertEqual(item["evidence_check"]["audit"], "no_complete_match")
