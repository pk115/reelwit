"""Offline v5 integration checks with synthetic, non-benchmark material."""

import json
import tempfile
import sys
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_search
import story


class MemoryTests(TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.rows = [
            dict(
                t=i * 4,
                end=i * 4 + 4,
                text="แนนเห็นแสงเหนือ" if i % 19 == 0 else "มีหิมะในฤดูหนาว",
            )
            for i in range(96)
        ]
        self.data = dict(segments=self.rows, duration=384)

    def synth(self, model, prompt, schema, tokens, warnings, label):
        reply = {
            tag: dict(
                actors=["แนน", "Ghost"],
                title="winter",
                summary="snow",
                period="present",
                quote="มีหิมะ",
            )
            for tag in schema["properties"]
            if tag != "people"
        }
        reply["people"] = [dict(name="แนน", role="explorer", aliases=["Unseen"])]
        return reply

    def test_cache_and_actor_edges(self):
        with patch.object(story, "_ask", side_effect=self.synth) as fn:
            doc = story.build(self.root, self.data, [0], "local")
            self.assertEqual(fn.call_count, 1)
            self.assertEqual(story.build(self.root, self.data, [0], "local"), doc)
            self.assertEqual(fn.call_count, 1)
            self.assertEqual(set(doc["graph"]["actors"]), {"แนน"})
            self.assertTrue(
                any(x["kind"] == "same_actor" for x in doc["graph"]["edges"])
            )
            self.assertTrue(all(x["evidence"] for x in doc["graph"]["events"]))
            (self.root / "events.json").unlink()
            story.build(self.root, self.data, [0], "local")
            self.assertEqual(fn.call_count, 2)

    def test_retrieval_and_validation(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        rows[63]["text"] = "นักวิจัยเดินทางด้วยเรือตัดน้ำแข็ง"
        search = rw_search.Search(rows, {})
        self.assertIsNotNone(search.basis)
        self.assertLessEqual(abs(search.rank("เรือตัดน้ำแข็ง")[0] - 64), 4)

        def ask(*a, **kw):
            return json.dumps(dict(evidence=[9999], check="clear", answer="oops"))

        result = rw_search.respond(search, "question", "mock", ask, False, [64])
        self.assertFalse(result["evidence"])
        self.assertTrue(result["needs_review"])

    def test_context_crosses_boundary(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})
        parts = search.context([48])
        self.assertTrue(
            {47, 48, 49}.issubset(r["id"] for block in parts.values() for r in block)
        )

    def test_fallback_no_invented_actors(self):
        with patch.object(story, "_ask", return_value={}):
            doc = story.build(self.root, self.data, [0], "local")
        self.assertTrue(doc["warnings"])
        self.assertFalse(doc["graph"]["actors"])
        self.assertTrue(all(c["extractive"] for c in doc["chapters"]))

    def test_semantic_router_ignores_bad_chapter_ids(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})
        memo = dict(
            chapters=[
                dict(
                    id=1, first_segment=1, last_segment=11, title="trip", summary="snow"
                )
            ]
        )
        answers = rw_search.route(
            search,
            ["snow", "winter", "ice"],
            memo,
            "mock",
            lambda *a, **kw: json.dumps(dict(q0=[999, 1], q1=[False], q2=[])),
        )
        self.assertEqual(answers[0][0], 6)
        self.assertTrue(
            all(1 <= pos <= len(rows) for answer in answers for pos in answer)
        )

    def test_single_recheck_and_citation_scope(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})
        calls = []

        def ask(prompt, *a, **kw):
            calls.append(prompt)
            if len(calls) == 1:
                return json.dumps(
                    dict(answer="unknown", evidence=[], check="uncertain")
                )
            return json.dumps(dict(answer="snow", evidence=[87, 999], check="clear"))

        result = rw_search.respond(
            search, "weather", "mock", ask, True, [1, 40, 65, 90]
        )
        self.assertEqual(len(calls), 2)
        self.assertTrue(result["text_recheck"])
        self.assertTrue(all(1 <= e["id"] <= 96 for e in result["evidence"]))

    def test_valid_evidence_does_not_force_extra_cost(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})

        def ask(*a, **kw):
            return json.dumps(dict(answer="snow", evidence=[1]))

        result = rw_search.respond(
            search, "weather", "mock", ask, True, [1, 40, 65, 90]
        )
        self.assertFalse(result["text_recheck"])
        self.assertFalse(result["needs_review"])

    def test_clusters_sort_by_source_and_preserve_answers(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})
        questions = ["three", "one", "two"]
        routes = [[76], [12], [44]]

        def fake(prompt, model, max_tokens, schema):
            import re

            idx = int(re.search(r"\[(\d+)\]", prompt)[1])
            return json.dumps(
                {
                    k: dict(evidence=[idx, 999], answer="snow " + questions[int(k[1:])])
                    for k in schema["properties"]
                }
            )

        out = rw_search.answer_batch(search, questions, routes, "mock", fake, True)
        self.assertEqual([r["question"] for r in out], questions)
        self.assertEqual([r["answer"] for r in out], ["snow " + q for q in questions])
        self.assertTrue(all(1 <= e["id"] <= 96 for r in out for e in r["evidence"]))
        self.assertTrue(all(1 <= len(r["evidence"]) <= 8 for r in out))

    def test_ordered_requests_handle_bad_route(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        routes = [[9], [19], [29], [39], [49], [59], [22, 69], [79], [89]]
        groups = list(rw_search.clusters(routes, rows))
        self.assertEqual([idx for ids, lo, hi in groups for idx in ids], list(range(9)))
        self.assertTrue(all(1 <= lo <= hi <= len(rows) for ids, lo, hi in groups))

    def test_echo_without_rewatch_is_flagged(self):
        rows = [dict(id=i + 1, **r) for i, r in enumerate(self.rows)]
        search = rw_search.Search(rows, {})

        def fake(prompt, *args, **kwargs):
            return json.dumps(
                {
                    "q0": dict(answer="snow?", evidence=[1]),
                    "q1": dict(answer="rain", evidence=[]),
                }
            )

        answers = rw_search.answer_batch(
            search, ["snow", "storm"], [[5], [44]], "mock", fake, False
        )
        self.assertTrue(all(r["needs_review"] for r in answers))

    def test_long_questions_have_bounded_adjacent_context(self):
        rows = [
            dict(id=i + 1, t=i, end=i + 1, text="Winter. " * 6) for i in range(1500)
        ]
        routes = [[i] for i in range(101, 1500, 95)]
        groups = list(rw_search.clusters(routes, rows))
        self.assertTrue(all(len(ids) <= 4 for ids, lo, hi in groups))
        self.assertTrue(any(len(ids) == 4 for ids, lo, hi in groups))
        for ids, lo, hi in groups:
            for j in ids:
                self.assertTrue(lo <= routes[j][0] <= hi)
