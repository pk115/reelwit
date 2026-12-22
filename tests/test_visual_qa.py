"""All media, local model responses and paths are synthetic."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import verify


def draft(check="clear", evidence=None, focus=None):
    return dict(
        answer="draft", basis="possible", check=check, evidence=evidence, focus=focus
    )


def checked(evidence=None):
    return json.dumps(
        dict(answer="blue", basis="shirt", visual="blue shirt", evidence=evidence)
    )


class VisualQA(unittest.TestCase):
    def setUp(self):
        self.v = dict(duration=30, grids=["overview.jpg"], times=[0.0, 6.125, 19, 28.8])
        self.memo = dict(segments=[], characters=[], overview="Unverified summary")
        self.ask = self.enterContext(patch.object(verify, "ask"))
        self.seek = self.enterContext(
            patch.object(
                verify.vision,
                "rewatch",
                side_effect=lambda src, root, t: Path(f"real-{t}.jpg"),
            )
        )

    def run_qa(self, questions, replies, *reviews, rewatch=True):
        self.ask.side_effect = [
            json.dumps({f"q{i}": r for i, r in enumerate(replies, 1)}),
            *reviews,
        ]
        return verify.answer(None, None, self.v, self.memo, questions, "model", rewatch)

    def dense(self):
        self.memo["segments"] = [
            dict(id=i + 1, t=i * 10, end=i * 10 + 9, text=f"speech fragment {i}")
            for i in range(3)
        ]

    def test_silent_clip_uses_only_labels_visible_in_supplied_pages(self):
        n = verify.vision.PAGE
        self.v = dict(
            duration=9 * n,
            grids=[f"{i}.jpg" for i in range(9)],
            times=list(range(9 * n)),
        )
        # The first candidate is on a page the model was never shown.
        proposed = [verify.vision._label(n), verify.vision._label(8 * n)]
        [result] = self.run_qa(
            ["What changed?"], [draft(evidence=[1], focus=proposed)], checked([4])
        )
        overview, detail = self.ask.call_args_list
        self.assertEqual(
            overview.kwargs["images"], [Path(f"{i}.jpg") for i in (0, 2, 4, 6, 8)]
        )
        self.assertNotIn("Unverified summary", overview.args[0])
        self.assertIn("No transcript", overview.args[0])
        self.seek.assert_called_once_with(None, None, 8 * n)
        self.assertEqual(detail.kwargs["images"], [Path(f"real-{8*n}.jpg")])
        self.assertEqual(result["verification"]["target_seconds"], [8 * n])
        self.assertEqual(result["evidence"], [])

    def test_sparse_asr_cannot_override_visual_revision(self):
        self.memo["segments"] = [
            dict(id=1, t=5, end=7, raw="noise", text="invented speech")
        ]
        [result] = self.run_qa(
            ["เกิดอะไรขึ้น"], [draft(evidence=[1], focus=["00:06.125"])], checked([])
        )
        self.assertTrue(self.ask.call_args_list[0].kwargs["images"])
        self.assertNotIn("invented speech", self.ask.call_args_list[0].args[0])
        self.seek.assert_called_once_with(None, None, 6.125)
        self.assertEqual(result["answer"], "blue")
        self.assertEqual(result["evidence"], [])
        self.assertTrue(result["needs_review"])

    def test_explicit_timestamp_outranks_distant_citation_in_batch(self):
        self.dense()
        results = self.run_qa(
            ["What happens at 00:00:22.25?", "Who is talking?"],
            [draft(evidence=[1], focus=["00:06.125"]), draft(evidence=[2])],
            checked([1, 3]),
        )
        self.seek.assert_called_once_with(None, None, 22.25)
        self.assertNotIn("speech fragment 0", self.ask.call_args.args[0])
        self.assertEqual([r["id"] for r in results[0]["evidence"]], [3])
        self.assertNotIn("verification", results[1])

    def test_uncertain_open_question_uses_cited_speech(self):
        self.dense()
        results = self.run_qa(
            ["Who is talking?", "Why?"],
            [draft(evidence=[1]), draft("uncertain", [False, {}, 2, 99])],
            checked([2]),
        )
        self.seek.assert_called_once_with(None, None, 14.5)
        self.assertIsNone(self.ask.call_args_list[0].kwargs["images"])
        self.assertEqual(results[1]["answer"], "blue")

    def test_no_rewatch_still_uses_overview(self):
        self.v.update(
            cells=1, grids=[f"{i}.jpg" for i in range(9)], times=list(range(9))
        )
        self.run_qa(["วินาทีที่ 7 มีอะไร"], [draft("visual")], rewatch=False)
        self.assertIn(Path("7.jpg"), self.ask.call_args.kwargs["images"])
        self.seek.assert_not_called()

    def test_invalid_suggestions_use_bounded_index_samples(self):
        self.v["times"] += [float("nan"), -1, 99, None, True]
        [result] = self.run_qa(
            ["What changed?"], [draft(focus=[{}, "01:20.000"])], checked()
        )
        self.assertEqual(result["verification"]["target_seconds"], [0, 19, 28.8])
        self.assertEqual(self.seek.call_count, 3)

    def test_outside_time_is_flagged(self):
        [result] = self.run_qa(["At 30s?"], [draft()])
        self.seek.assert_not_called()
        self.assertTrue(result["needs_review"])
        self.assertIn("outside", result["warning"])

    def test_negative_time_and_extra_targets(self):
        results = self.run_qa(
            ["At -2s?", "From 00:01-00:03, then 5s, 7s and 12s?"],
            [draft(), draft()],
            checked(),
        )
        self.assertIn("outside", results[0]["warning"])
        self.assertIn("warning", results[1])
        self.assertEqual(results[1]["verification"]["target_seconds"], [1, 3, 5])
        self.assertEqual(self.seek.call_count, 3)

    def test_invalid_duration_fails_before_inference(self):
        self.v["duration"] = float("inf")
        with self.assertRaisesRegex(ValueError, "duration"):
            self.run_qa(["Where?"], [draft()])
        self.ask.assert_not_called()
        self.seek.assert_not_called()

    def test_bad_review_preserves_flagged_draft(self):
        [result] = self.run_qa(["At 00:12?"], [draft()], "null")
        self.assertEqual(result["answer"], "draft")
        self.assertIn("warning", result)
        self.assertTrue(result["needs_review"])
        self.assertNotIn("verification", result)

    def test_time_formats(self):
        self.assertEqual(
            verify._timestamps("00:00–01:02.125 or 1:03:05"), [0, 62.125, 3785]
        )
        self.assertEqual(verify._timestamps("วินาทีที่ 5 และ 6.25 วินาที"), [5, 6.25])
        self.assertEqual(verify._timestamps("3 objects at 4.5 seconds"), [4.5])
        self.assertEqual(verify._timestamps("00:61:45 and 01:74"), [])


if __name__ == "__main__":
    unittest.main()
