"""Offline caption selection, parsing, and transport checks."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import rw_captions as captions
import story

BASE = "https://www.youtube.com/api/timedtext?"


def track(query, ext="json3"):
    return dict(ext=ext, url=BASE + query)


def events(*cues):
    return json.dumps(
        dict(
            events=[
                dict(tStartMs=t, dDurationMs=d, segs=[dict(utf8=s) for s in parts])
                for t, d, *parts in cues
            ]
        )
    )


class CaptionTests(unittest.TestCase):
    def setUp(self):
        patcher = patch.object(captions, "HTTPSConnection")
        self.https = patcher.start()
        self.addCleanup(patcher.stop)
        self.conn = self.https.return_value
        self.response = self.conn.getresponse.return_value.__enter__.return_value
        self.response.status = 200
        self.response.read.return_value = events((0, 2000, "hello")).encode()

    def test_manual_source_language_and_explicit_override(self):
        info = dict(
            subtitles={
                "fr": [track("fr")],
                "en": [track("manual", "vtt")],
                "en-GB": [track("british")],
            },
            automatic_captions={"en-orig": [track("asr")], "fr": [track("tlang=fr")]},
        )
        self.response.read.side_effect = [
            b"WEBVTT\n\n00:00.000 --> 00:01.000\nHi",
            events((0, 1000, "bonjour")).encode(),
            events((0, 1000, "hello")).encode(),
        ]
        for requested, actual, path in (
            ("auto", "en", "manual"),
            ("fr", "fr", "fr"),
            ("en-gb", "en-GB", "british"),
        ):
            result = captions.fetch(info, requested, 0, 2)
            self.assertEqual(result["language"], actual)
            self.assertEqual(result["settings"]["kind"], "manual")
            self.conn.request.assert_called_with("GET", "/api/timedtext?" + path)
        self.assertIsNone(captions.fetch(info, "th", 0, 2))
        self.assertEqual(self.https.call_count, 3)

    def test_original_asr_precedes_translation(self):
        info = dict(
            automatic_captions={
                "en": [track("lang=th&tlang=en")],
                "th-orig": [track("lang=th")],
            }
        )
        result = captions.fetch(info, "auto", 0, 2)
        self.assertEqual(result["language"], "th")
        self.assertEqual(result["settings"]["kind"], "automatic")
        self.conn.request.assert_called_with("GET", "/api/timedtext?lang=th")
        result = captions.fetch(info, "en", 0, 2)
        self.assertEqual(result["settings"]["kind"], "translated")

    def test_json3_window_is_local_sorted_and_consumable_by_story(self):
        self.response.read.return_value = events(
            (12500, 1000, "after"),
            (9000, 1000, "before"),
            (9500, 1200, "สวัสดี", "ครับ"),
            (12000, 1300, "good", " day", "!"),
            (11000, 1000, "\n"),
            (None, 1000, "bad"),
            ("NaN", 1000, "bad"),
            (10500, 0, "bad"),
        ).encode()
        info = dict(subtitles={"th": [track("sig=secret")]})
        result = captions.fetch(info, "th", 10, 2.5)
        self.assertEqual(result["device"], "youtube-captions")
        self.assertEqual(
            result["segments"],
            [
                dict(t=0, end=0.7, text="สวัสดีครับ"),
                dict(t=2, end=2.5, text="good day!"),
            ],
        )
        rows, _, duration = story._normalize(result, [])
        self.assertEqual(duration, 2.5)
        self.assertEqual(rows[0]["raw"], "สวัสดีครับ")
        self.assertNotIn("secret", json.dumps(result))

    def test_rolling_vtt_and_previous_line_outside_clip(self):
        vtt = """WEBVTT
Kind: captions

NOTE hidden
00:00.000 --> 00:03.000
comment

1
00:00:00.000 --> 00:00:01.000 align:start position:0%
<c>ก่อนหน้า</c>

00:01.000 --> 00:03.000
ก่อนหน้า
A<00:00:02.100><c> &amp; B</c>

00:03.000 --> 00:03.010
A &amp; B

00:03.010 --> 00:04.000
A &amp; B
new

00:05.000 --> 00:06.000
new
"""
        self.response.read.return_value = vtt.replace("\n", "\r\n").encode("utf-8-sig")
        info = dict(automatic_captions={"th": [track("asr", "vtt")]})
        self.assertEqual(
            captions.fetch(info, "auto", 1, 5)["segments"],
            [
                dict(t=0, end=2, text="A & B"),
                dict(t=2.01, end=3, text="new"),
                dict(t=4, end=5, text="new"),
            ],
        )

    def test_only_asr_drops_rolling_words(self):
        self.response.read.return_value = events(
            (0, 1200, "one two three"), (1000, 1000, "two three four")
        ).encode()
        source = {"en": [track("en")]}
        for group, expected in (
            ("subtitles", "two three four"),
            ("automatic_captions", "four"),
        ):
            result = captions.fetch({group: source}, "en", 0, 2)
            self.assertEqual(result["segments"][1]["text"], expected)

    def test_fallback_format_and_no_duplicate_requests(self):
        formats = [track("second", "vtt"), track("first")]
        info = dict(automatic_captions={"en": formats, "en-orig": formats})
        self.response.read.side_effect = [
            b"bad json",
            b"WEBVTT\n\n00:00.000 --> 00:01.500\nok",
        ]
        self.assertEqual(captions.fetch(info, "en", 0, 2)["settings"]["format"], "vtt")
        self.assertEqual(
            [call.args[1] for call in self.conn.request.call_args_list],
            ["/api/timedtext?first", "/api/timedtext?second"],
        )

    def test_invalid_and_unrelated_sources_never_connect(self):
        urls = [
            "http://www.youtube.com/api/timedtext",
            "https://youtube.com.example/api/timedtext",
            "https://user@www.youtube.com/api/timedtext",
            "https://youtube.com@evil.test/api/timedtext",
            "https://www.youtube.com:8080/api/timedtext",
            "https://www.youtube.com/api/timedtext/../",
            "https://[",
            "file:///api/timedtext",
        ]
        bad = [dict(url=url, ext="json3") for url in urls]
        for info in (
            {},
            dict(subtitles={"en": bad}),
            dict(subtitles={"en": [track("x", "xml")]}),
        ):
            self.assertIsNone(captions.fetch(info, "en", 0, 2))
        self.https.assert_not_called()

    def test_missing_clip_coverage_and_limits_on_retries(self):
        info = dict(subtitles={"en": [track("first")]})
        self.assertIsNone(captions.fetch(info, "en", 2, 1))
        self.assertEqual(self.https.call_count, 1)
        self.https.reset_mock()
        info["subtitles"]["en"] = [track(f"n={i}") for i in range(20)]
        self.response.status = 404
        self.assertIsNone(captions.fetch(info, "en", 0, 1))
        self.assertEqual(self.https.call_count, 4)
        self.https.reset_mock()
        self.response.status = 429
        self.assertIsNone(captions.fetch(info, "en", 0, 1))
        self.assertEqual(self.https.call_count, 1)

    def test_auto_prefers_detected_language_and_avoids_arbitrary_translation(self):
        info = dict(
            language="es",
            subtitles={"en": [track("en")]},
            automatic_captions={"es": [track("es")]},
        )
        self.assertEqual(captions.fetch(info, "auto", 0, 1)["language"], "es")
        translated = dict(automatic_captions={"af": [track("lang=es&tlang=af")]})
        self.assertIsNone(captions.fetch(translated, "auto", 0, 1))
        self.assertEqual(self.https.call_count, 1)

    def test_redirects_timeouts_and_oversize_results(self):
        info = dict(subtitles={"en": [track("sig=secret")]})
        self.response.status = 302
        self.assertIsNone(captions.fetch(info, "en", 0, 2))
        self.assertEqual(self.https.call_count, 1)
        self.assertTrue(0 < self.https.call_args.kwargs["timeout"] <= 5)
        self.response.read.assert_not_called()
        self.response.status = 200
        with patch.object(captions, "_MAX_BYTES", 12):
            self.assertIsNone(captions.fetch(info, "en", 0, 2))
            self.response.read.assert_called_once_with(13)
        self.conn.request.side_effect = TimeoutError("sig=secret")
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(output):
            self.assertIsNone(captions.fetch(info, "en", 0, 2))
        self.assertEqual(output.getvalue(), "")
        self.assertEqual(self.conn.close.call_count, 3)


if __name__ == "__main__":
    unittest.main()
