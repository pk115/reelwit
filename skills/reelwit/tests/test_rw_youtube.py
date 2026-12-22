"""Exercise YouTube ingestion offline with a generated six-second movie."""

from contextlib import chdir, nullcontext, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import reelwit
import rw_captions
import rw_fetch
import rw_youtube as youtube

ID = "A2-b_Cd3e45"
WATCH = "https://www.youtube.com/watch?v=" + ID
VTT = """WEBVTT

00:00.000 --> 00:01.750
before

00:01.500 --> 00:02.500
first

00:03.250 --> 00:04.500
last

00:03.750 --> 00:05.000
after
"""


class QualityTests(unittest.TestCase):
    def test_duration_boundaries_shorts_and_overrides(self):
        for seconds, limit in ((1800, 720), (1801, 480), (5400, 480), (5401, 360)):
            self.assertEqual(rw_fetch.quality(seconds, False, None), limit)
        self.assertEqual(rw_fetch.quality(6000, True, None), 720)
        self.assertEqual(rw_fetch.quality(6000, False, 1080), 1080)
        self.assertEqual(rw_fetch.quality(10, True, 144), 144)

    def test_every_format_fallback_has_a_resolution_limit(self):
        for portrait, edge in ((True, "width"), (False, "height")):
            formats = rw_fetch.selector(480, portrait).split("/")
            self.assertIn(f"[{edge}<=480]", formats[0])
            for option in formats:
                self.assertRegex(option, r"\[(?:height|width)<=480\]")
                self.assertIn("[protocol=https]", option)


class YouTubeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = cls.enterClassContext(tempfile.TemporaryDirectory())
        cls.movie = Path(tmp) / "test.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=8:duration=6",
                "-c:v",
                "libx264",
                "-threads:v",
                "1",
                str(cls.movie),
            ],
            check=True,
        )

    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dlp = MagicMock()
        self.ydl = self.dlp.YoutubeDL.return_value.__enter__.return_value
        self.ydl.extract_info.return_value = dict(
            id=ID,
            duration=6,
            url="https://example.invalid/?sig=secret",
            subtitles={
                "en": [
                    dict(
                        ext="vtt",
                        url="https://www.youtube.com/api/timedtext?sig=secret",
                    )
                ]
            },
        )
        self.ydl.process_ie_result.side_effect = self.download
        self.ydl._download_retcode = 0
        self.captions = self.enterContext(
            patch.object(rw_captions, "_download", return_value=VTT)
        )
        self.transfer = self.enterContext(
            patch.object(youtube, "request", side_effect=self.worker)
        )

    def worker(self, job, work):
        # Run the worker in-process, substituting both network transports.
        modules = {
            "yt_dlp": self.dlp,
            "yt_dlp.version": MagicMock(__version__="test"),
            "yt_dlp.utils": self.dlp.utils,
        }
        self.ydl.params = {}
        with chdir(work), patch.dict(sys.modules, modules), patch.object(
            sys, "path", sys.path.copy()
        ):
            rw_fetch.fetch(job)
        return (
            youtube.read(work / "result.json"),
            youtube.read(work / "captions.json") or None,
        )

    def download(self, info, download):
        self.assertTrue(download)
        if "download_ranges" in self.ydl.params:
            [(start, end)] = self.dlp.utils.download_range_func.call_args.args[1]
            youtube.make_slice(self.movie, Path.cwd(), start, end)
        else:
            shutil.copyfile(self.movie, "source.mp4")
        return dict(format_id="synthetic")

    def args(self, *flags, url=WATCH):
        with patch.object(
            sys, "argv", ["reelwit", url, "--cache", str(self.cache), *flags]
        ):
            return reelwit.parse()

    def cli(self, *flags):
        output = io.StringIO()
        with (
            patch.object(
                sys, "argv", ["reelwit", WATCH, "--cache", str(self.cache), *flags]
            ),
            redirect_stdout(output),
            redirect_stderr(io.StringIO()),
        ):
            reelwit.main()
        return json.loads(output.getvalue().splitlines()[-1])

    def test_quick_then_speech_reuses_media_and_visual_index(self):
        with patch("listen.transcribe") as asr:
            cold = self.cli("--quick")
            self.assertEqual(cold["origin"], "youtube")
            self.assertFalse(cold["visual_cache"])
            self.captions.assert_not_called()
            warm = self.cli("--transcribe")
            self.assertTrue(warm["visual_cache"])
            self.assertEqual(warm["cache"], cold["cache"])
            self.assertEqual(warm["speech_source"], "YouTube manual")
            again = self.cli("--transcribe", "--captions", "required")
            self.assertEqual(again["origin"], "cache")
            asr.assert_not_called()
        self.ydl.process_ie_result.assert_called_once()
        self.captions.assert_called_once()
        self.assertEqual(self.transfer.call_count, 2)
        self.assertNotIn("secret", json.dumps(again))

    def test_different_height_must_obey_new_limit(self):
        with youtube.prepare(self.args("--height", "240")) as source:
            self.assertEqual(source.meta["height"], 180)
        with self.assertRaisesRegex(ValueError, "resolution limit"), youtube.prepare(
            self.args("--height", "144")
        ):
            self.fail("Accepted an oversized stream")
        self.assertEqual(self.ydl.process_ie_result.call_count, 2)
        self.assertTrue(source.path.exists())

    def test_refresh_and_same_size_corruption_force_new_download(self):
        with youtube.prepare(
            self.args(url=f"https://youtu.be/{ID}?si=private")
        ) as first:
            self.assertEqual(first.meta["media_duration"], 6)
            self.assertEqual(first.meta["url"], WATCH)
        with youtube.prepare(self.args()) as cached:
            self.assertEqual(cached.mode, "cache")
            self.assertEqual(cached.root, first.root)
        first.path.write_bytes(b"x" * first.path.stat().st_size)
        with youtube.prepare(self.args()) as repaired:
            self.assertEqual(repaired.path.read_bytes(), self.movie.read_bytes())
        with youtube.prepare(self.args("--refresh")) as refreshed:
            self.assertEqual(refreshed.mode, "youtube")
        self.assertEqual(self.ydl.process_ie_result.call_count, 3)
        self.assertEqual(self.captions.call_count, 3)

    def test_failed_refresh_preserves_last_valid_copy(self):
        with youtube.prepare(self.args()) as first:
            original = first.path.read_bytes()
        self.ydl.extract_info.return_value["duration"] = 20
        with self.assertRaisesRegex(ValueError, "Incomplete video"), youtube.prepare(
            self.args("--refresh")
        ):
            self.fail("Incomplete transfer accepted")
        self.assertEqual(first.path.read_bytes(), original)
        self.assertFalse(list(first.path.parent.glob("transfer-*")))
        with youtube.prepare(self.args()) as cached:
            self.assertEqual(cached.mode, "cache")

    def test_discard_removes_only_media_even_on_processing_error(self):
        for error in (False, True):
            with self.subTest(error=error):
                expected = (
                    self.assertRaises(InterruptedError) if error else nullcontext()
                )
                with expected, youtube.prepare(self.args("--discard-media")) as source:
                    self.assertTrue(source.path.is_file())
                    notes = source.root / "notes.jsonl"
                    notes.write_bytes(b"keep")
                    if error:
                        raise InterruptedError
                self.assertFalse(source.path.exists())
                self.assertEqual(notes.read_bytes(), b"keep")
        self.assertEqual(self.ydl.process_ie_result.call_count, 2)

    def test_expiration_skips_active_recent_and_unrelated_entries(self):
        base = self.cache / "youtube"
        with youtube.prepare(self.args()) as source:
            notes = source.root / "notes.jsonl"
            notes.write_bytes(b"keep")
            expires = (source.path.parent / "source.json").stat().st_mtime + 7 * 86400
            youtube.prune(base, now=expires + 1)
            self.assertTrue(source.path.exists())
        for name, schema in (("personal", youtube.SCHEMA), ("a" * 64, "other")):
            folder = base / name
            folder.mkdir()
            youtube.commit(folder / "source.json", dict(schema=schema))
            (folder / "media.bin").write_bytes(b"keep")
        youtube.prune(base, now=expires - 1)
        self.assertTrue(source.path.exists())
        youtube.prune(base, now=expires + 60)
        self.assertFalse(source.path.exists())
        for path in (
            notes,
            base / "personal/media.bin",
            base / ("a" * 64) / "media.bin",
        ):
            self.assertEqual(path.read_bytes(), b"keep")

    def test_cold_range_uses_overrides_and_requests_only_selected_interval(self):
        args = self.args(
            "--start",
            "1.75",
            "--end",
            "3.75",
            "--height",
            "240",
            url=WATCH + "&t=1&end=5",
        )
        with youtube.prepare(args) as src:
            self.dlp.utils.download_range_func.assert_called_once_with(
                None, [(1.75, 3.75)]
            )
            self.assertEqual(src.meta["height_limit"], 240)
            self.assertEqual(src.meta["media_duration"], 2)
            self.assertEqual(src.captions["settings"]["offset"], 1.75)
        with youtube.prepare(
            self.args("--height", "240", url=WATCH + "&t=1.75&end=3.75")
        ) as warm:
            self.assertEqual(warm.mode, "cache")
        self.transfer.assert_called_once()

    def test_cached_range_clips_cues_and_restores_original_citations(self):
        with youtube.prepare(self.args()) as full:
            self.assertEqual(len(full.captions["segments"]), 4)
        with youtube.prepare(self.args(url=WATCH + "&t=1.75&end=3.75")) as clip:
            self.assertEqual(clip.mode, "cached-range")
            self.assertEqual(clip.meta["media_duration"], 2)
            self.assertEqual(clip.captions["settings"]["offset"], 1.75)
            self.assertEqual(
                clip.captions["segments"],
                [
                    dict(t=0, end=0.75, text="first"),
                    dict(t=1.5, end=2, text="last"),
                ],
            )
            answer = dict(
                verification=dict(target_seconds=[1.5, 2]),
                evidence=[dict(t=0), dict(t=1.5)],
            )
            chapters = [dict(t=1.5, id=1, first_segment=1, last_segment=1)]
            v = dict(times=[0, 1.5], duration=2)
            data = youtube.links(clip, v, [answer], chapters, at=0.5)
            self.assertEqual(data["cells"][0]["url"], WATCH + "&t=1s")
            self.assertEqual(
                data["at"], dict(local=0.5, absolute=2.25, url=WATCH + "&t=2s")
            )
            self.assertEqual(data["chapters"][0]["url"], WATCH + "&t=3s")
            self.assertEqual(answer["youtube"], data["cells"])
            self.assertEqual(youtube.read(clip.root / "links.json"), data)
            self.assertIn(
                WATCH + "&t=3s",
                (clip.root / "timestamps.md").read_text(encoding="utf8"),
            )
            memo = dict(
                chapters=chapters, segments=[dict(id=1, t=1.5, end=2, raw="last")]
            )
            guide, _ = reelwit.source_guide(clip.root, memo, clip, "test")
            self.assertIn(WATCH + "&t=3s", guide.read_text(encoding="utf8"))
        self.transfer.assert_called_once()
        self.assertTrue(full.path.exists())

    def test_missing_captions_auto_falls_back_required_fails_off_skips(self):
        self.captions.return_value = ""
        with patch(
            "listen.transcribe",
            return_value=dict(language="en", device="cpu", segments=[]),
        ) as asr:
            result = self.cli("--transcribe")
            self.assertEqual(result["speech_source"], "Whisper")
            self.assertTrue(result["caption_warning"])
            with self.assertRaisesRegex(ValueError, "No usable YouTube captions"):
                self.cli("--transcribe", "--captions", "required")
            asr.assert_called_once()
            self.captions.reset_mock()
            self.cli("--transcribe", "--captions", "off")
            self.captions.assert_not_called()
            self.assertEqual(asr.call_count, 2)
        self.ydl.process_ie_result.assert_called_once()

    def test_caption_transport_failure_with_warm_media(self):
        with youtube.prepare(self.args("--at", "0")) as source:
            self.assertIsNone(source.captions)
        self.captions.assert_not_called()
        self.transfer.side_effect = RuntimeError("offline")
        with youtube.prepare(self.args()) as fallback:
            self.assertIsNone(fallback.captions)
            self.assertTrue(fallback.warning)
        with self.assertRaisesRegex(RuntimeError, "offline"), youtube.prepare(
            self.args("--captions", "required")
        ):
            self.fail("Required captions were missing")


if __name__ == "__main__":
    unittest.main()
