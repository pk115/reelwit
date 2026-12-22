"""Offline tests for ReelWit video links and timestamp parsing."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rw_links import link, parse_url, seconds

ID = "A2-b_Cd3e45"
WATCH = f"https://www.youtube.com/watch?v={ID}"


class TimeTests(unittest.TestCase):
    def test_times_on_the_source_timeline(self):
        for text, expected in (
            ("0", 0),
            (".125", 0.125),
            (" 61.25 ", 61.25),
            ("2:04.75", 124.75),
            ("61:02", 3662),
            ("1:02:03.5", 3723.5),
            ("1h2m3.5s", 3723.5),
            ("2h", 7200),
            ("1h5s", 3605),
            ("3m", 180),
            ("90s", 90),
        ):
            with self.subTest(text=text):
                self.assertIsInstance(seconds(text), float)
                self.assertEqual(seconds(text), expected)

    def test_bad_times(self):
        for text in (
            "",
            " ",
            "-1",
            "nan",
            "inf",
            "1e3",
            "9" * 500,
            "1:60",
            "1:60:00",
            "1::05",
            "1:02:03:04",
            "1.2:03",
            "1s2m",
            "3m3m",
            "s",
            "2s extra",
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                seconds(text)


class LinkTests(unittest.TestCase):
    def test_local_paths(self):
        for path in (
            r"C:\My Clips\เรื่อง.mp4",
            r"C:\youtube.com/archive.mp4",
            "D:/my-video.mov",
            r"\\server\share\a.mp4",
            "/tmp/one:two.mp4",
            "../some/reel.mp4",
            "live/test.webm",
            "a.mp4",
            "clips.v2/example.mov",
            Path("local.avi"),
        ):
            with self.subTest(path=path):
                self.assertIsNone(parse_url(path))

    def test_single_video_canonicalization(self):
        for url in (
            WATCH,
            f"http://youtube.com:80/watch?list=abc&v={ID}&index=2",
            f"https://M.YouTube.COM:443/live/{ID}?si=secret",
            f"https://music.youtube.com/watch?v={ID}&feature=shared",
            f"youtube.com/embed/{ID}/",
            f"https://www.youtube-nocookie.com/embed/{ID}",
            f"https://youtube-nocookie.com/embed/{ID}",
            f"youtu.be/{ID}?si=abc",
        ):
            with self.subTest(url=url):
                video = parse_url(url)
                self.assertEqual((video.id, video.url), (ID, WATCH))
                self.assertEqual(
                    (video.start, video.end, video.short), (0, None, False)
                )

    def test_shorts_and_times(self):
        video = parse_url(f"https://www.youtube.com/shorts/{ID}?t=1m2.5s&end=80")
        self.assertTrue(video.short)
        self.assertEqual(video.url, WATCH)
        self.assertEqual((video.start, video.end), (62.5, 80))
        self.assertEqual(parse_url(f"https://youtu.be/{ID}#t=1h2m3s").start, 3723)
        video = parse_url(WATCH + "&start=1%3A10&end=80.2")
        self.assertEqual((video.start, video.end), (70, 80.2))

    def test_reject_other_authorities_and_protocols(self):
        for origin in (
            "https://youtube.com.example.org",
            "https://badyoutube.com",
            "https://youtube.com@evil.test",
            "https://u:p@youtube.com",
            "https://@youtube.com",
            "https://www.youtube.com:8000",
            "https://youtube.com:80",
            "https://youtube.com:",
            "https://you\ntube.com",
            "https://youtu.be.evil.test",
            "https://studio.youtube.com",
            "youtube.com.evil.test",
            "me@youtube.com",
            "https://example.org",
            "//example.org",
            "ftp://youtube.com",
            "x://youtube.com",
            "file://",
        ):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                parse_url(f"{origin}/watch?v={ID}")

    def test_reject_non_video_urls_and_invalid_ids(self):
        for url in (
            "https://youtube.com/playlist?list=abc",
            "https://youtube.com/embed/videoseries?list=abc",
            "https://www.youtube-nocookie.com/embed/videoseries?list=abc",
            "https://youtube.com/watch?list=a",
            f"https://youtube-nocookie.com/watch?v={ID}",
            f"https://youtu.be/{ID}/more",
            f"https://youtube.com/redirect?v={ID}",
            f"https://youtube.com/@{ID}",
            f"https://youtube.com/shorts/{ID}/extra",
            f"{WATCH}&v=abcdefghijk",
            WATCH[:-1],
            WATCH + "x",
            WATCH[:-1] + "%2F",
        ):
            with self.subTest(url=url), self.assertRaises(ValueError):
                parse_url(url)

    def test_reject_bad_ranges(self):
        for suffix in (
            "&t=-1",
            "&start=",
            "&t=12s&t=5",
            "&t=2#t=3",
            "&end=nan",
            "&start=30&end=29",
            "&t=1m&end=60",
            "#t=bad",
        ):
            with self.subTest(suffix=suffix), self.assertRaises(ValueError):
                parse_url(WATCH + suffix)

    def test_citation_round_trip(self):
        self.assertEqual(link(ID, 0), WATCH + "&t=0s")
        self.assertEqual(link(ID, 0.000001), WATCH + "&t=0s")
        self.assertEqual(link(ID, 61.99), WATCH + "&t=61s")
        self.assertEqual(parse_url(link(ID, 3723.5)).start, 3723)
        with self.assertRaises(ValueError):
            link(ID + "&list=abc", 0)
        with self.assertRaises(ValueError):
            link(ID, -0.1)


if __name__ == "__main__":
    unittest.main()
