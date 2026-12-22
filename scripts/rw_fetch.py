"""Isolated yt-dlp worker. Exchange only whitelisted metadata with the parent."""

import json
import math
from pathlib import Path
import re
import shutil
import sys


def quality(duration, short, requested):
    if requested:
        return requested
    # Limit the shorter side, including for portrait Shorts.
    return 720 if short or duration <= 1800 else 480 if duration <= 5400 else 360


def selector(cap, portrait=False):
    # Prefer a stream pair with audio, with progressive streams as fallback.
    # Permit both portrait and landscape encodings. Prefer H.264 for CPU decoding.
    options = []
    for edge in (("width", "height") if portrait else ("height", "width")):
        limit = f"[{edge}<={cap}][protocol=https]"
        options.extend(
            [
                f"bv{limit}[vcodec^=avc1]+ba[ext=m4a][protocol=https]",
                f"bv{limit}+ba[protocol=https]",
                f"b{limit}",
            ]
        )
    return "/".join(options)


def fetch(job):
    runtime = Path.home() / ".cache/reelwit-runtime/youtube"
    if sys.prefix == sys.base_prefix and runtime.is_dir():
        sys.path.insert(0, str(runtime))
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import yt_dlp
    from yt_dlp.version import __version__
    from yt_dlp.utils import download_range_func
    import rw_captions

    vid = job["id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", vid):
        raise ValueError("Invalid video ID")
    url = "https://www.youtube.com/watch?v=" + vid
    opts = dict(
        noplaylist=True,
        quiet=True,
        no_warnings=True,
        noprogress=True,
        cachedir=False,
        socket_timeout=20,
        retries=2,
        extractor_retries=1,
        fragment_retries=2,
        continuedl=False,
        overwrites=True,
        allow_unplayable_formats=False,
        outtmpl="source.%(ext)s",
        merge_output_format="mkv",
        restrictfilenames=True,
    )
    if shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=False, process=False)
        if info.get("id") != vid or info.get("_type", "video") != "video":
            raise ValueError("Expected one YouTube video")
        if info.get("is_live") or info.get("live_status") in (
            "is_upcoming",
            "is_live",
            "post_live",
        ):
            raise ValueError("Use a completed, archived video")
        if info.get("availability") in (
            "private",
            "needs_auth",
            "premium_only",
            "subscriber_only",
        ):
            raise ValueError("This video requires restricted access")
        full = float(info.get("duration") or 0)
        start = job["start"]
        end = job["end"] if job["end"] is not None else full
        if not (0 <= start < end <= full < math.inf):
            raise ValueError("Invalid interval or unavailable video duration")
        limit = quality(full, job["short"], job["height"])
        meta = dict(
            id=vid,
            url=url,
            full_duration=full,
            start=start,
            end=end,
            short=job["short"],
            title=str(info.get("title") or "")[:400],
            uploader=str(info.get("uploader") or "")[:200],
            license=str(info.get("license") or "")[:200],
            height_limit=limit,
            yt_dlp=__version__,
        )
        if job["captions"]:
            transcript = rw_captions.fetch(info, job["lang"], start, end - start)
            if transcript:
                Path("captions.json").write_text(
                    json.dumps(transcript, ensure_ascii=False), encoding="utf8"
                )
        if job["media"]:
            shape = max(
                (
                    f
                    for f in info.get("formats", [])
                    if f.get("vcodec") not in ("none", None)
                ),
                key=lambda f: f.get("height") or 0,
                default={},
            )
            portrait = (shape.get("height") or 0) > (shape.get("width") or 0)
            ydl.format_selector = ydl.build_format_selector(selector(limit, portrait))
            if start or end < full:
                ydl.params.update(
                    download_ranges=download_range_func(None, [(start, end)]),
                    force_keyframes_at_cuts=True,
                )
            result = ydl.process_ie_result(info, download=True)
            if not result or ydl._download_retcode:
                raise RuntimeError("Media transfer did not complete")
            meta["format_id"] = str(result.get("format_id") or "")
        Path("result.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf8"
        )


if __name__ == "__main__":
    try:
        fetch(json.load(sys.stdin))
    except Exception as exc:
        # yt-dlp and FFmpeg failures can contain signed transport URLs.
        msg = str(exc).lower()
        if isinstance(exc, ModuleNotFoundError):
            cause = "yt-dlp or a dependency is missing. See references/runtime.md."
        elif isinstance(exc, ValueError) and msg.startswith(
            (
                "invalid interval",
                "expected one",
                "use a completed",
                "this video requires",
            )
        ):
            cause = str(exc)
        elif "429" in msg or "too many requests" in msg:
            cause = "YouTube rate limit. Try again later."
        elif "sign in" in msg or "private" in msg or "age-restricted" in msg:
            cause = "YouTube requires sign-in or restricted access."
        elif "requested format" in msg:
            cause = "No playable format within this resolution limit."
        elif "403" in msg:
            cause = "YouTube rejected the transfer (403)."
        elif "ffmpeg" in msg:
            cause = "FFmpeg could not retrieve or merge the requested streams."
        else:
            cause = f"YouTube request failed ({type(exc).__name__}). Check availability and update yt-dlp."
        Path("failure.txt").write_text(cause, encoding="utf8")
        sys.exit(1)
