"""Read YouTube timed text from yt-dlp metadata, returning clip-local speech."""

import html
import json
import math
import re
import time
from http.client import HTTPException, HTTPSConnection
from urllib.parse import parse_qs, urlsplit

_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_MAX_BYTES = 16 * 1024 * 1024
_FORMATS = ("json3", "vtt")
_TIME = r"((?:[0-9]{2,6}:)?[0-5][0-9]:[0-5][0-9]\.[0-9]{3})"
_TIMING = re.compile(rf"{_TIME}\s+-->\s+{_TIME}(?:\s|$)")


def _formats(items):
    for item in items:
        if not isinstance(item, dict) or item.get("ext") not in _FORMATS:
            continue
        url = item.get("url")
        if not isinstance(url, str):
            continue
        try:
            parts = urlsplit(url)
            query = parse_qs(parts.query, max_num_fields=128)
        except ValueError:
            continue
        if (
            parts.scheme == "https"
            and parts.netloc.lower() in _HOSTS
            and parts.path == "/api/timedtext"
            and not parts.fragment
        ):
            yield parts, item["ext"], "tlang" in query


def _tracks(info, lang):
    audio = str(info.get("language") or "").lower()
    auto = info.get("automatic_captions")
    if audio in ("", "und") and isinstance(auto, dict):
        for key in auto:
            if isinstance(key, str) and key.endswith("-orig"):
                audio = key.removesuffix("-orig").lower()
                break
    candidates = []
    for group, kind in (("subtitles", "manual"), ("automatic_captions", "automatic")):
        tracks = info.get(group)
        if not isinstance(tracks, dict):
            continue
        for label, formats in tracks.items():
            if not isinstance(formats, list) or not isinstance(label, str):
                continue
            # yt-dlp also lists the original ASR track under its bare language.
            code = label.removesuffix("-orig")
            if not re.fullmatch(r"[a-zA-Z]{2,3}(?:-[a-zA-Z0-9]{1,8})*", code):
                continue
            exact = code.lower() == lang
            if lang != "auto" and not exact and not code.lower().startswith(lang + "-"):
                continue
            original = code != label or code.lower() == audio
            for parts, ext, translated in _formats(formats):
                if translated and lang == "auto":
                    # An arbitrary target from YouTube's list is not a language guess.
                    continue
                rank = (
                    not exact,
                    translated,
                    lang == "auto" and not original,
                    kind != "manual",
                    _FORMATS.index(ext),
                    code == label,
                )
                candidates.append(
                    (rank, parts, code, "translated" if translated else kind, ext)
                )
    seen = set()
    for _, parts, code, kind, ext in sorted(candidates, key=lambda item: item[0]):
        if parts not in seen:
            seen.add(parts)
            yield parts, code, kind, ext


def _download(parts, timeout):
    # HTTPSConnection does not follow redirects. Only the validated host and
    # request target are sent. Signed queries must never reach logs or caches.
    conn = HTTPSConnection(parts.netloc, timeout=timeout)
    try:
        conn.request("GET", parts.path + "?" + parts.query)
        with conn.getresponse() as response:
            if response.status == 429:
                return None  # Respect rate limiting across the remaining tracks.
            if response.status != 200:
                return ""
            data = response.read(_MAX_BYTES + 1)
            return data.decode("utf-8-sig") if len(data) <= _MAX_BYTES else ""
    finally:
        conn.close()


def _json3(text):
    doc = json.loads(text)
    if not isinstance(doc, dict) or not isinstance(doc.get("events"), list):
        return
    for event in doc["events"]:
        if not isinstance(event, dict) or not isinstance(event.get("segs"), list):
            continue
        try:
            start = float(event["tStartMs"]) / 1000
            end = start + float(event["dDurationMs"]) / 1000
        except (KeyError, TypeError, ValueError, OverflowError):
            continue
        # Spaces belong to the fragments. In particular, never insert extra
        # spaces between Thai words or before punctuation.
        cue = "".join(
            s["utf8"]
            for s in event["segs"]
            if isinstance(s, dict) and isinstance(s.get("utf8"), str)
        )
        if 0 <= start < end < math.inf:
            yield start, end, cue


def _seconds(stamp):
    seconds = 0
    for part in stamp.split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def _vtt(text):
    for block in re.split(r"\n[ \t]*\n", text.replace("\r\n", "\n")):
        lines = block.strip().splitlines()
        if not lines or lines[0].startswith(("NOTE", "STYLE", "REGION")):
            continue
        i = 0 if "-->" in lines[0] else 1  # Optional cue ID.
        if len(lines) <= i + 1 or not (match := _TIMING.match(lines[i])):
            continue
        start, end = map(_seconds, match.groups())
        cue = re.sub(r"<[^<>\n]+>", "", "\n".join(lines[i + 1 :]))
        yield start, end, html.unescape(cue)


def _segments(cues, offset, duration, rolling):
    rows = []
    previous, last_end = [], -1
    for start, end, cue in sorted(cues, key=lambda c: c[0]):
        if end <= start:
            continue
        if start >= offset + duration:
            break
        words = cue.split()
        if not words:
            continue
        # Rolling captions repeat the previous line, sometimes in a very short
        # intermediate cue. Process that context even if it precedes the clip.
        shared = 0
        if rolling and start <= last_end + 0.1:
            for size in range(min(len(previous), len(words), 64), 0, -1):
                if previous[-size:] == words[:size]:
                    shared = size
                    break
        previous, last_end = words, end
        t = max(0.0, round(start - offset, 3))
        stop = min(duration, round(end - offset, 3))
        if t < stop and shared < len(words):
            rows.append(dict(t=t, end=stop, text=" ".join(words[shared:])))
    return rows


def fetch(info, lang, offset, duration):
    """Return a listen-compatible transcript or None so local ASR can run."""
    begin = time.perf_counter()
    if not isinstance(info, dict) or not (
        0 <= offset < math.inf and 0 < duration < math.inf
    ):
        return None
    for attempt, (parts, code, kind, ext) in enumerate(_tracks(info, lang.lower())):
        remaining = 12 - (time.perf_counter() - begin)
        if attempt >= 4 or remaining <= 0:
            break
        try:
            text = _download(parts, min(5, remaining))
            if text is None:
                break
            if not text:
                continue
            cues = _json3(text) if ext == "json3" else _vtt(text)
            rows = _segments(cues, offset, duration, kind != "manual")
        except (HTTPException, OSError, ValueError, RecursionError):
            continue
        if rows:
            return dict(
                duration=duration,
                settings=dict(
                    model="youtube-captions",
                    version=1,
                    lang=lang,
                    kind=kind,
                    format=ext,
                    offset=offset,
                ),
                language=code,
                device="youtube-captions",
                segments=rows,
                seconds=round(time.perf_counter() - begin, 3),
            )
    return None
