"""Parse a single YouTube video and its source timestamps without network access."""

from dataclasses import dataclass
import math
import re
from urllib.parse import parse_qs, urlsplit

_YOUTUBE = {"youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com"}
_EMBED = {"youtube-nocookie.com", "www.youtube-nocookie.com"}
_WATCH = "https://www.youtube.com/watch?v="
_CLOCK = re.compile(r"(?:([0-9]+):([0-5][0-9])|([0-9]+)):([0-5][0-9](?:\.[0-9]+)?)")
_DECIMAL = r"(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
_UNITS = re.compile(rf"(?:([0-9]+)h)?(?:([0-9]+)m)?(?:({_DECIMAL})s)?")


def seconds(text):
    """Read seconds, MM:SS, HH:MM:SS or a YouTube duration such as 1h2m3.5s."""
    value = str(text).strip().lower()
    if isinstance(text, float):
        result = float(text)
    elif re.fullmatch(_DECIMAL, value):
        result = float(value)
    elif match := _CLOCK.fullmatch(value):
        h, m, minutes, s = match.groups()
        result = 3600 * float(h or 0) + 60 * float(m or minutes) + float(s)
    elif value and (match := _UNITS.fullmatch(value)):
        h, m, s = match.groups()
        result = 3600 * float(h or 0) + 60 * float(m or 0) + float(s or 0)
    else:
        raise ValueError("Expected seconds, MM:SS, HH:MM:SS or a time like 1m30s")
    if not math.isfinite(result) or result < 0:
        raise ValueError("Timestamp must be finite and nonnegative")
    return result


def _video_id(value):
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{11}", value):
        raise ValueError("Expected an 11-character YouTube video ID")
    return value


@dataclass(frozen=True)
class Video:
    id: str
    start: float = 0.0
    end: float | None = None
    short: bool = False

    @property
    def url(self):
        return _WATCH + self.id


def parse_url(text):
    """Return None for local files. Reject unsupported or ambiguous URLs."""
    text = str(text).strip()
    if text.startswith("\\") or re.match(r"[A-Za-z]:(?!//)", text):
        return None  # Windows drives and UNC paths
    authority, slash, _ = text.partition("/")
    if text.startswith("//"):
        text = "https:" + text
    elif slash and any(
        domain in authority.lower()
        for domain in ("youtu.be", "youtube.com", "youtube-nocookie.com")
    ):
        text = "https://" + text
    elif not re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", text):
        return None

    if re.search(r"[\x00-\x20\x7f\\]", text):
        raise ValueError("Invalid characters in URL")
    parts = urlsplit(text)
    host = parts.hostname
    port = {"http": 80, "https": 443}.get(parts.scheme)
    if (
        not port
        or host not in _YOUTUBE | _EMBED | {"youtu.be"}
        or parts.netloc.lower() not in {host, f"{host}:{port}"}
    ):
        raise ValueError("Expected an HTTP or HTTPS YouTube video URL")

    query = parse_qs(parts.query, keep_blank_values=True, max_num_fields=128)
    fragment = parse_qs(parts.fragment, keep_blank_values=True, max_num_fields=128)
    path = parts.path.removesuffix("/")
    short = False
    if host == "youtu.be":
        video_id = path.removeprefix("/")
    elif path == "/watch" and host in _YOUTUBE:
        ids = query.get("v", [])
        if len(ids) != 1:
            raise ValueError("A watch URL must identify one video")
        video_id = ids[0]
    else:
        kind, _, video_id = path.removeprefix("/").partition("/")
        kinds = {"embed"} if host in _EMBED else {"embed", "shorts", "live"}
        # The playlist embed route "videoseries" also fits the video ID pattern.
        if kind not in kinds or path == "/embed/videoseries":
            raise ValueError("Unsupported YouTube URL. Choose a single video")
        short = kind == "shorts"

    starts = query.get("t", []) + query.get("start", []) + fragment.get("t", [])
    ends = query.get("end", [])
    if len(starts) > 1 or len(ends) > 1:
        raise ValueError("Specify at most one start and one end timestamp")
    start = seconds(starts[0]) if starts else 0.0
    end = seconds(ends[0]) if ends else None
    if end is not None and end <= start:
        raise ValueError("End must follow the start timestamp")
    return Video(_video_id(video_id), start, end, short)


def link(video_id, t):
    """Cite the whole second at or just before a source timestamp."""
    return f"{_WATCH}{_video_id(video_id)}&t={math.floor(seconds(t))}s"
