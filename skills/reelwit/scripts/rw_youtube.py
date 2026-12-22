"""Local YouTube cache. Signed URLs and transport credentials stay in the worker."""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

import rw_links

TTL = 7 * 86400
SCHEMA = "reelwit-4.1"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    try:
        data = json.loads(path.read_bytes())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def commit(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(json.dumps(value, ensure_ascii=False).encode())
    tmp = Path(f.name)
    try:
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def safe_dir(path):
    path.mkdir(exist_ok=True, parents=True)
    if (
        path.is_symlink()
        or path.is_junction()
        or path.resolve().parent != path.parent.resolve()
    ):
        raise ValueError("Use a regular cache directory")
    return path


@contextmanager
def lock(folder, wait=0):
    # The OS releases this advisory lock even if a worker is interrupted.
    handle = folder / ".active"
    if handle.is_symlink():
        raise ValueError("Invalid cache lock")
    with handle.open("a+b") as f:
        deadline = time.monotonic() + wait
        while True:
            f.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                if time.monotonic() >= deadline:
                    msg = (
                        "ReelWit setup is busy"
                        if wait
                        else "This YouTube cache entry is busy"
                    )
                    raise BlockingIOError(msg + ". Retry shortly.") from exc
                time.sleep(0.25)
        yield


def prune(base, now=None):
    """Expire only ReelWit's own media. Keep the user's derived analysis."""
    now = time.time() if now is None else now
    for p in base.glob("*/source.json"):
        folder = p.parent
        if (
            not re.fullmatch(r"[0-9a-f]{64}", folder.name)
            or folder.resolve().parent != base.resolve()
        ):
            continue
        try:
            if (
                folder.is_symlink()
                or folder.is_junction()
                or p.is_symlink()
                or now - p.stat().st_mtime < TTL
            ):
                continue
            with lock(folder):
                meta = read(p)
                media = folder / "media.bin"
                if (
                    meta.get("schema") == SCHEMA
                    and now - p.stat().st_mtime >= TTL
                    and not media.is_symlink()
                ):
                    media.unlink(missing_ok=True)
        except OSError:
            continue


def inspect_media(path, expected):
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        w, h = stream.width, stream.height
        seconds = float(
            stream.duration * stream.time_base
            if stream.duration
            else (container.duration or 0) / 1e6
        )
        if (
            not w
            or not h
            or not seconds
            or next(container.decode(stream), None) is None
        ):
            raise ValueError("No usable video stream")
        if abs(seconds - expected) > max(1.2, expected * 0.001):
            raise ValueError(
                f"Incomplete video. Expected {expected:.2f}s, received {seconds:.2f}s."
            )
        return dict(
            width=w,
            height=h,
            media_duration=round(seconds, 4),
            audio=bool(container.streams.audio),
        )


def request(job, work):
    worker = Path(__file__).resolve().with_name("rw_fetch.py")
    # No user yt-dlp config files, shell, cookies or third-party plugins.
    try:
        rc = subprocess.run(
            [sys.executable, "-I", "-B", "-X", "utf8", str(worker)],
            cwd=work,
            input=json.dumps(job).encode(),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=1800 if job["media"] else 90,
        ).returncode
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("YouTube transfer timed out.") from exc
    meta = read(work / "result.json")
    if rc or meta.get("id") != job["id"]:
        fail = work / "failure.txt"
        raise RuntimeError(
            fail.read_text(encoding="utf8")
            if fail.exists()
            else "YouTube transfer failed."
        )
    return meta, read(work / "captions.json") or None


def make_slice(src, work, start, end):
    target = work / "source.mp4"
    command = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(start),
        "-i",
        str(src),
        "-t",
        str(end - start),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-fps_mode",
        "passthrough",
        "-c:a",
        "aac",
        "-map_metadata",
        "-1",
        str(target),
    ]
    subprocess.run(command, check=True, timeout=1800)
    return target


def cut_captions(caps, start, end):
    if not caps:
        return None
    rows = []
    for item in caps.get("segments", []):
        lo, hi = max(item["t"], start), min(item["end"], end)
        if hi > lo:
            rows.append(dict(item, t=round(lo - start, 3), end=round(hi - start, 3)))
    if rows:
        return dict(
            caps,
            segments=rows,
            duration=end - start,
            settings=dict(caps["settings"], offset=start),
        )


def key(vid, start, end, short, height):
    return hashlib.sha256(
        json.dumps(
            [
                SCHEMA,
                vid,
                float(start),
                float(end) if end is not None else None,
                short,
                height,
            ]
        ).encode()
    ).hexdigest()


def cached(folder, vid):
    meta = read(folder / "source.json")
    file = folder / "media.bin"
    if (
        meta.get("schema") == SCHEMA
        and meta.get("id") == vid
        and file.is_file()
        and not file.is_symlink()
        and file.stat().st_size == meta.get("bytes")
        and digest(file) == meta.get("sha256")
    ):
        return meta
    return {}


@dataclass
class Source:
    path: Path
    root: Path
    meta: dict
    captions: dict | None
    mode: str
    warning: str = ""


@contextmanager
def prepare(a):
    spec = rw_links.parse_url(a.video)
    cache = a.cache.expanduser().resolve()
    if spec is None:
        if (
            a.start is not None
            or a.end is not None
            or a.height
            or a.discard_media
            or a.captions != "auto"
        ):
            raise ValueError(
                "Use a YouTube URL for --start, --end, --height, --discard-media or --captions"
            )
        src = Path(a.video).expanduser().resolve(strict=True)
        a.lang = a.lang or "th"
        yield Source(src, cache / digest(src), {}, None, "local")
        return
    a.lang = a.lang or "auto"
    start = a.start if a.start is not None else spec.start
    end = a.end if a.end is not None else spec.end
    if (
        not math.isfinite(start)
        or start < 0
        or (end is not None and not start < end < math.inf)
    ):
        raise ValueError("The YouTube interval must have start < end")
    need_caps = not (a.quick or a.at is not None or a.captions == "off")
    base = safe_dir(cache / "youtube")
    prune(base)
    folder = safe_dir(base / key(spec.id, start, end, spec.short, a.height))
    media = folder / "media.bin"
    marker = folder / "source.json"
    capfile = "caps-" + hashlib.sha256(a.lang.encode()).hexdigest()[:16] + ".json"
    with lock(folder):
        meta = {} if a.refresh else cached(folder, spec.id)
        cap = read(folder / capfile) if meta and need_caps else {}
        mode = "cache" if meta else "youtube"
        warning = ""
        try:
            with tempfile.TemporaryDirectory(dir=folder, prefix="transfer-") as name:
                work = Path(name)
                if not meta and (start or end is not None) and not a.refresh:
                    full_dir = base / key(spec.id, 0, None, spec.short, a.height)
                    if (
                        full_dir.is_dir()
                        and full_dir.resolve().parent == base
                        and not full_dir.is_symlink()
                        and not full_dir.is_junction()
                    ):
                        with lock(full_dir):
                            full = cached(full_dir, spec.id)
                            if full:
                                stop = full["full_duration"] if end is None else end
                                if not start < stop <= full["full_duration"]:
                                    raise ValueError(
                                        "Requested range outside the YouTube video"
                                    )
                                make_slice(full_dir / "media.bin", work, start, stop)
                                meta = dict(full, start=start, end=stop)
                                mode = "cached-range"
                                if need_caps:
                                    cap = cut_captions(
                                        read(full_dir / capfile), start, stop
                                    )
                                (full_dir / "source.json").touch()
                if not meta or need_caps and not cap:
                    job = dict(
                        id=spec.id,
                        lang=a.lang,
                        start=start,
                        end=end,
                        short=spec.short,
                        height=a.height,
                        media=not bool(meta),
                        captions=need_caps,
                    )
                    try:
                        new, cap = request(job, work)
                    except RuntimeError:
                        if not meta or a.captions == "required":
                            raise
                        warning = "Could not refresh YouTube captions. Trying local transcription."
                    else:
                        if not meta:
                            meta = new
                if mode != "cache":
                    files = [
                        p
                        for p in work.glob("source.*")
                        if p.suffix in (".mkv", ".webm", ".mp4", ".mov")
                    ]
                    if len(files) != 1:
                        raise RuntimeError("Expected a single merged video.")
                    tmp = files[0]
                    meta.update(inspect_media(tmp, meta["end"] - meta["start"]))
                    if min(meta["width"], meta["height"]) > meta["height_limit"]:
                        raise ValueError(
                            "Selected video exceeds the requested resolution limit"
                        )
                    meta.update(
                        schema=SCHEMA, sha256=digest(tmp), bytes=tmp.stat().st_size
                    )
                    tmp.replace(media)
                    for old in folder.glob("caps-*.json"):
                        if re.fullmatch(r"caps-[0-9a-f]{16}\.json", old.name):
                            old.unlink(missing_ok=True)
                    commit(marker, meta)
                else:
                    marker.touch()
                if need_caps and cap:
                    commit(folder / capfile, cap)
                elif need_caps:
                    if a.captions == "required":
                        raise ValueError(
                            "No usable YouTube captions for this interval and language"
                        )
                    warning = (
                        warning
                        or "No usable YouTube captions. Trying local transcription."
                    )
            root = safe_dir(folder / meta["sha256"])
            yield Source(
                media, root, meta, cap if need_caps and cap else None, mode, warning
            )
        finally:
            if a.discard_media and read(marker).get("schema") == SCHEMA:
                media.unlink(missing_ok=True)


def links(source, v, answers=(), chapters=(), at=None):
    """Keep the compact grid protocol unchanged. Map relative seconds to the source."""
    meta = source.meta

    def point(t):
        absolute = round(meta["start"] + float(t), 3)
        return dict(
            local=round(float(t), 3),
            absolute=absolute,
            url=rw_links.link(meta["id"], absolute),
        )

    cells = [point(t) for t in v["times"]]
    data = dict(
        url=meta["url"],
        offset=meta["start"],
        end=meta["end"],
        cells=cells,
        chapters=[point(c["t"]) for c in chapters],
    )
    if at is not None:
        data["at"] = point(at)
    if answers:
        data["answers"] = []
        for row in answers:
            visual = row.get("verification", {}).get("target_seconds", [])
            speech = [item["t"] for item in row.get("evidence", [])]
            # For a visual-only answer a nearby ASR cue is not a visual citation.
            if visual and row.get("basis", "").strip().lower() in (
                "visual",
                "visual-only",
                "image",
                "ภาพ",
            ):
                speech = []
            times = sorted(set(visual + speech))
            row["youtube"] = [point(t) for t in times if 0 <= t < v["duration"]]
            data["answers"].append(row["youtube"])
    lines = [
        "# ReelWit · YouTube",
        "",
        meta["url"],
        "",
        "Grid time (s) | Original video | Link",
        "---: | ---: | ---",
    ]
    for c in cells:
        stamp = int(c["absolute"])
        lines.append(
            f'{c["local"]:.3f} | {stamp//60:02d}:{stamp%60:02d} | [YouTube]({c["url"]})'
        )
    commit(source.root / "links.json", data)
    (source.root / "timestamps.md").write_text("\n".join(lines) + "\n", encoding="utf8")
    return data
