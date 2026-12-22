"""ReelWit visual evidence. Only local media tools and Python packages are used.

A timestamped thumbnail pass finds candidate moments. A second, targeted
pass renders the chosen moments from native frames for the contact sheets.
"""

from __future__ import annotations

from collections import deque
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile

import av
import cv2 as cv
import numpy as np
from scenedetect.detectors import AdaptiveDetector

VERSION = 4
WIDTH, HEIGHT = 192, 108
COLS = 6
PAGE = COLS * COLS


def _stamp(src):
    st = src.stat()
    return [VERSION, str(src), st.st_size, st.st_mtime_ns]


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(data)
    os.replace(tmp.name, path)


def _json(path, data):
    _write(path, json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode())


def _jpg(path, image):
    ok, encoded = cv.imencode(".jpg", image, [cv.IMWRITE_JPEG_QUALITY, 94])
    if not ok:
        raise RuntimeError(f"Could not encode {path}")
    _write(path, encoded)


def _thumbnail_stream(src):
    # NUT packets preserve real presentation times for VFR without per-frame
    # PNG/JPEG encoding or parsing a multi-megabyte stream of stderr events.
    vf = (
        f"setpts=PTS-STARTPTS,scale={WIDTH}:{HEIGHT}:flags=fast_bilinear:"
        "force_original_aspect_ratio=decrease:force_divisible_by=2,"
        f"pad={WIDTH}:{HEIGHT}:(ow-iw)/2:(oh-ih)/2,format=bgr24"
    )
    args = [
        "ffmpeg",
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "filter",
        "-threads:v",
        "1",
        "-c:v",
        "rawvideo",
        "-f",
        "nut",
        "pipe:1",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE, bufsize=1024 * 1024) as proc:
        try:
            from types import SimpleNamespace

            reader = SimpleNamespace(read=proc.stdout.read)
            with av.open(reader, format="nut") as feed:
                for pkt in feed.demux(video=0):
                    if not pkt.size:
                        continue
                    if pkt.pts is None:
                        raise ValueError("Missing frame timestamp")
                    bgr = np.frombuffer(pkt, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
                    yield float(pkt.pts * pkt.time_base), bgr
            if proc.wait():
                raise RuntimeError("Failed to decode visual evidence with FFmpeg")
        finally:
            if proc.poll() is None:
                proc.terminate()


def _dist(a, b):
    return sum(cv.mean(cv.absdiff(a, b))[:3]) / 3


def _changes(src, fps):
    # AdaptiveDetector reports a cut two frames late. Delay output until it
    # has arrived and the end of any short bright flash is visible.
    detector = AdaptiveDetector(min_scene_len=max(2, round(0.13 * fps)), window_width=2)
    pending = deque()
    edges = set()
    prev = base = None
    prior_diff = 0
    ignore_through = -1

    def emit():
        nonlocal base, ignore_through
        n, ts, img, tiny, delta = pending.popleft()
        cut = n == 0 or n in edges
        edges.discard(n)
        if cut and base is not None:
            jump = cv.mean(tiny)[0] - cv.mean(base)[0]
            if jump > 65:
                # Only discard a flash if the scene returns nearly unchanged.
                # A white transition into a different shot stays a real cut.
                for j, time, _, other, _ in pending:
                    if time - ts > 0.37:
                        break
                    if j in edges and cv.mean(cv.absdiff(base, other))[0] < 9:
                        ignore_through = j - 1
                        edges.discard(j)
                        cut = False
                        break
        base = tiny
        if n > ignore_through:
            return ts, img, cut, delta

    for n, (ts, img) in enumerate(_thumbnail_stream(src)):
        edges.update(detector.process_frame(n, img))
        delta = _dist(prev, img) if n else 0
        if delta > 60 and delta > 2.8 * prior_diff:
            # Also catch hard cuts within the initial/final two frames.
            edges.add(n)
        prior_diff, prev = delta, img
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
        pending.append((n, ts, img, gray[::4, ::4].copy(), delta))
        while len(pending) >= 4 and (ts - pending[0][1] >= 0.37 or len(pending) > 65):
            yield emit()
    while pending:
        yield emit()


def _label(ts):
    ms = round(ts * 1000)
    return f"{ms//60000:02d}:{ms//1000%60:02d}.{ms%1000:03d}"


def _montage(path, frames, cols, label_h, scale):
    h, w = frames[0][1].shape[:2]
    cols = min(cols, len(frames))
    stride = h + label_h
    sheet = np.zeros((math.ceil(len(frames) / cols) * stride, w * cols, 3), np.uint8)
    for i, (ts, img, shot) in enumerate(frames):
        y, x = i // cols * stride, i % cols * w
        sheet[y : y + h, x : x + w] = img
        caption = _label(ts) + (f"  #{shot}" if shot is not None else "")
        cv.putText(
            sheet,
            caption,
            (x + 4, y + h + label_h - 4),
            cv.FONT_HERSHEY_SIMPLEX,
            scale,
            (245, 245, 245),
            1,
            cv.LINE_AA,
        )
    _jpg(path, sheet)


def index(src: Path, root: Path, max_cells=72, auto=True) -> dict:
    """Build a bounded-memory, time-ordered shot index. Cache is per source."""
    src, root = Path(src).resolve(strict=True), Path(root).resolve()
    marker = root / "vision.json"
    stamp = _stamp(src) + [max_cells, auto]
    if (
        marker.is_file()
        and (root / "compact.json").is_file()
        and (root / "selection.json").is_file()
    ):
        try:
            old = json.loads(marker.read_bytes())
            if (
                old.get("stamp") == stamp
                and old.get("compact") == str(root / "compact.json")
                and all(Path(p).is_file() for p in old["grids"])
            ):
                return dict(old, cache_hit=True)
        except (ValueError, KeyError):
            pass
    with av.open(str(src)) as container:
        video = container.streams.video[0]
        fps = float(video.average_rate or video.guessed_rate or 25)
        duration = float((video.duration or 0) * video.time_base)

    if __package__:
        from . import adaptive
    else:
        import adaptive
    if max_cells < 1:
        raise ValueError("max_cells must be positive")
    scenes, times, rows, grids = [], [], [], []
    sampler = adaptive.Sampler()
    count = 0
    ts = 0
    for record in _changes(src, fps):
        count += 1
        if record is None:
            continue
        ts, image, cut, delta = record
        if cut:
            scenes.append(round(ts, 7))
        sampler.push(round(ts, 7), image, cut)
    if not scenes:
        raise ValueError("No decodable video frames")
    duration = round(max(duration, ts + 1 / fps), 7)
    points, stats = sampler.select(duration, max_cells, auto)
    dense = len(points) > 72
    cols = 8 if dense else COLS
    page = []
    trace = []

    def flush():
        if page:
            path = root / "grids" / f"grid-{len(grids):05d}.jpg"
            _montage(path, page, cols, 15, 0.39)
            grids.append(str(path))
            page.clear()

    for t, img, p in adaptive.render(
        src, points, scenes, duration, (WIDTH, HEIGHT) if dense else adaptive.TILE
    ):
        times.append(t)
        rows.append([round(t * 1000), p.shot])
        trace.append(
            dict(t=t, target=p.t, reason=p.reason, crop=p.crop, refined=p.refine)
        )
        page.append((t, img, p.shot))
        if len(page) == cols * cols:
            flush()
    flush()
    _json(root / "selection.json", trace)
    _json(
        root / "compact.json",
        {"cells": cols * cols, "columns": ["ms", "shot"], "rows": rows},
    )
    result = dict(
        stamp=stamp,
        duration=duration,
        selection=stats,
        cells=cols * cols,
        fps=fps,
        scenes=scenes,
        grids=grids,
        frames=count,
        times=times,
        cache_hit=False,
        compact=str(root / "compact.json"),
    )
    _json(marker, result)
    return result


def _nearby(src, target):
    with av.open(str(src)) as movie:
        stream = movie.streams.video[0]
        stream.thread_type = "AUTO"
        first = next(movie.decode(stream))
        origin = first.time or 0
        span = float((stream.duration or 0) * stream.time_base)
        if span and target >= span:
            raise ValueError("Requested time is outside video")
        begin = max(0, target - 0.6)
        movie.seek(int((origin + begin) / stream.time_base), stream=stream)
        wanted = [max(0, target + d) for d in (-0.27, 0, 0.15, 0.43)]
        best = [None] * len(wanted)
        for frame in movie.decode(stream):
            if frame.time is None:
                continue
            t = frame.time - origin
            for j, query in enumerate(wanted):
                if best[j] is None or abs(t - query) < abs(best[j][0] - query):
                    best[j] = t, frame
            if t >= wanted[-1]:
                break
        if not best[0]:
            raise ValueError("No frames near requested time")
        frames = []
        for t, frame in best:
            if frames and abs(t - frames[-1][0]) < 0.000001:
                continue
            img = np.rot90(frame.to_ndarray(format="bgr24"), round(frame.rotation / 90))
            h, w = img.shape[:2]
            size = min(768 / w, 432 / h)
            tile = cv.resize(
                img,
                (max(1, round(w * size)), max(1, round(h * size))),
                interpolation=cv.INTER_AREA,
            )
            frames.append((t, tile, None))
        return frames


def rewatch(src: Path, root: Path, t: float) -> Path:
    """Seek near t, render up to four distinct native frames with real times."""
    src, root = Path(src).resolve(strict=True), Path(root).resolve()
    if not math.isfinite(t) or t < 0:
        raise ValueError("Expected nonnegative finite seconds")
    path = root / "rewatch" / f"{round(t*1000000)}.jpg"
    info = path.with_suffix(".json")
    if (
        path.exists()
        and info.exists()
        and json.loads(info.read_bytes()).get("stamp") == _stamp(src)
    ):
        return path
    frames = _nearby(src, t)
    _montage(path, frames, 2, 25, 0.65)
    _json(info, {"stamp": _stamp(src), "times": [round(x[0], 7) for x in frames]})
    return path
