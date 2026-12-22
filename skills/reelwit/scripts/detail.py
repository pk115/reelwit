"""ReelWit detail pass: local motion, color, sound, OCR, retrieval, ROI and masks."""

from __future__ import annotations

if __name__ == "__main__":
    import rw_boot

    rw_boot.activate()

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import av
import cv2
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False),
        encoding="utf8",
    )


def cache_dir(video):
    with video.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    return Path.home() / ".cache" / "reelwit" / digest


def frames(video, start, stop, step=0):
    """Use decoded PTS, seek to earlier keyframe, keep half-open intervals."""
    with av.open(str(video)) as src:
        stream = src.streams.video[0]
        first = next(src.decode(stream))
        origin = first.time or 0
        src.seek(int((origin + start) / stream.time_base), stream=stream, backward=True)
        due = start
        for i, frame in enumerate(src.decode(stream)):
            if frame.time is None:
                raise ValueError("Missing source timestamps")
            t = frame.time - origin
            if t + 1e-6 >= stop:
                return
            if t + 1e-6 < due:
                continue
            yield round(t, 6), frame.to_ndarray(format="bgr24")
            if step:
                due = start + (math.floor((t + 1e-6 - start) / step) + 1) * step


def box_pixels(box, width, height):
    x, y, w, h = box
    if not (0 <= x < x + w <= 1 and 0 <= y < y + h <= 1):
        raise ValueError("Expected normalized ROI left top width height within [0,1]")
    rect = int(x * width), int(y * height), int((x + w) * width), int((y + h) * height)
    if min(rect[2] - rect[0], rect[3] - rect[1]) < 3:
        raise ValueError("ROI smaller than 3 pixels")
    return rect


def image(path, data):
    cv2.imencode(".jpg", data, [cv2.IMWRITE_JPEG_QUALITY, 94])[1].tofile(str(path))


def short_track(video, out, region, start, stop, sam):
    """Keep source JPEGs for SAM or save template crops and normalized tracks."""
    out.mkdir(parents=True, exist_ok=True)
    times, rows = [], []
    for t, frame in frames(video, start, stop):
        i = len(times)
        if i >= 180:
            raise ValueError("Use a tracking window of at most 180 frames")
        H, W = frame.shape[:2]
        if not i:
            dims = (W, H)
            left, top, right, bottom = box_pixels(region, W, H)
            width, height = right - left, bottom - top
        if (W, H) != dims:
            raise ValueError("Resolution changed during the tracking window")
        image(out / f"{i:04}.jpg", frame)
        times.append(t)
        if sam:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if not i:
            anchor = gray[top:bottom, left:right].copy()
            score = 1.0
        else:
            # Keep a fixed first-frame patch to avoid template drift.
            x0 = max(0, left - width)
            y0 = max(0, top - height)
            target = gray[y0 : top + 2 * height, x0 : left + 2 * width]
            scores = cv2.matchTemplate(target, anchor, cv2.TM_CCOEFF_NORMED)
            _, score, _, pt = cv2.minMaxLoc(scores)
            if score < 0.65 or anchor.std() < 2:
                rows.append(
                    {"t": t, "lost": True, "score": round(score, 4), "box": None}
                )
                break
            left, top = x0 + pt[0], y0 + pt[1]
        crop = frame[top : top + height, left : left + width]
        image(out / f"{i:04}-crop.jpg", cv2.resize(crop, None, fx=2, fy=2))
        rows.append(
            dict(
                t=t,
                lost=False,
                score=round(score, 4),
                box=[left / W, top / H, width / W, height / H],
            )
        )
    if not times:
        raise ValueError("Tracking interval has no decoded frames")
    if not sam:
        dump(out / "track.json", rows)
    return dict(
        input=str(out.resolve()),
        times=times,
        xyxy=[int(z) for z in box_pixels(region, *dims)],
        stop=stop,
    )


def tracks(args, root):
    jobs = load(args.sam_batch) if args.sam_batch else [vars(args)]
    if not jobs:
        raise ValueError("Expected at least one window")
    cuts = (
        load(root / "vision.json")["scenes"] if (root / "vision.json").exists() else []
    )
    dest = Path(tempfile.mkdtemp(prefix="tracking-", dir=root))
    queue = []
    use_sam = args.sam2 or args.sam_batch
    for index, job in enumerate(jobs):
        start, stop = float(job["at"]), float(job["until"])
        if not 0 <= start < stop or not math.isfinite(stop):
            raise ValueError("Invalid tracking times")
        stop = next((t for t in cuts if start + 1e-5 < t < stop), stop)
        queue.append(
            short_track(args.video, dest / str(index), job["roi"], start, stop, use_sam)
        )
    dump(dest / "windows.json", queue)
    if use_sam:
        import rw_sam

        home = rw_sam.runtime(args.sam_device)
        exe = home / "env" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not exe.is_file():
            raise FileNotFoundError(f"Missing SAM 2 runtime at {exe}")
        env = os.environ.copy()
        if args.sam_device == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        subprocess.run(
            [
                str(exe),
                str(Path(__file__).with_name("mask_pass.py")),
                str(home),
                str(dest / "windows.json"),
                args.sam_device,
            ],
            env=env,
            check=True,
        )
    return str(dest)


def motion(prev, gray, delta):
    pts = cv2.goodFeaturesToTrack(prev, 150, 0.02, 6)
    if pts is None or len(pts) < 4:
        return None
    moved, status, error = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
    valid = (status.ravel() != 0) & (error.ravel() < 25)
    a, b = pts[valid, 0], moved[valid, 0]
    if len(a) < 4:
        return None
    velocity = (b - a) / np.array([gray.shape[1], gray.shape[0]]) / delta
    vector = np.median(velocity, axis=0)
    affine, inliers = cv2.estimateAffinePartial2D(a, b)
    return dict(
        dx=round(float(vector[0]), 4),
        dy=round(float(vector[1]), 4),
        p90_speed=round(float(np.percentile(np.linalg.norm(velocity, axis=1), 90)), 4),
        points=len(a),
        zoom=(
            round(float(np.linalg.norm(affine[0, :2])), 4)
            if affine is not None
            else None
        ),
        inlier_fraction=round(float(inliers.mean()), 3) if affine is not None else 0,
    )


def palette(small):
    from PIL import Image

    colors = Image.fromarray(small[:, :, ::-1]).quantize(5)
    rgb = colors.getpalette()
    return [
        {
            "hex": "#%02x%02x%02x" % tuple(rgb[i * 3 : i * 3 + 3]),
            "share": round(freq / colors.size[0] / colors.size[1], 3),
        }
        for freq, i in sorted(colors.getcolors(), reverse=True)
    ]


def visual(args, folder, begin, end, cuts):
    if args.ocr:
        from rapidocr import RapidOCR

        engine = RapidOCR()
    prev = None
    rows, words = [], []
    import bisect

    for t, bgr in frames(args.video, begin, end, args.step):
        thumb = cv2.resize(bgr, (320, 180), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY)
        cur = bisect.bisect_right(cuts, t + 1e-5)
        row = dict(t=t)
        if args.motion:
            row["flow"] = (
                motion(prev, gray, t - last)
                if prev is not None and t > last and cur == shot
                else None
            )
        if args.palette:
            row.update(palette=palette(thumb), luma=round(float(gray.mean()), 1))
        if args.ocr:
            text = engine(bgr)
            if text.txts is not None:
                for box, word, score in zip(text.boxes, text.txts, text.scores):
                    words.append(
                        dict(
                            t=t, text=word, score=float(score), corners_px=box.tolist()
                        )
                    )
        rows.append(row)
        prev, last, shot = gray, t, cur
    if not rows:
        raise ValueError("No frames in detail interval")
    if args.ocr:
        dump(folder / "ocr.json", words)
    dump(folder / "samples.json", rows)
    return len(rows)


def sound(video, folder, begin, end):
    with av.open(str(video)) as stream:
        if not stream.streams.audio:
            dump(folder / "audio.json", dict(has_audio=False))
            return
        a = stream.streams.audio[0]
        v = stream.streams.video[0]
        offset = float(
            (a.start_time or 0) * a.time_base - (v.start_time or 0) * v.time_base
        )
    sr = 16000
    audio_start = max(begin, offset)
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-ss",
        str(max(0, begin - offset)),
        "-i",
        str(video),
    ]
    if math.isfinite(end):
        cmd += ["-t", str(max(0, end - audio_start))]
    cmd += ["-map", "0:a:0", "-ac", "1", "-ar", str(sr), "-f", "f32le", "-"]
    windows, onsets = [], []
    history = deque(maxlen=25)
    with subprocess.Popen(cmd, stdout=subprocess.PIPE) as reader:
        while block := reader.stdout.read(sr * 2):
            x = np.frombuffer(block, dtype="<f4")
            t = audio_start + len(windows) * 0.5
            spec = np.abs(np.fft.rfft(np.hanning(len(x)) * x))
            windows.append(
                dict(
                    t=round(t, 4),
                    dbfs=round(float(10 * np.log10(np.mean(x * x) + 1e-12)), 2),
                    dominant_hz=(
                        round(float(np.argmax(spec)) * sr / len(x), 2)
                        if spec.max() > 0
                        else None
                    ),
                )
            )
            for i in range(0, len(x), 320):
                energy = float(np.mean(x[i : i + 320] ** 2))
                at = t + i / sr
                if (
                    len(history) >= 4
                    and energy > max(0.00025, 4 * np.median(history))
                    and (not onsets or at - onsets[-1] >= 0.18)
                ):
                    onsets.append(round(at, 4))
                history.append(energy)
    if reader.returncode:
        raise RuntimeError("FFmpeg audio decoding failed")
    diffs = np.diff(onsets)
    periods = diffs[(diffs >= 0.3) & (diffs <= 1.0)]
    bpm = round(60 / np.median(periods)) if periods.size >= 6 else None
    dump(
        folder / "audio.json",
        dict(has_audio=True, energy_onsets=onsets, bpm_hint=bpm, windows=windows),
    )


def search(root, query, literal):
    from rw_retrieve import ranked

    items = []
    for name in ("transcript_corrected.json", "transcript.json"):
        if (root / name).is_file():
            items.extend(
                dict(t=r["t"], text=r["text"], source=name)
                for r in load(root / name)["segments"]
                if r.get("text")
            )
            break
    notes = root / "notes.jsonl"
    if notes.exists():
        items.extend(
            dict(json.loads(line), source="notes")
            for line in notes.read_text(encoding="utf8").splitlines()
            if line.strip()
        )
    seen = set()
    for path in root.glob("detail/*/ocr.json"):
        for r in load(path):
            key = (r["t"], r["text"])
            if key not in seen:
                items.append(dict(t=key[0], text=key[1], source="ocr"))
                seen.add(key)
    return ranked(query, items, root, literal)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("--root", type=Path)
    cli.add_argument(
        "--mode",
        choices=["general", "gameplay", "animation", "map", "style"],
        default="general",
    )
    for flag in ("audio", "motion", "palette", "ocr", "sam2", "literal"):
        cli.add_argument("--" + flag, action="store_true")
    cli.add_argument(
        "--step", type=float, default=1.0, help="seconds between visual samples"
    )
    cli.add_argument("--at", type=float)
    cli.add_argument("--until", type=float)
    cli.add_argument("--roi", type=float, nargs=4)
    cli.add_argument("--sam-batch", type=Path)
    cli.add_argument("--sam-device", choices=["auto", "cpu", "cuda"], default="auto")
    cli.add_argument("--note")
    cli.add_argument("--query")
    args = cli.parse_args()
    args.video = args.video.resolve(strict=True)
    if not math.isfinite(args.step) or args.step <= 0:
        cli.error("Step must be positive")
    args.motion |= args.mode in ("gameplay", "animation", "map")
    args.palette |= args.mode in ("style", "map")
    args.audio |= args.mode in ("gameplay", "animation")
    if args.note and args.at is None:
        cli.error("Notes require --at")
    if args.sam_batch and (args.roi or args.sam2):
        cli.error("Batch takes a list of ROI jobs instead of --roi or --sam2")
    if (args.sam2 or args.roi) and (
        args.at is None or args.until is None or not args.roi
    ):
        cli.error("Tracking needs --at --until and --roi")
    begin = args.at or 0.0
    end = args.until if args.until is not None else float("inf")
    if not (0 <= begin < end):
        cli.error("Use an increasing positive interval")
    if not any(
        [
            args.audio,
            args.palette,
            args.motion,
            args.ocr,
            args.roi,
            args.sam_batch,
            args.query,
            args.note,
        ]
    ):
        cli.error("Select at least one analysis option")
    root = args.root or cache_dir(args.video)
    root.mkdir(parents=True, exist_ok=True)
    result = dict(root=str(root))
    if args.note:
        with (root / "notes.jsonl").open("a", encoding="utf8") as f:
            f.write(
                json.dumps(dict(t=begin, text=args.note), ensure_ascii=False) + "\n"
            )
    if args.audio or args.motion or args.palette or args.ocr:
        detail = root / "detail"
        detail.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(dir=detail, prefix=args.mode + "-"))
        result["details"] = str(folder)
        cuts = (
            load(root / "vision.json")["scenes"]
            if (root / "vision.json").exists()
            else []
        )
        with ThreadPoolExecutor(1) as pool:
            if args.audio:
                job = pool.submit(sound, args.video, folder, begin, end)
            if args.motion or args.palette or args.ocr:
                result["samples"] = visual(args, folder, begin, end, cuts)
            if args.audio:
                job.result()
    if args.roi or args.sam_batch:
        result["tracking"] = tracks(args, root)
    if args.query:
        result["hits"] = search(root, args.query, args.literal)
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    try:
        main()
    except (OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"ReelWit: {exc}")
