"""A single optional reading page for long v4 indexes. Keep every original cell."""

from bisect import bisect_left
from pathlib import Path
import json
import math

import cv2 as cv
import numpy as np

import vision


def sample(times, count=64):
    """Preserve both ends and cover source time, including sparse sections."""
    if count < 2:
        raise ValueError("Reserve space for the start and end")
    if len(times) <= count:
        return list(range(len(times)))
    result = [0]
    for i in range(1, count - 1):
        t = times[0] + i * (times[-1] - times[0]) / (count - 1)
        lo = result[-1] + 1
        hi = len(times) - (count - i)
        at = bisect_left(times, t, lo, hi)
        result.append(min((max(lo, at - 1), at), key=lambda k: abs(times[k] - t)))
    return result + [len(times) - 1]


def build(root, v, meta):
    if len(v["times"]) <= 72:
        return v["grids"]
    root = Path(root)
    page = root / "preview.jpg"
    index = root / "preview.json"
    if page.is_file() and index.is_file() and v.get("cache_hit"):
        try:
            if json.loads(index.read_bytes()).get("stamp") == v["stamp"]:
                return [str(page)]
        except (ValueError, AttributeError):
            pass
    count = v["cells"]
    cols = math.isqrt(count)
    raw = json.loads(Path(v["compact"]).read_bytes())["rows"]
    frames = []
    rows = []
    last = -1
    for k in sample(v["times"]):
        pg, slot = divmod(k, count)
        if pg != last:
            data = np.fromfile(v["grids"][pg], dtype=np.uint8)
            img = cv.imdecode(data, cv.IMREAD_COLOR)
            if img is None:
                raise ValueError("Unreadable grid. Retry with --refresh.")
            last = pg
        t = v["times"][k]
        y, x = divmod(slot, cols)
        y *= vision.HEIGHT + 15
        x *= vision.WIDTH
        cell = img[y : y + vision.HEIGHT, x : x + vision.WIDTH]
        if cell.shape[:2] != (vision.HEIGHT, vision.WIDTH):
            raise ValueError("Incomplete grid. Retry with --refresh.")
        frames.append((t, cell.copy(), raw[k][1]))
        row = dict(local=t, page=pg + 1, cell=slot + 1, shot=raw[k][1])
        if meta:
            from rw_links import link

            row["url"] = link(meta["id"], meta["start"] + t)
        rows.append(row)
    vision._montage(page, frames, 8, 15, 0.39)
    vision._json(index, dict(stamp=v["stamp"], rows=rows))
    return [str(page)]
