"""Time-ordered image selection and source-frame refinement for ReelWit."""

from dataclasses import dataclass
import math
import cv2 as cv
import numpy as np
import av

# Coordinates are normalized to the letterboxed overview. The first and last
# context images always retain the whole frame.
TILE = (224, 126)
FULL = (0.0, 0.0, 1.0, 1.0)
PROBE = (96, 54)


@dataclass
class Point:
    t: float
    shot: int
    change: float
    texture: float
    pixels: np.ndarray
    reason: str = ""
    crop: tuple = FULL
    refine: bool = False


class Sampler:
    """Compare to the last distinct image so slow fades can accumulate."""

    def __init__(self):
        self.groups = []
        self.prev = None
        self.last_seen = []
        self.checked = 0
        self.duplicates = 0
        self.last = -10
        self.heat = np.zeros(PROBE[::-1], np.float64)
        self.changes = 0
        self.thinned = 0

    def push(self, t, thumb, cut):
        if cut or not self.last_seen:
            self.last_seen.append(t)
        else:
            self.last_seen[-1] = t
        if not cut and t - self.last < 0.155:
            return
        self.last = t
        self.checked += 1
        tiny = cv.resize(thumb, PROBE, interpolation=cv.INTER_AREA)
        change = 0.0
        if self.prev is not None:
            delta = cv.absdiff(self.prev, tiny)
            moving = np.maximum.reduce([delta[:, :, i] for i in range(3)]) > 19
            change = float(moving.mean())
            if not cut and change < 0.004 and sum(cv.mean(delta)[:3]) < 6:
                self.duplicates += 1
                return
            if change > 0.01:
                self.heat += moving
                self.changes += 1
        self.prev = tiny
        if cut or not self.groups:
            self.groups.append([])
        g = self.groups[-1]
        gray = cv.cvtColor(tiny, cv.COLOR_BGR2GRAY)
        texture = float(cv.mean(cv.convertScaleAbs(cv.Laplacian(gray, cv.CV_16S)))[0])
        g.append(
            Point(
                t,
                len(self.groups) - 1,
                0 if cut else change,
                texture,
                cv.resize(tiny, (48, 27), interpolation=cv.INTER_AREA),
            )
        )
        # Half-hour continuous pans must not consume unlimited thumbnail RAM.
        if len(g) > 6000:
            self.thinned += len(g[1:-1:2])
            g[:] = g[:1] + g[2:-1:2] + g[-1:]

    def viewport(self):
        # Remove a fixed desktop border only when a large, persistent moving
        # rectangle has very little activity on its exterior.
        if self.changes < 15:
            return FULL
        bounds = []
        for axis in [0, 1]:
            profile = self.heat.mean(axis)
            indexes = np.flatnonzero(
                profile > max(0.14 * profile.max(), 0.001 * self.changes)
            )
            if not len(indexes):
                return FULL
            a, b = int(indexes[0]), int(indexes[-1]) + 1
            if b - a < len(profile) * 0.41:
                return FULL
            bounds.append(
                (max(0, a - 1) / len(profile), min(len(profile), b + 1) / len(profile))
            )
        (l, r), (t, b) = bounds
        if (r - l) * (b - t) > 0.86:
            return FULL
        return l, t, r, b

    def select(self, duration, max_cells=72, auto=True):
        roi = self.viewport()
        keep = {}

        def mark(p, reason):
            if p.t in keep:
                return
            p.reason = reason
            p.crop = roi
            p.refine = bool(
                auto
                and (
                    p.change >= 0.012
                    or reason
                    in (
                        "short",
                        "burst",
                        "motion",
                        "transition",
                        "state",
                        "accent",
                        "onset",
                        "impact",
                        "close",
                        "outcome",
                        "follow",
                    )
                )
            )
            keep[p.t] = p

        more = []
        detail = {}
        for i, g in enumerate(self.groups):
            start = g[0].t
            end = self.groups[i + 1][0].t if i + 1 < len(self.groups) else duration
            span = end - start
            fast = span < 2.5 and len(g) >= 4 and sum(p.change > 0.13 for p in g) >= 2
            # Prefer the settled part of a brief shot, before the outgoing cut.
            lead = [p for p in g if p.t <= start + min(0.55, span * 0.7)]
            lead = lead or g[:1]
            best = max(
                lead,
                key=lambda p: min(p.texture, 70) / 90
                - abs(p.t - start - min(0.28, span * 0.35)),
            )
            if fast:
                # A first wide view can disambiguate the identity of a
                # subject that soon fills the frame during a fast zoom.
                best = g[1] if g[1].t - start < 0.25 else g[0]
                more.append((4.8, g[-1], "transition"))
                mid = min(g, key=lambda p: abs(p.t - (best.t + g[-1].t) / 2))
                if min(mid.t - best.t, g[-1].t - mid.t) >= 0.14:
                    more.append((5.4, mid, "close"))
            mark(best, "short" if span < 2 else "scene")
            if span >= 12 and len(g) == 1:
                # The near-duplicate end state is represented by an actual
                # source observation during the second pass (also for VFR).
                tail = Point(self.last_seen[i], i, 0, best.texture, best.pixels)
                more.append((1.6, tail, "bookend"))
            if (
                len(g) > 1
                and i == len(self.groups) - 1
                and self.last_seen[i] - best.t > 12
            ):
                more.append(
                    (
                        4.0,
                        Point(self.last_seen[i], i, 0, g[-1].texture, g[-1].pixels),
                        "bookend",
                    )
                )
            if len(g) < 2:
                continue
            # Preserve short transitions where most of the frame changes.
            activity = np.array([p.change for p in g])
            density = len(g) / max(0.1, span)
            if not fast and len(g) >= 3 and span < 2.5 and activity.max() > 0.13:
                p = max(g, key=lambda x: abs(x.t - best.t) * (0.04 + x.change))
                more.append((2.8, p, "transition"))
            # When the camera is still, UI selections can be a small but
            # lasting change. Preserve the state after each meaningful step.
            if 3 < span < 30 and len(g) > 2 and density < 3.6:
                # A localized interaction shortly before a cut can be the
                # committing click. Sample the changed state, even if small.
                changes = [p for p in g if p.t > end - 1.25 and 0.008 < p.change < 0.08]
                if changes:
                    more.append((3.8, changes[-1], "state"))
            if span > 1 and density < 3.6 and len(g) > 2:
                for k, q in enumerate(g[1:], 1):
                    prev = g[k - 1]
                    if q.change < 0.013 or q.t - start < 0.5 or end - q.t < 0.26:
                        continue
                    if prev.t - start > 1.0 and q.t - prev.t < 0.3 and q.change < 0.028:
                        continue
                    after = next((x for x in g[k : k + 7] if x.t >= q.t + 0.35), None)
                    if after is None or after.t - q.t > 0.85 or after.change < 0.02:
                        more.append((3.5, q, "state"))
            if span >= 1.5 and len(g) > 3 and density > 1.3:
                more.append((1.6, g[-1], "transition"))
            if span > 10 and density > 2 and len(g) > 30:
                # The first movement in a settled view can be over before
                # temporal spacing would select another frame.
                early = [p for p in g if 1.0 < p.t - start < 5]
                if early:
                    first = max(early, key=lambda p: p.change)
                    if first.change > 0.04:
                        more.append((2.6, first, "onset"))
                # An abrupt pause inside fast motion often carries a short
                # impact animation. Keep the pause as well as the camera move.
                stops = []
                for k in range(2, len(g) - 2):
                    before = activity[k - 2 : k].mean()
                    after = activity[k + 1 : k + 3].mean()
                    strength = min(before, after) / max(0.004, activity[k])
                    if strength > 6 and min(before, after) > 0.045:
                        stops.append((strength, g[k]))
                for _, p in sorted(stops, key=lambda item: item[0], reverse=True)[:2]:
                    more.append((3.65, p, "impact"))
                # Give a short appearance of a distinctive color some weight
                # even when the camera is still. Keep nearby context intact.
                for p, area in accents(g, roi):
                    more.append((2.15, p, "accent"))
                    detail[p.t] = area
                    # Pair a detail with its outcome in the wider shot.
                    after = min(g, key=lambda x: abs(x.t - p.t - 1.65))
                    if after.t - p.t >= 0.8:
                        more.append((2.5, after, "follow"))
                    if p.change > 0.025:
                        # Catch the next movement after a bright object
                        # changes or disappears, in the original context.
                        window = [q for q in g if 2.3 < q.t - p.t < 4.0]
                        if window:
                            more.append(
                                (1.8, max(window, key=lambda q: q.change), "outcome")
                            )
            # Split a mostly static shot at bursts of localized activity.
            for k, p in enumerate(g[1:], 1):
                if p.change >= 0.012 and p.t - g[k - 1].t > 0.85:
                    more.append((1.18, p, "burst"))
            if len(g) > 4 and span >= 4 and density > 0.4:
                # Build a compact list for temporal diversity. Standalone
                # clicks/impacts compete with prolonged camera movement.
                for k, p in enumerate(g):
                    local = activity[max(0, k - 7) : k + 8]
                    peak = activity[k] / max(0.015, float(np.median(local)))
                    if p.change >= 0.012 or peak > 1 or density > 3:
                        weight = (
                            0.36
                            + 0.54 * min(1, math.sqrt(p.change / 0.06))
                            + 0.18 * min(2, peak)
                        )
                        more.append((weight, p, "motion"))
        # A budget limits additional observations. A hard-cut representative
        # is never dropped simply because the clip is long.
        limit = max(max_cells, len(keep))
        byshot = {i: [] for i in range(len(self.groups))}
        for p in keep.values():
            byshot[p.shot].append(p)
        while len(keep) < limit and more:
            best = None
            for w, p, reason in more:
                if p.t in keep:
                    continue
                neighbors = byshot[p.shot]
                near = min(neighbors, key=lambda x: abs(x.t - p.t))
                gap = abs(near.t - p.t)
                tight = reason == "close" or (
                    reason == "transition" and near.reason == "close"
                )
                if gap < (0.14 if tight else 0.32):
                    continue
                diff = sum(cv.mean(cv.absdiff(near.pixels, p.pixels))[:3]) / 3
                if reason != "bookend" and diff < (0.48 if reason == "state" else 0.78):
                    continue
                novelty = 0.55 + 0.45 * min(1, diff / 16)
                # Saturation prevents a single large section from taking every slot.
                score = w * novelty * min(3.7, gap) ** 0.5
                if reason == "motion" and gap > 7:
                    # Keep moving footage represented even in lower-amplitude stretches.
                    score += min(3.0, (gap - 7) * 0.42)
                if reason != "motion":
                    score += 0.55
                if reason == "state":
                    score += 1.1
                if best is None or score > best[0]:
                    best = (score, p, reason)
            if best is None:
                break
            _, p, reason = best
            mark(p, reason)
            byshot[p.shot].append(p)
        if not keep:
            raise ValueError("No source images were sampled")
        points = sorted(keep.values(), key=lambda p: p.t)
        points[0].crop = points[-1].crop = FULL
        # A cluster of changes in a small part of an otherwise static
        # view is a good candidate for an additional detail crop.
        for p in points[1:-1]:
            if p.reason == "close":
                l, t, r, b = roi
                dx = (r - l) * 0.22
                dy = (b - t) * 0.22
                p.crop = (l + dx, t + dy, r - dx, b - dy)
            if p.reason == "accent":
                p.crop = detail[p.t]
            if p.reason == "impact":
                # Focus on the center when the camera briefly stops moving.
                l, t, r, b = roi
                dx = (r - l) * 0.17
                dy = (b - t) * 0.17
                p.crop = (l + dx, t + dy, r - dx, b - dy)
            if p.reason != "state":
                continue
            ref = self.groups[p.shot][0]
            diff = cv.absdiff(ref.pixels, p.pixels).max(2)
            yy, xx = np.where(diff > 26)
            if len(xx) < 5:
                continue
            x0, x1 = np.quantile(xx, [0.03, 0.97]) / 48
            y0, y1 = np.quantile(yy, [0.03, 0.97]) / 27
            side = max(0.36, x1 - x0 + 0.15, y1 - y0 + 0.15)
            if side > 0.65 * max(roi[2] - roi[0], roi[3] - roi[1]):
                continue
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            x = max(0, min(1 - side, cx - 0.5 * side))
            y = max(0, min(1 - side, cy - 0.5 * side))
            p.crop = tuple(map(float, (x, y, x + side, y + side)))
        for g in byshot.values():
            # Unchanged background applications and simple title cards need
            # some full-frame context even if a window was detected elsewhere.
            if len(g) == 1 and g[0].texture < 1.0:
                g[0].crop = FULL
        return points, dict(
            probes=self.checked,
            near_duplicates=self.duplicates,
            thinned=self.thinned,
            viewport=roi,
            auto=auto,
            refined=sum(p.refine for p in points),
        )


def accents(group, roi):
    """Find isolated color changes relative to the typical image in a shot."""

    def chroma(img):
        return img.max(2) - img.min(2)

    ref = np.median(
        [chroma(p.pixels) for p in group[:: max(1, len(group) // 60)]], axis=0
    )
    events = []
    for p in group:
        signal = np.maximum(0, chroma(p.pixels) - ref - 25)
        _, peak, _, (x, y) = cv.minMaxLoc(cv.blur(signal, (2, 2)))
        if peak >= 16:
            events.append((peak / (1 + p.change * 4), p.t, x, y, p))
    picked = []
    for score, t, x, y, p in sorted(events, reverse=True, key=lambda e: e[0]):
        if score < 14 or any(
            abs(t - a) < 4 or abs(x - b) + abs(y - c) < 3 for a, b, c in picked
        ):
            continue
        l, u, r, bottom = roi
        if not (l <= x / 48 <= r and u <= y / 27 <= bottom):
            continue
        side = min(0.36, r - l, bottom - u)
        left = max(l, min(r - side, x / 48 - side / 2))
        top = max(u, min(bottom - side, y / 27 - side / 2))
        picked.append((t, x, y))
        yield p, (left, top, left + side, top + side)
        if len(picked) >= 3:
            break


def fit(img, crop, size=TILE):
    h, w = img.shape[:2]
    scale = min(PROBE[0] / w, PROBE[1] / h)
    margin_x = (PROBE[0] - w * scale) / 2
    margin_y = (PROBE[1] - h * scale) / 2
    l, t, r, b = crop
    x1 = max(0, round((l * PROBE[0] - margin_x) / scale))
    y1 = max(0, round((t * PROBE[1] - margin_y) / scale))
    x2 = min(w, round((r * PROBE[0] - margin_x) / scale))
    y2 = min(h, round((b * PROBE[1] - margin_y) / scale))
    if x2 > x1 and y2 > y1:
        img = img[y1:y2, x1:x2]
    h, w = img.shape[:2]
    tw, th = size
    scale = min(tw / w, th / h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    tile = np.zeros((th, tw, 3), dtype=np.uint8)
    y, x = (th - rh) // 2, (tw - rw) // 2
    tile[y : y + rh, x : x + rw] = cv.resize(
        img, (rw, rh), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_CUBIC
    )
    return tile


def render(src, points, scenes, duration, size=TILE):
    """Read a bounded neighborhood of ambiguous events again at native resolution.
    Always retain a timestamp from the source, respect cuts and VFR presentation times.
    """
    with av.open(str(src)) as f:
        stream = f.streams.video[0]
        stream.thread_type = "AUTO"
        origin = next(f.decode(stream)).time or 0
        decoder = None
        last = -100.0
        pending = None
        for i, p in enumerate(points):
            left = scenes[p.shot]
            right = (
                scenes[p.shot + 1] if p.shot + 1 < len(scenes) else duration + 0.0001
            )
            if i:
                left = max(left, (points[i - 1].t + p.t) * 0.5)
            if i + 1 < len(points):
                right = min(right, (points[i + 1].t + p.t) * 0.5)
            radius = 0.115 if p.refine else 0.0001
            lo = max(left, p.t - radius)
            hi = min(right, p.t + radius)
            if decoder is None or lo - last > 4:
                f.seek(
                    int((origin + max(0, lo - 0.20)) / stream.time_base), stream=stream
                )
                decoder = f.decode(stream)
                pending = None
            choice = None
            while True:
                frame = pending if pending is not None else next(decoder, None)
                pending = None
                if frame is None:
                    break
                if frame.time is None:
                    continue
                last = round(frame.time - origin, 7)
                if last + 0.00001 < lo:
                    continue
                if last > hi + 0.00001 or last >= right:
                    pending = frame
                    break
                a = np.rot90(
                    frame.to_ndarray(format="bgr24"), round(frame.rotation / 90)
                )
                tile = fit(a, p.crop, size)
                gray = cv.cvtColor(tile, cv.COLOR_BGR2GRAY)
                sharp = cv.Laplacian(gray, cv.CV_32F).var()
                quality = (
                    math.log1p(sharp) - abs(last - p.t) * 2.5
                    if p.refine
                    else -abs(last - p.t)
                )
                if choice is None or choice[0] < quality:
                    choice = (quality, last, tile)
            if choice is None:
                if p.reason == "bookend":
                    continue
                raise ValueError(f"No source frame found near {p.t:.4f}")
            yield choice[1], choice[2], p
