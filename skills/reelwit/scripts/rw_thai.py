"""Conservative Thai caption normalization for retrieval. No model calls."""

import re
from collections import defaultdict

# Only rewrite the collocation. Isolated words like ค่า, ข้า and ฆ่า can all
# be correct, even within a single sentence. Never guess a number or negation.
_PHRASES = {
    "เอาใจไส่": "เอาใจใส่",
    "ใส่ไจ": "ใส่ใจ",
    "เข้าไจ": "เข้าใจ",
    "ตัดสินไจ": "ตัดสินใจ",
    "มีน้ำไจ": "มีน้ำใจ",
    "เกิดขึ้นกระทันหัน": "เกิดขึ้นกะทันหัน",
    "อย่างกระทันหัน": "อย่างกะทันหัน",
    "สังเกตุเห็น": "สังเกตเห็น",
    "ผิดสังเกตุ": "ผิดสังเกต",
    "มีพิรุธน่าสงใส": "มีพิรุธน่าสงสัย",
    "คราดสายตา": "คลาดสายตา",
    "คาดสายตาไป": "คลาดสายตาไป",
    "มุ่งน่าไป": "มุ่งหน้าไป",
    "เผชิญน่า": "เผชิญหน้า",
    "ประจันน่า": "ประจันหน้า",
    "ต่อน่าต่อตา": "ต่อหน้าต่อตา",
    "หันน่าหนี": "หันหน้าหนี",
    "พลาดท้าเสียที": "พลาดท่าเสียที",
    "ตายค่าที่": "ตายคาที่",
    "เงินฆ่าไถ่": "เงินค่าไถ่",
    "เรียกฆ่าไถ่": "เรียกค่าไถ่",
    "ศูนย์เสียชีวิต": "สูญเสียชีวิต",
    "ผลัดตกจาก": "พลัดตกจาก",
    "ผลัดพรากจาก": "พลัดพรากจาก",
    "เค้าบอกว่า": "เขาบอกว่า",
    "เค้าก็บอกว่า": "เขาก็บอกว่า",
    "เค้าชื่อว่า": "เขาชื่อว่า",
    "เค้าคิดว่า": "เขาคิดว่า",
    "รึเปล่า": "หรือเปล่า",
    "รึป่าว": "หรือเปล่า",
    "หรือป่าว": "หรือเปล่า",
    "หรือปล่าว": "หรือเปล่า",
    "ใช่มั้ย": "ใช่ไหม",
    "ได้มั้ย": "ได้ไหม",
    "รู้มั้ย": "รู้ไหม",
    "จริงมั้ย": "จริงไหม",
    "จริงหรอ": "จริงเหรอ",
    "งั้นหรอ": "งั้นเหรอ",
    "แบบนั้นหรอ": "แบบนั้นเหรอ",
    "เลยหรอ": "เลยเหรอ",
}
_PHRASE = re.compile("|".join(_PHRASES))

# A single phone-like substitution in a recurring named entity is a search
# candidate, not proof. Keep tone marks and require matching local context.
_SOUNDS = ("ศษสซ", "ขคฆ", "ชฌ", "ทถธ", "พภ", "นณ", "ลฬร", "ดฎ", "ตฏ", "ิี", "ุู")
_ALTS = {c: group for group in _SOUNDS for c in group}
_THAI_NAME = re.compile("[ก-ฮะ-ฺเ-๎]{4,24}")
_MARK = re.compile("[ัะาำิ-ฺ็-๎]")


def _variants(name):
    for i, c in enumerate(name):
        for alt in _ALTS.get(c, ""):
            if c != alt:
                yield name[:i] + alt + name[i + 1 :]
    if name.endswith("์") and len(name) >= 6:
        yield name[:-2]


def _nearby(texts, i, start, stop, target):
    """Require a repeated three-character flank in a nearby, different cue."""
    left = texts[i][:start].rstrip()[-3:]
    right = texts[i][stop:].lstrip()[:3]
    if target in texts[i]:
        return None
    for distance in range(1, 25):
        for k in (i - distance, i + distance):
            if not 0 <= k < len(texts):
                continue
            line = texts[k]
            if (len(left) == 3 and left + target in line) or (
                len(right) == 3 and target + right in line
            ):
                return k
    return None


def _candidates(texts, people):
    # Distinct roster entries and aliases may denote separate identities,
    # even where one spelling is much more common than the other.
    protected = set()
    names = set()
    for p in people:
        name = p["name"]
        protected.update(s for s in [name, *(p.get("aliases") or [])] if s)
        if _THAI_NAME.fullmatch(name):
            names.add(name)
    corpus = "\n".join(texts)
    targets = defaultdict(set)
    for name in sorted(names):
        for other in _variants(name):
            if other not in protected and other in corpus:
                targets[other].add(name)
    accepted = {}
    for other, alternatives in targets.items():
        if len(alternatives) == 1:
            target = next(iter(alternatives))
            n = corpus.count(target)
            m = corpus.count(other) - (n if target.startswith(other) else 0)
            if m and n >= 3 * m:
                accepted[other] = target
    return accepted, protected


def _matcher(terms):
    # Match literals only. A roster may contain arbitrary transcript characters.
    forms = sorted(terms, key=lambda s: (-len(s), s))
    return re.compile("|".join(map(re.escape, forms))) if forms else None


def correct_thai(rows, people=()):
    """Return copied rows and one audit record per changed occurrence.

    Offsets are Python string indices in the input row's text, before any
    replacements. Raw captions and timing remain available for verification.
    """
    texts = [r["text"] for r in rows]
    candidates, protected = _candidates(texts, people)
    guard_pattern = _matcher(protected)
    pattern = _matcher(candidates)
    result, edits = [], []
    for i, row in enumerate(rows):
        text = texts[i]
        out = dict(row)
        out.setdefault("raw", text)
        result.append(out)
        if not re.search("[ก-ฮ]", text):
            continue
        changes = []
        guards = (
            [m.span() for m in guard_pattern.finditer(text)] if guard_pattern else []
        )
        if pattern:
            for m in pattern.finditer(text):
                start, stop = m.span()
                if _MARK.match(text, stop) or any(
                    a < stop and b > start for a, b in guards
                ):
                    continue
                target = candidates[m[0]]
                neighbor = _nearby(texts, i, start, stop, target)
                if neighbor is not None:
                    changes.append((start, stop, target, rows[neighbor]["id"]))
                    guards.append((start, stop))
        for m in _PHRASE.finditer(text):
            if m[0].endswith("หรอ"):
                # หรอก is a different particle, sometimes split across cues.
                tail = text[m.end() :]
                if not tail and i + 1 < len(texts):
                    tail = texts[i + 1]
                if tail.startswith("ก"):
                    continue
            if not any(a < m.end() and b > m.start() for a, b in guards):
                changes.append((m.start(), m.end(), _PHRASES[m[0]], None))
        if not changes:
            continue
        chunks = []
        cursor = 0
        for start, stop, target, support in sorted(changes):
            chunks.extend([text[cursor:start], target])
            edit = dict(
                segment=row["id"],
                offset=start,
                source=text[start:stop],
                replacement=target,
                count=1,
                reason="thai_name" if support is not None else "thai_phrase",
            )
            if support is not None:
                edit["support"] = support
            edits.append(edit)
            cursor = stop
        out["text"] = "".join(chunks) + text[cursor:]
    return result, edits
