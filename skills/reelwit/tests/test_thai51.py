"""Offline checks for Thai corrections and their source trail."""

import copy
import sys
from pathlib import Path
from unittest import TestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from rw_thai import correct_thai


def cues(*texts):
    return [dict(id=i + 10, t=i, end=i + 1, text=t) for i, t in enumerate(texts)]


class ThaiTests(TestCase):
    def test_offsets_and_raw_survive_multiple_replacements(self):
        rows = cues("ผิดสังเกตุจึงตัดสินไจเผชิญน่า", "ค่า ข้า ฆ่า ๑๒", "Hello")
        rows[0]["raw"] = "  " + rows[0]["text"]
        original = copy.deepcopy(rows)
        out, edits = correct_thai(rows)
        self.assertEqual(rows, original)
        self.assertEqual(out[0]["raw"], rows[0]["raw"])
        self.assertEqual(out[0]["text"], "ผิดสังเกตจึงตัดสินใจเผชิญหน้า")
        self.assertEqual(out[1]["raw"], out[1]["text"])
        self.assertEqual(out[2]["text"], "Hello")
        self.assertEqual(len(edits), 3)
        reconstructed = rows[0]["text"]
        for e in reversed(edits):
            k = e["offset"]
            self.assertTrue(reconstructed.startswith(e["source"], k))
            self.assertEqual(e["segment"], 10)
            reconstructed = (
                reconstructed[:k]
                + e["replacement"]
                + reconstructed[k + len(e["source"]) :]
            )
        self.assertEqual(reconstructed, out[0]["text"])
        self.assertEqual(correct_thai(out), (out, []))

    def test_local_confirmation_for_name(self):
        rows = cues("มาลี", "มาลี", "คุณมาลีมาถึง", "คุณมาลิกลับบ้าน")
        out, edits = correct_thai(rows, [dict(name="มาลี")])
        self.assertEqual(out[-1]["text"], "คุณมาลีกลับบ้าน")
        self.assertEqual(out[-1]["raw"], "คุณมาลิกลับบ้าน")
        self.assertEqual(out[-1]["t"], 3)
        self.assertEqual(edits[0]["support"], 12)
        self.assertEqual(edits[0]["reason"], "thai_name")

    def test_conservative_frequency_distance_and_context(self):
        roster = [dict(name="มาลี")]
        repeats = ["คุณมาลีมาแล้ว"] * 3
        for lines in (
            repeats[:2] + ["คุณมาลิไปไหน"],
            repeats + ["เรียกมาลิ"],
            repeats + ["พัก"] * 24 + ["คุณมาลิไปไหน"],
            repeats + ["คุณมาลิกับมาลี"],
            repeats + ["คุณมาลิ้ง"],
        ):
            self.assertFalse(correct_thai(cues(*lines), roster)[1])

    def test_aliases_independent_names_and_ambiguous_forms(self):
        rows = cues("คุณมาลี", "คุณมาลี", "คุณมาลี", "คุณมาฬี")
        for people in (
            [dict(name="มาลี", aliases=["มาฬี"])],
            [dict(name="มาลี"), dict(name="มาฬี")],
            [dict(name="มาลี"), dict(name="มารี")],
        ):
            self.assertFalse(correct_thai(rows, people)[1])

    def test_silent_suffix_does_not_double_count(self):
        rows = cues("คุณสุนันท์", "คุณสุนันท์", "สุนันท์", "คุณสุนันมาแล้ว")
        out, _ = correct_thai(rows, [dict(name="สุนันท์")])
        self.assertEqual(out[-1]["text"], "คุณสุนันท์มาแล้ว")

    def test_homophones_only_change_in_context(self):
        rows = cues("ไม่ใช่แบบนั้นหรอก", "เค้าลาง", "เงินฆ่าไถ่", "เค้าคิดว่าจริงหรอ")
        out, edits = correct_thai(rows)
        self.assertEqual(
            [r["text"] for r in out],
            ["ไม่ใช่แบบนั้นหรอก", "เค้าลาง", "เงินค่าไถ่", "เขาคิดว่าจริงเหรอ"],
        )
        self.assertEqual(len(edits), 3)

    def test_guard_split_particle_and_protected_phrase(self):
        rows = cues("ไม่จริงหรอ", "กน่า", "เค้าคิดว่า")
        self.assertFalse(correct_thai(rows, [dict(name="เค้าคิด")])[1])
