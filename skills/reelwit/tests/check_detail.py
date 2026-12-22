"""Standalone CPU smoke test. Add --extras to exercise installed OCR, search and SAM."""

import json
import os
from pathlib import Path
import tempfile
import subprocess
import sys
import numpy as np
import cv2


def main():
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "ภาพทดสอบ.mp4"
        cache = Path(tmp) / "root"
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            OPENCV_OPENCL_RUNTIME="disabled",
            OMP_NUM_THREADS="2",
        )
        raw = Path(tmp) / "rgb.avi"
        writer = cv2.VideoWriter(
            str(raw), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 180)
        )
        for i in range(20):
            img = np.zeros((180, 320, 3), np.uint8)
            cv2.putText(img, "BLUE CAR", (28, 44), 0, 1.2, (250, 250, 250), 3)
            cv2.rectangle(img, (20 + 4 * i, 80), (110 + 4 * i, 160), (236, 120, 20), -1)
            writer.write(img)
        writer.release()
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(raw),
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=660:duration=2",
                "-crf",
                "10",
                str(src),
            ],
            check=True,
        )

        def run(*args):
            cli = [
                sys.executable,
                "-X",
                "utf8",
                str(Path(__file__).resolve().parents[1] / "scripts/detail.py"),
                str(src),
                "--root",
                str(cache),
                *args,
            ]
            text = subprocess.check_output(cli, encoding="utf8", env=env)
            return json.loads(text.splitlines()[-1])

        def read(path):
            return json.loads(path.read_text(encoding="utf8"))

        d = Path(run("--mode", "map", "--audio", "--step", ".25")["details"])
        assert read(d / "audio.json")["windows"][0]["dominant_hz"] == 660
        sample = read(d / "samples.json")
        assert (
            len(sample) == 8
            and sample[-1]["palette"]
            and any(r["flow"] for r in sample)
        )
        (cache / "vision.json").write_text(json.dumps(dict(scenes=[0, 0.8, 1.4])))
        track = (
            Path(
                run("--at", ".2", "--until", "1.1", "--roi", ".05", ".4", ".4", ".58")[
                    "tracking"
                ]
            )
            / "0"
        )
        coords = read(track / "track.json")
        assert len(coords) == 6 and coords[-1]["box"][0] > coords[0]["box"][0]
        run("--note", "A blue car parked by the house", "--at", ".2")
        assert run("--query", "car", "--literal")["hits"][0]["t"] == 0.2
        print(
            "PASS audio, palette, motion, Thai path, cut-aware tracker, local notes and literal search",
            flush=True,
        )
        if "--extras" in sys.argv:
            d = Path(run("--ocr", "--until", ".2")["details"])
            assert "CAR" in str(read(d / "ocr.json")).upper()
            print("PASS OCR", flush=True)
            (cache / "transcript_corrected.json").write_text(
                json.dumps(dict(segments=[{"t": 1, "text": "She stirred her coffee"}]))
            )
            assert run("--query", "รถสีน้ำเงินจอดอยู่ข้างบ้าน")["hits"][0]["t"] == 0.2
            print("PASS multilingual retrieval", flush=True)
            jobs = cache / "jobs.json"
            jobs.write_text(
                json.dumps(
                    [
                        dict(at=t, until=t + 0.2, roi=[0.05, 0.4, 0.4, 0.58])
                        for t in [0, 0.2]
                    ]
                )
            )
            tracked = Path(
                run("--sam-batch", str(jobs), "--sam-device", "cpu")["tracking"]
            )
            for i in range(2):
                folder = tracked / str(i) / "sam2"
                info = read(folder / "run.json")
                assert info["reused"] == bool(i) and info["device"] == "cpu"
                assert len(read(folder / "track.json")) == 2
                assert read(folder / "track.json")[0]["area_px"] > 0
            print("PASS CPU SAM 2.1 batch tracking", flush=True)


if __name__ == "__main__":
    main()
