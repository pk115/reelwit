"""Exercise the real skills CLI, lazy setup and offline reuse in a new project."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from check_install import suite


def main():
    home = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(prefix="rw test ") as tmp:
        project = Path(tmp)
        root = project / "runtime"
        os.environ.update(
            REELWIT_HOME=str(root), DISABLE_TELEMETRY="1", SKILLS_NO_TELEMETRY="1"
        )
        start = time.monotonic()
        subprocess.run(
            [
                shutil.which("npx.cmd" if os.name == "nt" else "npx"),
                "--yes",
                "skills@1.12.1",
                "add",
                str(home),
                "-a",
                "codex",
                "claude-code",
                "--copy",
                "-y",
            ],
            cwd=project,
            check=True,
        )
        print(f"skills add: {time.monotonic()-start:.2f} s", flush=True)
        video = project / "two shots.y4m"
        video.write_bytes(
            b"YUV4MPEG2 W320 H180 F10:1 Ip A1:1 C420jpeg\n"
            + b"".join(
                b"FRAME\n"
                + bytes([40 if i < 10 else 200]) * (320 * 180)
                + bytes([128]) * (320 * 90)
                for i in range(20)
            )
        )
        for host in [".agents", ".claude"]:
            skill = project / host / "skills/reelwit"
            if (skill / "runtime.json").exists():
                raise RuntimeError("Packaged a machine-specific pointer")
            cmd = [
                sys.executable,
                "-B",
                "-S",
                "-X",
                "utf8",
                str(skill / "scripts/reelwit.py"),
            ]
            if (
                subprocess.check_output([*cmd, "--version"], cwd=project).strip()
                != b"ReelWit 5.2.0"
            ):
                raise RuntimeError("Version mismatch")
            if host == ".agents" and root.exists():
                raise RuntimeError("Version check unexpectedly installed packages")
            start = time.monotonic()
            output = subprocess.check_output(
                [
                    *cmd,
                    str(video),
                    "--cache",
                    str(project / ("cache" + host)),
                    "--quick",
                ],
                cwd=project,
            )
            data = json.loads(output.splitlines()[-1])
            if data["shots"] != 2 or not Path(data["overview_grids"][0]).is_file():
                raise RuntimeError("Expected an overview of two shots")
            print(f"{host} video: {time.monotonic()-start:.2f} s", flush=True)
            os.environ["REELWIT_OFFLINE"] = "1"
        markers = list(root.glob("envs/*/ready.json"))
        if len(markers) != 1 or list(root.rglob("speech.enabled")):
            raise RuntimeError(
                "Expected a single shared base environment without optional models"
            )
        marker = markers[0]
        suite(skill, marker.parent / json.loads(marker.read_bytes())["directory"])


if __name__ == "__main__":
    main()
