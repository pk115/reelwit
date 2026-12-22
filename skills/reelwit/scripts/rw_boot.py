"""Select the managed interpreter without writing into the skill folder."""

import json
import os
from pathlib import Path
import subprocess
import sys


def activate():
    if Path(sys.argv[0]).name == "reelwit.py" and sys.argv[1:] in (
        ["--version"],
        ["--help"],
        ["-h"],
    ):
        return
    if sys.version_info[:2] != (3, 12):
        raise SystemExit(
            "Run with Python 3.12 or uv run --no-project --python 3.12 <script> ..."
        )
    from rw_runtime import PYTHON, base_runtime

    marker = Path(__file__).resolve().parents[1] / "runtime.json"
    try:
        env = (
            Path(json.loads(marker.read_bytes())["environment"])
            if marker.is_file()
            else base_runtime()
        )
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        raise SystemExit(f"ReelWit setup failed: {exc}") from exc
    python = env / PYTHON
    if not python.is_file():
        raise SystemExit(
            "ReelWit runtime missing. Run install.py --replace from the release."
        )
    if Path(sys.prefix) != env:
        raise SystemExit(
            subprocess.call([str(python), "-E", "-B", "-X", "utf8", *sys.argv])
        )
    os.environ["PATH"] = str(python.parent) + os.pathsep + os.environ.get("PATH", "")
