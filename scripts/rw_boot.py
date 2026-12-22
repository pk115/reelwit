"""Run installed entry points with their own interpreter and binary tools."""

import json
import os
from pathlib import Path
import subprocess
import sys


def activate():
    marker = Path(__file__).resolve().parents[1] / "runtime.json"
    if not marker.is_file():
        return
    env = Path(json.loads(marker.read_bytes())["environment"])
    folder = env / ("Scripts" if os.name == "nt" else "bin")
    python = folder / ("python.exe" if os.name == "nt" else "python")
    if not python.is_file():
        raise SystemExit(
            "ReelWit runtime missing. Run install.py --replace from the release."
        )
    if Path(sys.prefix) != env:
        raise SystemExit(
            subprocess.call([str(python), "-E", "-B", "-X", "utf8", *sys.argv])
        )
    os.environ["PATH"] = str(folder) + os.pathsep + os.environ.get("PATH", "")
