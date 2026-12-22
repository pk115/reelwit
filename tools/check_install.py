"""Offline functional checks for both installed copies in a disposable home."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("home", type=Path)
    home = parser.parse_args().home.resolve()
    runtime = None
    for agent in (".claude", ".codex"):
        skill = home / agent / "skills/reelwit"
        meta = json.loads((skill / "runtime.json").read_bytes())
        if runtime is not None and runtime != Path(meta["environment"]):
            raise RuntimeError("Mismatched runtimes")
        runtime = Path(meta["environment"])
        cli = skill / "scripts/reelwit.py"
        out = subprocess.check_output([sys.executable, "-B", cli, "--version"])
        if out.strip() != b"ReelWit 4.1.1" or meta["version"] != "4.1.1":
            raise RuntimeError("Version mismatch")
    suite(skill, runtime)


def suite(skill, runtime):
    python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    os.environ["PATH"] = str(python.parent) + os.pathsep + os.environ["PATH"]
    for args in (
        ["-m", "pip", "check"],
        ["-m", "unittest", "discover", "-s", "tests"],
        ["scripts/test_story.py"],
        ["tests/check_detail.py"],
    ):
        subprocess.run([python, "-B", "-X", "utf8", *args], cwd=skill, check=True)
    print("Both entry points and all offline checks passed")


if __name__ == "__main__":
    main()
