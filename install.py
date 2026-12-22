"""Install ReelWit without modifying the host Python or existing model stores."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

BASE = Path(__file__).resolve().parent / "skills" / "reelwit"
sys.path.insert(0, str(BASE / "scripts"))
from rw_runtime import VERSION, call, install_runtime

FILES = (
    "SKILL.md",
    "THIRD_PARTY.md",
    "LICENSE",
    "requirements.txt",
    "requirements-speech.txt",
)
FOLDERS = {"scripts": ".py", "tests": ".py", "references": ".md", "agents": ".yaml"}


def stage(folder, runtime):
    for name in FILES:
        shutil.copy2(BASE / name, folder / name)
    for sub, ext in FOLDERS.items():
        (folder / sub).mkdir()
        for src in (BASE / sub).glob("*" + ext):
            if src.is_file() and not src.is_symlink():
                shutil.copy2(src, folder / sub / src.name)
    (folder / "runtime.json").write_text(
        json.dumps(
            dict(
                version=VERSION,
                environment=str(runtime),
                speech=(runtime / "speech.enabled").exists(),
            )
        ),
        encoding="utf8",
    )
    cli = folder / "scripts/reelwit.py"
    call(sys.executable, "-B", cli, "--version")
    with tempfile.TemporaryDirectory() as d:
        v = Path(d) / "install test.mp4"
        ff = runtime / ("Scripts/ffmpeg.exe" if os.name == "nt" else "bin/ffmpeg")
        call(
            ff,
            "-v",
            "error",
            "-nostdin",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=320x180:r=12:d=2",
            "-c:v",
            "libx264",
            "-threads",
            "1",
            v,
        )
        raw = subprocess.check_output(
            [sys.executable, "-B", cli, v, "--quick", "--cache", d]
        )
        result = json.loads(raw.splitlines()[-1])
        if not result.get("selected") or result["version"] != VERSION:
            raise RuntimeError("Verification failed")
        if not all(Path(g).is_file() for g in result["overview_grids"]):
            raise RuntimeError("No images from installation check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--target", choices=("codex", "claude", "both"), default="codex"
    )
    parser.add_argument(
        "--home",
        type=Path,
        default=Path.home(),
        help="Override home for isolated testing",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Back up and replace an existing installation",
    )
    parser.add_argument(
        "--speech",
        action="store_true",
        help="Install faster-whisper and download its model",
    )
    parser.add_argument(
        "--story",
        action="store_true",
        help="Include speech and pull the Qwen model using an existing local Ollama",
    )
    a = parser.parse_args()
    if sys.version_info[:2] != (3, 12):
        parser.error("Use Python 3.12")
    if a.story and not shutil.which("ollama"):
        parser.error("Install and start Ollama before using --story")
    home = a.home.expanduser().resolve()
    names = ("codex", "claude") if a.target == "both" else (a.target,)
    targets = [home / ("." + n) / "skills" / "reelwit" for n in names]
    for t in targets:
        if t.is_symlink() or t.is_junction() or (t.exists() and not t.is_dir()):
            parser.error(f"Expected a regular directory at {t}")
        if t.resolve() == BASE or t.resolve() in BASE.parents:
            parser.error("Install from a separate extracted release directory")
        if t.exists() and not a.replace:
            parser.error(f"{t} already exists. Use --replace for a backed-up upgrade.")
    root = home / ".reelwit"
    runtime = install_runtime(root / "envs", a.speech or a.story)
    if a.story:
        call(
            "ollama",
            "pull",
            "qwen3.5:9b",
            env=dict(os.environ, OLLAMA_HOST="127.0.0.1:11434"),
        )
    backups = root / "backups" / runtime.name
    changes = []
    try:
        for name, t in zip(names, targets):
            t.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=t.parent, prefix=".rw-stage-") as tmp:
                ready = Path(tmp) / "reelwit"
                ready.mkdir()
                stage(ready, runtime)
                old = None
                if t.exists():
                    if not a.replace:
                        raise FileExistsError(t)
                    backups.mkdir(parents=True, exist_ok=True)
                    old = backups / name
                    t.rename(old)
                    print("Backup", old)
                changes.append((t, old, ready.parent.name))
                ready.rename(t)
    except BaseException:
        for t, old, key in reversed(changes):
            if (
                t.exists()
                and (t / "runtime.json").is_file()
                and json.loads((t / "runtime.json").read_bytes()).get("environment")
                == str(runtime)
            ):
                t.rename(runtime / ("failed-" + key))
            if old and old.exists() and not t.exists():
                old.rename(t)
        raise
    for t in targets:
        print("Installed and verified", t)


if __name__ == "__main__":
    main()
