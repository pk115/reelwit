"""Install ReelWit without modifying the host Python or existing model stores."""

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import venv

BASE = Path(__file__).resolve().parent
VERSION = "4.1.0"
FILES = ("SKILL.md", "THIRD_PARTY.md", "LICENSE")
FOLDERS = {"scripts": ".py", "tests": ".py", "references": ".md", "agents": ".yaml"}


def call(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def install_runtime(base, speech):
    base.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="v410-", dir=base))
    try:
        return setup_environment(runtime, speech)
    except BaseException:
        shutil.rmtree(runtime, ignore_errors=True)
        raise


def setup_environment(runtime, speech):
    print("Creating isolated Python environment", runtime, flush=True)
    venv.EnvBuilder(with_pip=True).create(runtime)
    folder = runtime / ("Scripts" if os.name == "nt" else "bin")
    py = folder / ("python.exe" if os.name == "nt" else "python")
    requirements = ["-r", BASE / "requirements.txt"]
    if speech:
        requirements.extend(["-r", BASE / "requirements-speech.txt"])
    call(
        py,
        "-I",
        "-m",
        "pip",
        "--isolated",
        "install",
        "--disable-pip-version-check",
        "--only-binary=:all:",
        *requirements,
    )
    call(py, "-I", "-m", "pip", "check")
    # Use the wheel's native FFmpeg, including libx264, in this environment only.
    binary = subprocess.check_output(
        [
            py,
            "-I",
            "-X",
            "utf8",
            "-c",
            "from imageio_ffmpeg import get_ffmpeg_exe; print(get_ffmpeg_exe())",
        ],
        env={k: v for k, v in os.environ.items() if k != "IMAGEIO_FFMPEG_EXE"},
        encoding="utf8",
    ).strip()
    dest = folder / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if Path(binary).resolve() != dest.resolve():
        shutil.copy2(binary, dest)
    call(dest, "-version", stdout=subprocess.DEVNULL)
    call(folder / ("node.exe" if os.name == "nt" else "node"), "--version")
    call(py, "-I", "-c", "import cv2,av,numpy,scenedetect,yt_dlp,requests,PIL")
    if speech:
        call(
            py,
            "-I",
            "-c",
            """from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel
snapshot_download('mobiuslabsgmbh/faster-whisper-large-v3-turbo',
 revision='0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf',
 allow_patterns=['*.json','model.bin'])""",
        )
        (runtime / "speech.enabled").touch()
    return runtime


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
