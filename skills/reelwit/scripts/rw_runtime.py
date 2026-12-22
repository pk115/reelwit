"""Standard-library setup shared by first launch and the optional explicit installer."""

from pathlib import Path
import os, sys, shutil, subprocess, tempfile, venv
import platform
from rw_youtube import lock, commit, read, safe_dir

BASE = Path(__file__).resolve().parents[1]
VERSION = "5.2.0"
# v5 uses exactly the v4.1.1 dependency set.
ENV_ABI = "4.1.1"
MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
REVISION = "0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf"
PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"


def root():
    return (
        Path(os.environ.get("REELWIT_HOME") or Path.home() / ".reelwit")
        .expanduser()
        .resolve()
    )


def online(feature):
    if os.environ.get("REELWIT_OFFLINE") == "1":
        raise RuntimeError(
            f"{feature} is not prepared. Disable REELWIT_OFFLINE for initial setup."
        )


def cached(name, prepare, valid):
    """Publish only verified environments. The venv stays at its original path."""
    key = f"{name}-{ENV_ABI}-{sys.platform}-{platform.machine()}"
    folder = safe_dir(root() / "envs" / key)
    pointer = folder / "ready.json"
    with lock(folder, wait=1800):
        current = read(pointer).get("directory")
        if (
            isinstance(current, str)
            and current.startswith("v411-")
            and Path(current).name == current
        ):
            path = folder / current
            if not path.is_symlink() and not path.is_junction() and valid(path):
                return path
        online(name)
        path = prepare(folder)
        if not valid(path):
            raise RuntimeError(f"{name} verification failed")
        commit(pointer, {"directory": path.name})
        return path


def base_runtime():
    def valid(d):
        ext = ".exe" if os.name == "nt" else ""
        return all(
            (d / PYTHON).with_name(name + ext).is_file()
            for name in ("python", "ffmpeg", "node")
        )

    return cached("base", lambda d: install_runtime(d, False), valid)


def ensure_speech(runtime):
    if not (runtime / "pyvenv.cfg").is_file() or not runtime.name.startswith("v411-"):
        raise RuntimeError("Launch speech through the installed ReelWit CLI.")
    marker = runtime / "speech.enabled"

    def installed():
        return marker.is_file() and all(
            (Path(marker.read_text(encoding="utf8")) / f).is_file()
            for f in (
                "model.bin",
                "tokenizer.json",
                "config.json",
                "vocabulary.json",
                "preprocessor_config.json",
            )
        )

    if installed():
        return
    with lock(runtime, wait=1800):
        if installed():
            return
        online("Whisper")
        print("Preparing local Whisper transcription (first use)", file=sys.stderr)
        py = runtime / PYTHON
        call(
            py,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "install",
            "--disable-pip-version-check",
            "--only-binary=:all:",
            "-r",
            BASE / "requirements.txt",
            "-r",
            BASE / "requirements-speech.txt",
        )
        call(py, "-I", "-m", "pip", "check")
        code = """from huggingface_hub import snapshot_download
from faster_whisper import WhisperModel
import sys
from pathlib import Path
files=['config.json','tokenizer.json','preprocessor_config.json','vocabulary.json','model.bin']
path=Path(snapshot_download(sys.argv[1],revision=sys.argv[2],allow_patterns=files,token=False))
if not all((path/name).is_file() for name in files):
    raise RuntimeError("Incomplete Whisper snapshot")
Path(sys.argv[3]).write_text(str(path),encoding="utf8")
"""
        tmp = marker.with_suffix(".tmp")
        call(
            py,
            "-I",
            "-c",
            code,
            MODEL,
            REVISION,
            tmp,
            env=dict(os.environ, HF_HUB_DISABLE_XET="1", HF_HUB_DISABLE_TELEMETRY="1"),
        )
        tmp.replace(marker)


def call(*args, **kwargs):
    kwargs.setdefault("stdout", sys.stderr)
    try:
        subprocess.run(args, check=True, **kwargs)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"Setup failed running {args[0]} (exit {exc.returncode}). Check the log and retry."
        ) from exc


def install_runtime(base, speech):
    base.mkdir(parents=True, exist_ok=True)
    runtime = Path(tempfile.mkdtemp(prefix="v411-", dir=base))
    try:
        return setup_environment(runtime, speech)
    except BaseException:
        shutil.rmtree(runtime, ignore_errors=True)
        raise


def setup_environment(runtime, speech):
    print("Creating isolated Python environment", runtime, file=sys.stderr, flush=True)
    venv.EnvBuilder(with_pip=True).create(runtime)
    folder = runtime / ("Scripts" if os.name == "nt" else "bin")
    py = folder / ("python.exe" if os.name == "nt" else "python")
    requirements = ["-r", BASE / "requirements.txt"]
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
        ensure_speech(runtime)
    return runtime
