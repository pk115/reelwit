"""Provision the opt-in CPU tracker independently of the video environment."""

import hashlib
import os
from pathlib import Path
import shutil
import sys
import tempfile
from urllib.request import urlopen
import venv
from zipfile import ZipFile
from rw_runtime import PYTHON, cached, call

COMMIT = "2b90b9f5ceec907a1c18123530e92e794ad901a4"
ARCHIVE = "fe93082a71a885a427894b1eab76341768781b6b58a298a0717e03862097d137"
CHECKPOINT = "sam2.1_hiera_small.pt"
WEIGHTS = "6d1aa6f30de5c92224f8172114de081d104bbd23dd9dc5c58996f0cad5dc4d38"


def download(url, dest, expected):
    with urlopen(url, timeout=120) as response, dest.open("xb") as out:
        shutil.copyfileobj(response, out)
    with dest.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise RuntimeError(f"Unexpected SHA-256 for {dest.name}. Stopping setup.")


def provision(folder):
    home = Path(tempfile.mkdtemp(prefix="v411-", dir=folder))
    try:
        print("Preparing SAM 2.1 Small and CPU PyTorch (first use)", file=sys.stderr)
        archive = home / "sam.zip"
        download(
            "https://codeload.github.com/facebookresearch/sam2/zip/" + COMMIT,
            archive,
            ARCHIVE,
        )
        prefix = f"sam2-{COMMIT}/"
        with ZipFile(archive) as source:
            for item in source.infolist():
                if item.is_dir() or not item.filename.startswith(prefix + "sam2/"):
                    continue
                relative = Path(item.filename[len(prefix) :])
                if relative.is_absolute() or ".." in relative.parts:
                    raise RuntimeError("Invalid path in SAM archive")
                dest = home / "source" / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                with source.open(item) as src, dest.open("xb") as out:
                    shutil.copyfileobj(src, out)
        archive.unlink()
        download(
            "https://dl.fbaipublicfiles.com/segment_anything_2/092824/" + CHECKPOINT,
            home / CHECKPOINT,
            WEIGHTS,
        )
        venv.EnvBuilder(with_pip=True).create(home / "env")
        py = home / "env" / PYTHON
        pip = [
            py,
            "-I",
            "-m",
            "pip",
            "--isolated",
            "install",
            "--disable-pip-version-check",
        ]
        if sys.platform == "darwin":
            call(*pip, "torch==2.8.0", "torchvision==0.23.0")
        else:
            call(
                *pip,
                "--only-binary=:all:",
                "--index-url",
                "https://download.pytorch.org/whl/cpu",
                "torch==2.8.0+cpu",
                "torchvision==0.23.0+cpu",
            )
        call(
            *pip,
            "--use-pep517",
            "hydra-core>=1.3.2,<1.4",
            "iopath==0.1.10",
            "tqdm>=4.66,<5",
            "Pillow>=11,<14",
            "numpy>=2.1,<3",
        )
        call(py, "-I", "-m", "pip", "check")
        call(
            py,
            "-I",
            "-c",
            "import sys; sys.path.insert(0,sys.argv[1]); from sam2.build_sam import build_sam2_video_predictor",
            home / "source",
        )
        return home
    except BaseException:
        shutil.rmtree(home, ignore_errors=True)
        raise


def ready(home):
    return all(
        p.is_file()
        for p in (
            home / "env" / PYTHON,
            home / CHECKPOINT,
            home / "source/sam2/build_sam.py",
        )
    )


def runtime(device):
    override = os.environ.get("REELWIT_SAM")
    if override:
        home = Path(override).expanduser().resolve()
        if not ready(home):
            raise RuntimeError(
                "Invalid REELWIT_SAM. Check the environment, source and model files."
            )
        return home
    if device == "cuda":
        raise RuntimeError(
            "Set REELWIT_SAM to your CUDA runtime, or select auto or cpu."
        )
    return cached("sam2", provision, ready)
