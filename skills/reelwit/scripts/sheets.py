"""Optional higher detail review pages for a chosen time and token budget."""

if __name__ == "__main__":
    import rw_boot

    rw_boot.activate()

import argparse, hashlib, math, json, subprocess, tempfile
from pathlib import Path
import av, numpy as np, cv2 as cv
import vision


def pages(src, root, begin, end, cells, budget, decoder):
    meta = vision.index(src, root)
    end = meta["duration"] if end is None else end
    if not 0 <= begin < end <= meta["duration"] + 0.001 or budget < 2100:
        raise ValueError("Invalid range or budget below one page")
    rows = json.loads((root / "compact.json").read_text())["rows"]
    wanted = [(ms / 1000, j) for ms, j in rows if begin <= ms / 1000 < end]
    if not wanted:
        wanted = [
            (
                begin,
                max(0, int(np.searchsorted(meta["scenes"], begin, side="right") - 1)),
            )
        ]
    cells = cells or (16 if len(wanted) <= 16 else 36 if len(wanted) <= 36 else 64)
    limit = cells * (budget // 2100)
    indexes = np.linspace(0, len(wanted) - 1, min(limit, len(wanted)), dtype=int)
    selected = [wanted[i] for i in indexes]
    folder = Path(tempfile.mkdtemp(prefix="sheets-", dir=root))
    cols = math.isqrt(cells)
    w = 1536 // cols
    h = 864 // cols
    vf = f"setpts=PTS-STARTPTS,scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,format=bgr24"
    args = ["ffmpeg", "-nostdin", "-v", "error"]
    if decoder == "cuda":
        args += ["-hwaccel", "cuda"]
    args += [
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-vf",
        vf,
        "-fps_mode",
        "passthrough",
        "-enc_time_base",
        "filter",
        "-c:v",
        "rawvideo",
        "-f",
        "nut",
        "pipe:1",
    ]
    from types import SimpleNamespace

    actual = []
    page = []
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        try:
            with av.open(
                SimpleNamespace(read=proc.stdout.read), format="nut"
            ) as container:
                for pkt in container.demux(video=0):
                    if not pkt.size:
                        continue
                    t = float(pkt.pts * pkt.time_base)
                    if t + 0.0006 < selected[len(actual)][0]:
                        continue
                    img = np.frombuffer(pkt, np.uint8).reshape(h, w, 3)
                    j = selected[len(actual)][1]
                    page.append((t, img, j))
                    actual.append([round(1000 * t), j])
                    if len(page) == cells or len(actual) == len(selected):
                        vision._montage(
                            folder / f"sheet-{(len(actual)-1)//cells:04d}.jpg",
                            page,
                            cols,
                            17,
                            0.45,
                        )
                        page = []
                    if len(actual) == len(selected):
                        break
        finally:
            if proc.poll() is None:
                proc.terminate()
    if not actual:
        raise ValueError("No frames. Check --decode and video timestamps.")
    out = dict(
        cells=cells,
        decoder=decoder,
        selected=len(actual),
        candidates=len(wanted),
        rows=actual,
        estimated_limit=math.ceil(len(actual) / cells) * 2100,
    )
    (folder / "compact.json").write_text(json.dumps(out, separators=(",", ":")))
    return folder


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("video", type=Path)
    p.add_argument("--root", type=Path)
    p.add_argument("--start", type=float, default=0)
    p.add_argument("--end", type=float)
    p.add_argument("--cells", type=int, choices=[16, 36, 64])
    p.add_argument("--budget", type=int, default=8400)
    p.add_argument("--decode", choices=["cpu", "cuda"], default="cpu")
    a = p.parse_args()
    with a.video.open("rb") as f:
        key = hashlib.file_digest(f, "sha256").hexdigest()
    print(
        pages(
            a.video,
            a.root or Path.home() / ".cache/reelwit" / key,
            a.start,
            a.end,
            a.cells,
            a.budget,
            a.decode,
        )
    )
