"""Isolated SAM 2.1 predictor. Reuse model weights but never track state across windows."""

import contextlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch


def main(home, batch, target):
    sys.path.insert(0, str(home / "source"))
    from sam2.build_sam import build_sam2_video_predictor

    if target == "auto":
        target = "cuda" if torch.cuda.is_available() else "cpu"
    if target == "cpu":
        torch.set_num_threads(2)
    precision = contextlib.nullcontext()
    if target == "cuda" and torch.cuda.is_bf16_supported():
        precision = torch.autocast("cuda", dtype=torch.bfloat16)
    with torch.inference_mode(), precision:
        predictor = build_sam2_video_predictor(
            config_file="configs/sam2.1/sam2.1_hiera_s.yaml",
            ckpt_path=str(home / "sam2.1_hiera_small.pt"),
            device=target,
            apply_postprocessing=False,
        )
        for index, job in enumerate(json.loads(batch.read_text(encoding="utf8"))):
            process(predictor, job, target, index)


def process(predictor, job, device, index):
    src = Path(job["input"])
    out = src / "sam2"
    out.mkdir()
    state = predictor.init_state(
        video_path=str(src), offload_video_to_cpu=True, offload_state_to_cpu=True
    )
    predictor.add_new_points_or_box(
        state, 0, 1, box=np.array(job["xyxy"], dtype=np.float32)
    )
    track = []
    for frame, ids, scores in predictor.propagate_in_video(state):
        mask = Image.fromarray((scores[0].squeeze(0) > 0).byte().cpu().numpy() * 255)
        x = mask.getbbox()
        box = None
        if x:
            a, b, c, d = x
            box = [
                a / mask.width,
                b / mask.height,
                (c - a) / mask.width,
                (d - b) / mask.height,
            ]
        label = f"{frame:04}"
        mask.save(out / (label + ".png"))
        with Image.open(src / (label + ".jpg")) as raw:
            paint = Image.new("RGB", raw.size, (247, 150, 6))
            overlay = Image.composite(Image.blend(raw, paint, 0.55), raw, mask)
            overlay.save(out / (label + ".jpg"), quality=91)
        track.append(
            dict(
                t=job["times"][frame],
                lost=box is None,
                box=box,
                area_px=mask.histogram()[255],
                mask=label + ".png",
            )
        )
    if len(track) != len(job["times"]):
        raise RuntimeError("Missing SAM output frames")
    (out / "track.json").write_text(json.dumps(track))
    (out / "run.json").write_text(
        json.dumps(
            dict(
                device=device,
                model="Meta SAM 2.1 Hiera Small",
                reused=index > 0,
                frames=len(track),
            )
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3])
