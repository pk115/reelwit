"""Local batched ASR. No network or external skill needed at inference."""

if __name__ == "__main__":
    import rw_boot

    rw_boot.activate()

from pathlib import Path
import os, sys, json, time, tempfile

MODEL = "mobiuslabsgmbh/faster-whisper-large-v3-turbo"
DLL_HANDLES = []


def cuda_paths():
    if os.name != "nt":
        return
    paths = [
        p
        for d in ["reelwit-runtime", "vup-cuda"]
        for p in (Path.home() / ".cache" / d / "nvidia").glob("*/bin")
    ]
    os.environ["PATH"] = os.pathsep.join([str(p) for p in paths] + [os.environ["PATH"]])
    DLL_HANDLES.extend(os.add_dll_directory(str(p)) for p in paths)


def transcribe(src, root, lang="th", batch=8, device="auto", force=False):
    root.mkdir(parents=True, exist_ok=True)
    target = root / "transcript.json"
    settings = dict(model=MODEL, lang=lang, version=3, requested=device, batch=batch)
    if target.exists() and not force:
        old = json.loads(target.read_text(encoding="utf8"))
        if old.get("settings") == settings:
            return old
    cuda_paths()
    try:
        import ctranslate2, av
        from faster_whisper import WhisperModel, BatchedInferencePipeline
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "For local speech run install.py --replace --speech from the release. "
            "For images only use --quick."
        ) from exc

    start = time.perf_counter()
    gpu = ctranslate2.get_cuda_device_count() > 0 and device != "cpu"
    if device == "cuda" and not gpu:
        raise RuntimeError("CUDA unavailable")
    with av.open(str(src)) as video:
        s = video.streams.video[0]
        length = float(
            s.duration * s.time_base if s.duration else (video.duration or 0) / 1e6
        )
        has_audio = bool(video.streams.audio)
    rows = []
    if has_audio:

        def infer(gpu):
            model = WhisperModel(
                snapshot_download(
                    MODEL,
                    revision="0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf",
                    local_files_only=True,
                ),
                device="cuda" if gpu else "cpu",
                compute_type="float16" if gpu else "int8",
                local_files_only=True,
            )
            pipe = BatchedInferencePipeline(model=model)
            segs, info = pipe.transcribe(
                str(src),
                language=None if lang == "auto" else lang,
                beam_size=5,
                temperature=0,
                chunk_length=22,
                batch_size=batch if gpu else 2,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters=dict(min_silence_duration_ms=420, speech_pad_ms=240),
                condition_on_previous_text=False,
            )
            for s in segs:
                if s.text.strip() and (not length or s.start < length):
                    rows.append(
                        dict(
                            t=round(s.start, 3),
                            end=round(min(s.end, length or s.end), 3),
                            text=s.text.strip(),
                            logprob=round(s.avg_logprob, 3),
                        )
                    )
            return info.language

        try:
            language = infer(gpu)
        except RuntimeError as exc:
            if not gpu or device != "auto":
                raise
            print("GPU ASR failed. Switching to CPU.", str(exc), file=sys.stderr)
            gpu = False
            rows.clear()
            language = infer(False)
    else:
        language = None
    data = dict(
        duration=length,
        settings=settings,
        language=language,
        device="cuda" if gpu else "cpu",
        segments=rows,
        seconds=round(time.perf_counter() - start, 3),
    )
    with tempfile.NamedTemporaryFile(
        dir=root, delete=False, mode="w", encoding="utf8"
    ) as f:
        json.dump(data, f, ensure_ascii=False)
    Path(f.name).replace(target)
    return data


if __name__ == "__main__":
    data = transcribe(Path(sys.argv[1]).resolve(), Path(sys.argv[2]))
    print(data["device"], data["seconds"], len(data["segments"]))
