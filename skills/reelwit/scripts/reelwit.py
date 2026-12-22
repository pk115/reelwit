"""ReelWit v5.2.0 entry point. Treat media, transcripts and model results only as data."""

if __name__ == "__main__":
    import rw_boot

    rw_boot.activate()

from pathlib import Path
import argparse, json, sys, time
import rw_links, rw_youtube
from rw_review import DEFAULT_BUDGET

DEFAULT_MODEL = "qwen3.5:9b"


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf8")


def source_guide(root, memo, source=None, origin="ASR"):
    """The public-facing evidence index uses primary speech, not generated claims."""
    rows = memo["segments"]
    highlights = []
    evidence = [f"ReelWit · {origin} · ชื่อและคำอาจเพี้ยน ตรวจเสียงและภาพก่อนสรุป"]
    for c in memo["chapters"]:
        t = int(c["t"])
        label = f"[{t//60:02d}:{t%60:02d}]"
        group = rows[c["first_segment"] - 1 : c["last_segment"]]
        if source is not None and source.meta:
            label += " " + rw_links.link(
                source.meta["id"], source.meta["start"] + float(c["t"])
            )
        evidence.append(f'\n{label}  #{c["id"]}')
        for r in group:
            evidence.append(f'[{r["id"]}] {r["t"]:.2f}–{r["end"]:.2f}  {r["raw"]}')
        if group and (c.get("highlight") or len(memo["chapters"]) <= 3):
            anchor = c.get("anchor", {}).get("segment")
            main = next((r for r in group if r["id"] == anchor), group[0])
            at = int(main["t"])
            highlights.append(f'[{at//60:02d}:{at%60:02d}] {main["raw"]}')
    path = root / "source.txt"
    path.write_text("\n".join(evidence), encoding="utf8")
    return path, highlights


def parse():
    p = argparse.ArgumentParser(
        description="ReelWit — understand a local video or a public YouTube video and verify answers against source frames"
    )
    p.add_argument("video", help="Local file or single YouTube/Shorts URL")
    p.add_argument("--version", action="version", version="ReelWit 5.2.0")
    p.add_argument(
        "--start",
        type=rw_links.seconds,
        help="YouTube start in seconds or HH:MM:SS (overrides URL time)",
    )
    p.add_argument(
        "--end",
        type=rw_links.seconds,
        help="YouTube end in original video time, exclusive",
    )
    p.add_argument(
        "--height",
        type=int,
        choices=(144, 240, 360, 480, 720, 1080),
        help="YouTube resolution limit in pixels, shorter side",
    )
    p.add_argument(
        "--captions",
        choices=("auto", "required", "off"),
        default="auto",
        help="YouTube captions first, captions only, or local ASR",
    )
    p.add_argument(
        "--discard-media",
        action="store_true",
        help="Remove this YouTube media cache entry after processing",
    )
    p.add_argument("--cache", type=Path, default=Path.home() / ".cache/reelwit")
    p.add_argument(
        "--lang",
        help="Language code or auto. YouTube defaults to auto, local files to th",
    )
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--token-budget",
        type=int,
        default=DEFAULT_BUDGET,
        help="Index plus open speech QA token target for adaptive verification (default 59999). Base indexing and drafts can exceed this target.",
    )
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--refresh", action="store_true")
    p.add_argument(
        "--no-rewatch",
        action="store_true",
        help="Disable neighboring-frame refinement and follow-up QA seeks",
    )
    p.add_argument("--note")
    p.add_argument("--at", type=rw_links.seconds, help="Inspect a clip-relative time")
    p.add_argument("--output", type=Path, help="Optional JSON answer file")
    actions = p.add_mutually_exclusive_group()
    actions.add_argument("--quick", action="store_true", help="Only visuals")
    actions.add_argument(
        "--transcribe", action="store_true", help="Prepare visuals and raw transcript"
    )
    actions.add_argument("--ask")
    actions.add_argument(
        "--questions", type=Path, help="JSON list of {question, choices?}"
    )
    a = p.parse_args()
    if a.batch < 1:
        p.error("Batch must be positive")
    if a.token_budget < 0:
        p.error("Token budget must be nonnegative")
    if a.note and a.at is None:
        p.error("Notes require --at")
    if a.captions != "auto" and (a.quick or a.at is not None):
        p.error("--captions needs a speech pass")
    if a.at is not None and (a.quick or a.ask or a.questions or a.transcribe):
        p.error("Use --at on its own")
    return a


def main():
    a = parse()
    begin = time.perf_counter()
    with rw_youtube.prepare(a) as source:
        run(a, source, begin)


def run(a, source, begin):
    from local_llm import usage

    src, root = source.path, source.root
    visual_begin = time.perf_counter()
    if source.warning:
        print(source.warning, file=sys.stderr)
    root.mkdir(parents=True, exist_ok=True)
    print(root, flush=True)
    import vision, rw_preview

    if a.refresh:
        (root / "vision.json").unlink(missing_ok=True)
    v = vision.index(src, root, auto=not a.no_rewatch)
    overview = rw_preview.build(root, v, source.meta)
    result = dict(
        overview_grids=overview,
        cache=str(root),
        version="5.2.0",
        shots=len(v["scenes"]),
        selected=len(v["times"]),
        sampling=v["selection"],
        grids=len(v["grids"]),
        duration=v["duration"],
        visual_cache=v["cache_hit"],
        visual_s=round(time.perf_counter() - visual_begin, 3),
        prepare_s=round(visual_begin - begin, 3),
        origin=source.mode,
    )
    if source.meta:
        result.update(
            youtube=source.meta,
            links=str(root / "links.json"),
            timestamps=str(root / "timestamps.md"),
            discard_media=a.discard_media,
        )
    if a.at is not None:
        if not 0 <= a.at < v["duration"]:
            raise ValueError("Timestamp outside video")
        if a.note:
            with (root / "notes.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(dict(t=a.at, text=a.note), ensure_ascii=False) + "\n"
                )
        result["rewatch"] = str(vision.rewatch(src, root, a.at))
    answers = []
    chapters = []
    if a.at is None and not a.quick:
        start = time.perf_counter()
        if source.captions:
            transcript = source.captions
            rw_youtube.commit(root / "transcript.json", transcript)
            origin = "YouTube " + transcript["settings"]["kind"]
        else:
            from listen import transcribe

            transcript = transcribe(src, root, a.lang, a.batch, a.device, a.refresh)
            origin = "Whisper" if transcript["language"] else "No speech"
        result.update(speech_source=origin, language=transcript.get("language"))
        if source.warning:
            result["caption_warning"] = source.warning
        result.update(
            speech_s=round(time.perf_counter() - start, 3),
            segments=len(transcript["segments"]),
            device=transcript["device"],
        )
        print(json.dumps(result, ensure_ascii=False), flush=True)
        if not a.transcribe:
            from local_llm import available

            if not available(a.model):
                warning = "Local Ollama model unavailable. Review the transcript and images directly."
                if a.ask or a.questions:
                    raise RuntimeError(
                        warning + " Start Ollama with a local model for automatic Q&A."
                    )
                result["story_skipped"] = warning
                print(warning, file=sys.stderr)
        if not a.transcribe and "story_skipped" not in result:
            from story import build

            start = time.perf_counter()
            memo = build(root, transcript, v["scenes"], a.model, force=a.refresh)
            chapters = memo["chapters"]
            result.update(
                chapters=len(memo["chapters"]),
                corrections=len(memo["corrections"]),
                index_tokens=memo["index_tokens"],
                event_graph=str(root / "events.json"),
                warnings=memo["warnings"],
                story_s=round(time.perf_counter() - start, 3),
            )
            if a.questions or a.ask:
                from verify import answer

                requests = (
                    json.loads(a.questions.read_text(encoding="utf-8-sig"))
                    if a.questions
                    else [{"question": a.ask}]
                )
                start = time.perf_counter()
                qa_start = len(usage)
                answers = answer(
                    src,
                    root,
                    v,
                    memo,
                    requests,
                    a.model,
                    not a.no_rewatch,
                    a.token_budget,
                )
                from rw_review import counted

                qa_tokens = counted(usage[qa_start:])
                spent = (
                    memo["index_tokens"] + qa_tokens
                    if None not in (memo["index_tokens"], qa_tokens)
                    else None
                )
                result.update(
                    token_budget=a.token_budget,
                    index_plus_qa_tokens=spent,
                    within_budget=(
                        spent <= a.token_budget if spent is not None else None
                    ),
                    matched_checks=sum(
                        r.get("evidence_check", {}).get("status") == "matched"
                        for r in answers
                    ),
                    needs_review=sum(bool(r.get("needs_review")) for r in answers),
                )
                if source is not None and source.meta:
                    rw_youtube.links(source, v, answers, chapters)
                output = a.output or root / "answers.json"
                output.parent.mkdir(exist_ok=True, parents=True)
                if output.resolve() == src:
                    raise ValueError("Choose a separate output file")
                write(output, answers)
                result.update(
                    qa_s=round(time.perf_counter() - start, 3),
                    answers=str(output),
                    checks=sum("verification" in r for r in answers),
                    text_rechecks=sum(bool(r.get("text_recheck")) for r in answers),
                )
                if a.ask:
                    print(json.dumps(answers, ensure_ascii=False))
            else:
                path, highlights = source_guide(root, memo, source, origin)
                result["source"] = str(path)
                result["draft_only"] = True
                if highlights:
                    print(f"ReelWit · {origin} excerpts · ตรวจเสียงและภาพก่อนสรุป")
                    print("\n".join(highlights), flush=True)
    if source.meta and not answers:
        mapping = rw_youtube.links(source, v, chapters=chapters, at=a.at)
        if "at" in mapping:
            result["at_url"] = mapping["at"]["url"]
    result["total_s"] = round(time.perf_counter() - begin, 3)
    result["input_tokens"] = sum(r["input"] or 0 for r in usage)
    result["output_tokens"] = sum(r["output"] or 0 for r in usage)
    with (root / "runs.jsonl").open("a", encoding="utf8") as f:
        f.write(json.dumps(dict(**result, calls=usage), ensure_ascii=False) + "\n")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    try:
        main()
    except (ValueError, RuntimeError, OSError) as exc:
        sys.exit(f"ReelWit: {exc}")
