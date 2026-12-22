# ReelWit 5.2.0 runtime

ReelWit is a standalone agent skill. None of its modules import a different agent skill, call another skill's entrypoint or need a project folder with a reference script. Run Python from S/scripts or use an absolute path to the requested script.

## Installation

Use Python 3.12 with pip and venv. Run scripts directly. A manager-installed copy has no runtime.json. On first analysis the launcher prepares a private environment in ~/.reelwit/envs for this release and platform, including FFmpeg, Node.js and yt-dlp. Set REELWIT_HOME to change the parent of envs. Cached setup is shared across managers. If a download fails, fix connectivity and retry the same command. Set REELWIT_OFFLINE=1 to prevent fresh automatic setup downloads. This flag does not block network access for URL inputs, third-party extras or your host agent.

For local audio when a transcript is required, the first use prepares [Whisper Large V3 Turbo](https://huggingface.co/mobiuslabsgmbh/faster-whisper-large-v3-turbo) revision 0a363e9161cbc7ed1431c9597a8ceaf0c4f78fcf. Use --device cpu or --device cuda to pin inference. Auto mode can fall back to CPU. Use --batch 2 for low VRAM. Use --quick to skip speech. See detail.md for SAM and optional extras.

Optional synthesis and local Q&A require Ollama at 127.0.0.1:11434 with qwen3.5:9b or another suitable local model selected by --model. The default analysis can return story_skipped with images and a transcript. The separate release installer still supports --speech, --story, --target and --replace for managed upgrades of direct installations.

## Public YouTube videos and Shorts

No other agent skill is required. YouTube retrieval uses its public media and caption endpoints. The worker runs in a separate Python process, has no browser cookie integration and writes no transport URLs in the analysis files. The ZIP contains skill code only. Local files work without yt-dlp. Use only content you may process. Private, login-restricted, members-only and live streams are outside this flow. A playlist without a video ID is rejected. A playlist parameter on a single video is ignored.

    python -X utf8 scripts/reelwit.py "https://www.youtube.com/watch?v=VIDEO_ID" --transcribe --captions required
    python -X utf8 scripts/reelwit.py "https://youtu.be/VIDEO_ID" --start 1m30s --end 04:00 --quick
    python -X utf8 scripts/reelwit.py "https://www.youtube.com/shorts/VIDEO_ID" --quick --discard-media

Replace VIDEO_ID with the video's 11-character ID. Quote URLs including any query parameters. The parser accepts watch, youtu.be, Shorts, embedded video and archived live links. It strips unrelated parameters and converts each to a single watch URL. Do not pass the user's URL to a shell without quoting.

- --start and --end accept seconds, MM:SS, HH:MM:SS or 1h2m3s. Each overrides the corresponding URL field. The start is inclusive, the end exclusive. Times are measured from the original video. Media durations can differ slightly from rounded YouTube durations. A cached whole video with matching settings can serve new ranges via FFmpeg. Otherwise, ranged extraction uses the selected interval and FFmpeg. Seeking, stream buffering and keyframes affect bytes transferred.
- Grid times, transcript cues, QA timestamps and --at use the local clip clock. With --start 90, --at 5 points to second 95 of the source. links.json maps each grid cell and available chapters, QA evidence or rewatch time back to the video. timestamps.md lists clickable grid links. Source links use whole seconds rounded down. Follow the paths printed for this run.
- The default resolution cap uses the shorter dimension. It targets 720 pixels for Shorts and videos up to 30 minutes, 480 up to 90 minutes and 360 for longer videos. Override with --height 144, 240, 360, 480, 720 or 1080. Available encodings can be smaller. Actual dimensions and formats are in source.json. Avoid claiming small text is readable without checking it.
- --captions auto tries eligible manual or automatic tracks in JSON3 or WebVTT before local ASR. --lang auto prefers original tracks. An explicit language can select a translated caption if available. --captions required stops when captions are missing. --captions off uses local ASR. For Whisper specify the spoken language or auto, never a desired translation language. --quick and --at skip speech entirely. Captions can omit speech, misspell names, or overlap at boundaries.
- The default YouTube path is ~/.cache/reelwit/youtube/<source-key>/<media-sha256>. The key includes video ID, interval, resolution policy and Shorts mode. Check origin in the final JSON for youtube, cache or cached-range. prepare_s includes lookup, download, subtitle retrieval or clipping, and visual_s covers indexing. Usage counters cover local model calls only.
- Temporary transfers are cleaned up on completion or handled errors. On subsequent YouTube runs within this cache, media.bin files unused for 7 days are removed. --discard-media deletes only this selection's media after processing, including an existing cached copy. Derived images, captions, notes and logs remain unencrypted for reuse. --refresh redownloads the requested source and rebuilds the selected passes. Use a private --cache directory when needed.

## Adaptive image summaries

Use `python -X utf8 scripts/reelwit.py "VIDEO" --quick` for a visual pass with no speech model or language model call. FFmpeg, PyAV, numpy, OpenCV, PySceneDetect, Pillow and requests must be available. Verify what is visible in the timestamped sheets. The sampler has no access to questions.

1. Find shot boundaries at source cadence. Check for motion around six times per second and at cuts. Compare each candidate against the last distinct image. Preserve a representative per detected shot, then prioritize short transitions, changed UI states and motion bursts. The default target is up to 72 cells, or one per shot if there are more cuts. A static shot can use just one or two cells.
2. Reduce repeated frames and persistent desktop margins. Preserve wide context and sometimes use a tighter crop for a localized change or unusual color. Quick zooms can pair a wider view with a center detail and an outcome. The first and last selected images retain the whole frame. Standard pages fit 36 cells at 224 × 126 plus timestamps. Above 72 images, use 64 cells per page at 192 × 108 plus timestamps. The budget is for additional cells. Video length and cut rate affect cost.
3. Decode the selected source frames. On ambiguous motion, compare nearby candidates up to 115 ms on either side within the same shot and prefer a sharp image close to the target. Only the selected image appears in the grid. --no-rewatch skips this neighborhood search. Source decoding is still needed to render each tile.

vision.json lists sheets in order. selection.json records the reason, target, actual time and crop of each image in normalized letterboxed coordinates. compact.json has the time and shot per tile. Above 72 cells, preview.jpg shows 64 images spread over the timeline, including the first and last selected images. preview.json identifies the full page and cell (both one-based), the timestamp and any YouTube link. Reading the preview can reduce image input but can miss events. The complete grids remain available. Only use the listed sheets, since older pages may remain after a refresh. Cache keys include the sampler version, cell budget and automatic refinement setting. Very brief events, small text and activity outside the crop can be missed. Do not infer inactivity from a gap between samples. Pair time evidence with images when reporting chronology.

For an image-only evaluation, supply only the fixed sheets and open questions to a fresh reader. Do not supply the index, transcript, answer key or extra seeks. Compare visual processing time separately from answering time. Token costs depend on the reader and image resizing.

## Reading the result

The normal story command prints timecoded speech or caption excerpts and writes the source evidence grouped by chapter to source.txt. It deliberately leaves the final narrative to the agent after checking the transcript and frames. Model-produced interpretations in overview.txt and story.json are unverified working notes. An empty warnings list only describes pipeline execution. Generated causes and chapter periods still require source review.

## Files and limits

Data including images, raw words, prompts in answer files, observations, person names, evidence and run timings are stored unencrypted under ~/.cache/reelwit/<file SHA256>. Choose --cache DIR for a different private location. The project directory and videos are never required as a source of answers. Read only the grids listed in vision.json. Re-run --refresh to rebuild the selected passes. The log runs.jsonl records local model input/output counts, including repeated context. These are not billed API usage. First startup and hardware affect wall time.

A question file is a JSON array. Omit choices for an open question.

    [{"question":"Why did the group leave?"},{"question":"Which setting appears first?","choices":{"A":"Harbor","B":"Station"}}]

Each answer has a basis, evidence rows with source times, and a review flag. The model can select a time that is adjacent to the correct line. Confirm the alignment for precise claims. Forced choice always returns a label, including for weak evidence. Inspect draft vs verified answers. For sparse speech, visual questions or explicit times, automatic QA can read up to five overview grids and recheck up to three source times per question. Model-selected times must match labels on the supplied pages. --no-rewatch disables those extra seeks. --ask and --questions include speech processing and can use more tokens than --quick. Review the full visual index manually for longer silent videos. Strong accents, music, conflicting speech, fast edits and uncertain spelling can affect results. A character list, role assignment, relationship or causal explanation is inferred and can be wrong. Check raw transcript and scene content before quoting.

Optional high-detail pages use a separate script and never replace the main index.

    python -X utf8 scripts/sheets.py "VIDEO" --start 10 --end 80 --cells 16 --budget 4200 --decode cpu

Specify --root with the complete per-video path for a custom cache. The default automatically picks 16, 36 or 64 cells according to window size. Budget is an estimate at 2100 per page. The selected subset is spread through time when budget is tight. Use --decode cuda for supported hardware and source codecs. The bounded overview index always uses the CPU.

## Credits

The project follows earlier experiments based on [video-understand by warodom (andrewii23)](https://github.com/andrewii23/ii23-skills), MIT, copyright 2026 warodom (andrewii23). Credit for the idea of timestamped contact sheets paired with speech. The new implementation is independent. No upstream executable or older skill is required. See THIRD_PARTY.md for provenance and original license notice. Other relevant software includes yt-dlp, yt-dlp-ejs, Node.js, FFmpeg, PySceneDetect, PyAV, OpenCV, OpenAI Whisper, faster-whisper, CTranslate2, Ollama, Alibaba Qwen, RapidOCR, ONNX Runtime, multilingual MiniLM and Meta SAM 2. Their code and weights remain under their respective licenses.

## v5 index
The v5 story cache contains events.json and story.json.graph with events, typed edges and per-character appearances. Short clips of at most three chapters keep detailed spelling correction. Longer clips group chapters into one-pass batches with unmodified source evidence. The original transcript always remains authoritative. The environment ABI is shared with 4.1.1 because dependencies are unchanged.

Open spoken QA builds an in-memory lexical and latent semantic index. For 12 to 1800 overlapping windows it computes a local low-rank projection. Outside those bounds lexical ranking still works. Multi-question requests can route against compact chapter descriptions. Answers are generated from adjacent source passages. For multiple questions, cluster nearby results to share contiguous passages. Batches normally contain up to three questions. Above 60,000 transcript characters they can include four to reduce overlap. With strongly ordered results, use nearby positions to correct isolated ordering errors. Each cited passage covers up to eight cues. In 5.1, text_rechecks counts questions checked against raw speech. --no-rewatch disables these follow-ups. Visual review, sparse speech, timestamps and choice questions follow a separate path.

## Speech verification and spending

The Thai pass uses local spelling patterns and recurring names with nearby context. Read story.json corrections for edit offsets in the input cue and the supporting cue when a name changes. Review raw in transcript_corrected.json or source.txt before using a correction. No source media or captions are overwritten.

For Thai questions, review one continuous raw scene around the cited speech against the draft. Use independent chapter routing to repair isolated outliers in strongly ordered requests. If quotes do not align, retry once without the draft when budget permits. Uncertain drafts and non-Thai checks start without a draft. Use remaining budget for a final source check on potentially incomplete Thai answers. Compound questions require separate matched quotes for both parts before substitution. For repeated or long answers read the source without the drafts to reduce anchoring. The calls field counts actual review requests per question. evidence_check contains the draft, cost, selected windows and matched quotes. Only matches in the supplied consecutive passages are eligible for new citations. Review partial matches, missing support and failed checks manually. A matched quote does not prove that a conclusion follows. A failed check leaves the draft flagged.

--token-budget targets one story index plus one batch of spoken open questions. The default is 59,999. Reserve the recorded cost of the index even on a cache hit. Charge routing, drafts and every review from Ollama usage, prioritize uncertain or multipart questions, shrink excerpts as headroom falls and skip reviews if counters are missing. Base passes are unconditional and prompt estimates vary with the tokenizer, so the target is not a guaranteed cap. Use 0 to skip optional speech checks. For a cold index followed by warm QA, compare index_plus_qa_tokens with the target. To audit actual spending across multiple runs sum input_tokens and output_tokens from each run once. Never add the cached index twice. No embedding API or additional model is required.
