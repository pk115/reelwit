# What the measurements cover

## YouTube indexing in 4.1

These are individual development runs on one Windows machine. They timed preparation, caption retrieval or reuse, and visual indexing through `--transcribe`. They exclude installation, model downloads, subsequent reading and answering. No private media, captions or answer keys are distributed.

| Input | Size | Cues | Selected frames / sheets | Elapsed | All sheets¹ | Overview¹ |
|---|---|---:|---:|---:|---:|---:|
| Thai narration · 93m26s | 640×360 | 2,040 | 925 / 15 | 57.81 s | 29,221 | 2,015 |
| First 20 min of the same clip, cached source | 640×360 | 444 | 181 / 3 | 27.49 s | 5,794 | 2,015 |
| [David Amster's Catullus 51 lesson](https://www.youtube.com/watch?v=iDhBtqkK5yw) · 20 min | 1280×720 | 308 | 22 / 1 | 22.42 s | 1,011 | 1,011 |

¹ Estimated image tokens. For each image multiply its pixel area by `min(1, 1568 / longest_side)²`, sum across images, divide by 750 and round. A provider can use a different formula. Reading a single 64-cell overview instead of 15 sheets reduced this estimate by **93.1%** for the long clip. The full index was still generated. Skipping pages can miss brief events. Text, audio, questions, repeat reads, and output tokens are outside this estimate. The CLI counters measure only local model calls.

## Historical image-only story comprehension

One 20-minute gameplay clip, 24 open questions in Thai, no answer choices. A Codex reader saw each system's summary images. The table shows the recorded first evaluation for the configurations below. Elapsed time covers production of the visual summary.

| Summary generator | Correct | Accuracy | Image token estimate | Time |
|---|---:|---:|---:|---:|
| Original video-understand | 23/24 | 95.8% | 3,349 | 32.011 s |
| Video Understand Pro v1 | 17/24 | 70.8% | 7,733 | 115.261 s |
| Video Understand Pro v2 | 13/24 | 54.2% | 2,032 | 11.543 s |
| ReelWit v3 | 16/24 | 66.7% | 3,840 | 10.645 s |
| ReelWit v4 | 22/24 | 91.7% | 3,032 | 15.841 s |

This clip informed tuning after an 18/24 pilot. Further v4 readings scored 23/24 and 22/24. The reader matters substantially. Local Qwen 9B and Qwen3-VL 4B scored 3/24 and 2/24 on v4. The source set is private, so this comparison is descriptive. **There is no independent v4.1.0 comprehension score or guaranteed accuracy threshold.**

## Repeat a public timing run

From the installed skill folder with a new cache path and permission to process the video, run

```sh
python -X utf8 scripts/reelwit.py "https://youtu.be/iDhBtqkK5yw" --captions required --transcribe --cache ./trial-cache --discard-media
```

Record `origin`, resolution, `prepare_s`, `visual_s`, `segments`, `selected`, `grids` and `total_s` from the last JSON line. Network conditions, caption availability, encodings, hardware and cache state can change the result. To measure comprehension independently, freeze unseen clips, questions and grading rules before producing the sheets. Give the same reader only those images and questions, then record per-question scores and all retries separately.
