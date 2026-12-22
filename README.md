> Local build v5.2.0 prioritizes risky answers, preserves drafts and retrieves related scenes under a 59,999-token target. The GitHub instructions below refer to the published version.

![ReelWit 4.1.1 — Trace the story, frame by frame](assets/social-preview.png)

[ภาษาไทย](README.th.md) · [Benchmarks](docs/BENCHMARKS.md) · [Privacy](PRIVACY.md) · [Security](SECURITY.md) · [Release notes](CHANGELOG.md)

# ReelWit

Ask Codex or Claude Code what happened in a local video, a public YouTube video or a Short. ReelWit gives the agent a timeline of images and speech so you can check the answer against the source.

[Install](#one-command-install) · [Try an example](#try-it) · [See the benchmarks](docs/BENCHMARKS.md)

## What ReelWit can do

![ReelWit selects key frames of a sailboat, matches speech to the scene and zooms in on a detail at 01:24.](assets/features.webp)

- **Scan long videos quickly.** When an index exceeds 72 images, start with a 64-frame overview. The full sheets stay available for closer review.
- **Read dialogue alongside the action.** Use YouTube captions when available or transcribe speech locally with Whisper. Choose `--quick` for an image-only pass.
- **Check a claim at its source.** Follow a YouTube timestamp or use `--at 84` to revisit 1m24s into the analyzed clip. Track a selected object across frames with optional SAM 2.1.
- **Reuse work across agents.** Codex and Claude Code can share cached results. Once setup is complete, local visual analysis works offline. Ollama is optional.

## One-command install

From your project folder, install for Codex with [the skills CLI](https://github.com/vercel-labs/skills).

```sh
npx --yes skills@1.12.1 add pk115/reelwit -a codex -y
```

To install **v4.1.1 globally for both Codex and Claude Code**, run this command instead. Back up any custom copy first because `-y` accepts replacement.

```sh
npx --yes skills@1.12.1 add https://github.com/pk115/reelwit/tree/v4.1.1/skills/reelwit -g -a codex claude-code --copy -y
```

Start a new agent session after installation. The global command installs to `~/.agents/skills/reelwit` for Codex and `~/.claude/skills/reelwit` for Claude Code.

For a local checkout, replace `pk115/reelwit` in the first command with the absolute path to the repository. In Codex you can alternatively ask `$skill-installer Install skills/reelwit from pk115/reelwit`.

**Prerequisites** · The npx route uses Node.js with npm. For analysis use 64-bit Python 3.12 with venv and pip, or let `uv run --no-project --python 3.12` supply it in place of `python`. The skill needs internet access to prepare missing components. The installed folder contains everything needed to start setup.

| First use | Automatic setup |
|---|---|
| `--version` | No downloads |
| `--quick` or video analysis | Isolated Python packages, FFmpeg, Node.js and yt-dlp |
| `--transcribe --captions required` for YouTube | Uses available captions, skips Whisper |
| Audio transcription without usable captions | Whisper Large V3 Turbo, about 1.6 GB of weights |
| `--sam2` or `--sam-batch` in detail.py | Separate CPU PyTorch runtime, SAM 2.1 Small source and weights |
| Story and automatic Q&A | Optional. Start local Ollama with `qwen3.5:9b` for these features |

The agent can interpret sheets and transcripts without Ollama. With no suitable model the default analysis returns the available evidence and `story_skipped`. Explicit `--ask` and `--questions` need Ollama. The automatic path never pulls an Ollama model.

**Tested on Windows, Ubuntu and macOS** · Both the skills CLI and the direct installer passed the [4.1.1 installation and offline tests](https://github.com/pk115/reelwit/actions/runs/50962562471). These checks use a local checkout. We also installed directly from GitHub with the command above on Windows. Optional model downloads are outside this CI suite.

[Download the 4.1.1 ZIP and SHA-256 checksum](https://github.com/pk115/reelwit/releases/tag/v4.1.1) for a fixed release. The first command follows the default branch. The global command pins v4.1.1.

## Try it

![Six timestamped frames from a synthetic sunrise and sunset clip](assets/example.jpg)

*Actual output from a 12-second synthetic clip processed with `--quick`. Each label shows the time and shot index.*

In Codex, try `$reelwit Summarize demo.mp4 using images only. Cite three turning points and flag any gaps.`

For the global install, run `cd ~/.agents/skills/reelwit` for Codex or `cd ~/.claude/skills/reelwit` for Claude Code. For project CLI examples, run `cd .agents/skills/reelwit` for Codex or `cd .claude/skills/reelwit` for Claude Code. Use the actual install path if your agent installed elsewhere.

```sh
python -X utf8 scripts/reelwit.py --version
python -X utf8 scripts/reelwit.py "/path/to/demo.mp4" --quick
python -X utf8 scripts/reelwit.py "https://youtu.be/iDhBtqkK5yw" --start 600 --end 613 --transcribe --captions required --discard-media
```

The last command uses [David Amster's public lesson](https://www.youtube.com/watch?v=iDhBtqkK5yw). Open `overview_grids` in the final JSON first. Look in the printed cache directory for `vision.json`, `transcript.json` when available, and `timestamps.md` for source links. A frame labeled 5 seconds in this window is at 10m05s in the original. Use `--at 5` with the same interval to check it.

For transcription use `--transcribe --lang auto` on a local file. With local Ollama try `--lang auto --ask "Why did they leave?"`. Check evidence before quoting a generated answer. For optional OCR, tracking and Meta SAM 2, see [detail analysis](skills/reelwit/references/detail.md). For more options see [runtime](skills/reelwit/references/runtime.md) and [skill instructions](skills/reelwit/SKILL.md).

## Cost and privacy

In one 93m26s run, the full index produced 15 sheets in 57.81 s. Reading its overview alone reduced the estimated image tokens from 29,221 to 2,015. This can miss details. The [benchmark notes](docs/BENCHMARKS.md) separate timing, estimated image costs and historical story scores.

Use only permitted content. YouTube requires network access. Frames and transcripts remain in the local cache in plaintext. `--discard-media` removes the selected YouTube media copy only. Your agent may share outputs with its provider. See [privacy](PRIVACY.md).

## Maintenance

The automatic setup uses `~/.reelwit/envs` and leaves the skill folder free of environment pointers. Set `REELWIT_HOME` to a private folder to change the runtime location. Set `REELWIT_OFFLINE=1` to block automatic setup downloads after preparation. YouTube still requires network access. Read [runtime notes](skills/reelwit/references/runtime.md) for details.

The previous ZIP workflow remains available. Run `python install.py` from the repository root to prepare Codex immediately, or `python install.py --target both --speech` to preload transcription for both agents. Add `--replace` to back up the prior direct installation before upgrading. `--story` also pulls a local Ollama model. These flags belong to install.py.

Run `python tools/check_npx.py` to exercise the actual CLI and an offline second run in a disposable project. The explicit installer has separate checks in [CI](.github/workflows/test.yml).

To uninstall, use the same skill manager that installed ReelWit or remove only its skill directory. Keep environments referenced by other copies or backups. Model caches and derived video data have separate lifetimes.

## License and credit

[MIT](LICENSE) © 2026 ReelWit contributors. Inspired by [video-understand by warodom (andrewii23)](https://github.com/andrewii23/ii23-skills). The [upstream MIT notice and dependency credits](THIRD_PARTY.md) are included.
