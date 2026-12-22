![ReelWit 4.1.0 — Trace the story, frame by frame](assets/social-preview.png)

[ภาษาไทย](README.th.md) · [Benchmarks](docs/BENCHMARKS.md) · [Privacy](PRIVACY.md) · [Security](SECURITY.md) · [Release notes](CHANGELOG.md)

# ReelWit

A standalone video analysis skill for Codex and Claude Code. Turn a local video or an authorized public YouTube link into timestamped contact sheets. Follow the story across scene changes, match captions to frames and revisit uncertain moments.

![Six timestamped frames from a synthetic sunrise and sunset clip](assets/example.jpg)

*Actual output from a 12-second synthetic clip processed with `--quick`. Each label shows the time and shot index.*

## Install

Use **64-bit Python 3.12** with pip and venv, and an internet connection. Extract the entire ZIP to a separate folder. On Windows double-click **install.cmd**. On Linux or macOS open a terminal in the extracted folder and run `sh install.sh`. You can also run `python install.py` with Python 3.12.

The default installs into `~/.codex/skills/reelwit`. Packages, FFmpeg and Node.js live in an isolated environment under `~/.reelwit/envs`. Each install checks a generated video before switching to the new copy. Restart your agent after installation.

| Need | Command from the extracted release |
|---|---|
| Codex with images, public YouTube and available captions | `python install.py` |
| Claude Code only | `python install.py --target claude` |
| Both hosts with local Whisper transcription | `python install.py --target both --speech` |
| Local story synthesis and Q&A, including speech | Start local Ollama first, then run `python install.py --story` |

Choose one command. Model downloads can take several GB. For an upgrade repeat the desired command with `--replace`. It saves the previous skill under `~/.reelwit/backups`. Reuse your target and optional flags. The installer keeps existing environments for rollback. No other agent skill is required.

**Platform checks** · The base installer and offline suite passed on Windows x64 and Linux x64 in a Python 3.12 slim container. macOS is in the [CI matrix](.github/workflows/test.yml) and awaits a native run. The installer fetches compatible packages at install time. External services and package availability can change.

## Try it

In Codex, try `$reelwit Summarize demo.mp4 using images only. Cite three turning points and flag any gaps.`

For the CLI, open the installed folder. In PowerShell use `cd "$HOME/.codex/skills/reelwit"`. In a POSIX shell use `cd ~/.codex/skills/reelwit`. Substitute `.claude` for Claude Code and `python3.12` if needed.

```sh
python -X utf8 scripts/reelwit.py --version
python -X utf8 scripts/reelwit.py "/path/to/demo.mp4" --quick
python -X utf8 scripts/reelwit.py "https://youtu.be/iDhBtqkK5yw" --start 600 --end 613 --transcribe --captions required --discard-media
```

The last command uses [David Amster's public lesson](https://www.youtube.com/watch?v=iDhBtqkK5yw). Open `overview_grids` in the final JSON first. Look in the printed cache directory for `vision.json`, `transcript.json` when available, and `timestamps.md` for source links. A frame labeled 5 seconds in this window is at 10m05s in the original. Use `--at 5` with the same interval to check it.

With `--speech` use `--transcribe --lang auto` on a local file. With `--story` try `--lang auto --ask "Why did they leave?"`. Check evidence before quoting a generated answer. For optional OCR, tracking and Meta SAM 2, see [detail analysis](references/detail.md). For more options see [runtime](references/runtime.md) and [skill instructions](SKILL.md).

## Cost and privacy

In one 93m26s run, the full index produced 15 sheets in 57.81 s. Reading its overview alone reduced the estimated image tokens from 29,221 to 2,015. This can miss details. The [benchmark notes](docs/BENCHMARKS.md) separate timing, estimated image costs and historical story scores.

Use only permitted content. YouTube requires network access. Frames and transcripts remain in the local cache in plaintext. `--discard-media` removes the selected YouTube media copy only. Your agent may share outputs with its provider. See [privacy](PRIVACY.md).

## Maintenance

From the release directory, use a new empty test path for the following checks.

```sh
python install.py --target both --home ./test-home
python tools/check_install.py ./test-home
```

To uninstall, remove the desired installed `skills/reelwit` directory. Check `runtime.json` first and remove the referenced environment only if no other copy or backup needs it. Review retained caches and model stores separately.

## License and credit

[MIT](LICENSE) © 2026 ReelWit contributors. Inspired by [video-understand by warodom (andrewii23)](https://github.com/andrewii23/ii23-skills). The [upstream MIT notice and dependency credits](THIRD_PARTY.md) are included.
