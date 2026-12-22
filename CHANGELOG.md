# Changelog

## 5.2.0 (local)

- Prioritize uncertain or complex batch questions. Protect multipart answers and search a second transcript scene for Thai reviews. Default target is 59,999 tokens including the index.

## 5.1.0 (local)

- Check open speech answers against nearby raw cues. Keep the draft, matched quotes and timestamps available for audit.
- Normalize Thai phrases and recurring name variants conservatively. Retain original captions and log edits.
- Use the recorded story cost and current QA spend to prioritize follow-ups with `--token-budget`. The 79,999 default is a target for the index and one question batch. Base work can exceed the target.

## 5.0.0 (local)

- Index long recordings once in batches with per-character event timelines and traceable chapter ranges.
- Rank nearby speech with latent semantic analysis, character mentions and compact chapter routing.
- Share source windows across related open questions. Preserve visual and timestamped verification paths.
- Reuse the 4.1.1 environment without installing extra models.

## 4.1.1

- Install the self-contained skills/reelwit folder via the skills CLI or Codex skill-installer.
- Prepare isolated dependencies at first analysis. Share verified environments across local copies and serialize competing first launches.
- Fetch Whisper on demand for audio and SAM 2.1 Small for explicit segmentation. Keep Ollama optional.
- Exercise manager installation, cold startup, offline reuse and the earlier direct installer in CI.

## 4.1.0

- Analyze individual public YouTube videos and Shorts with time ranges, caption selection, source timestamps and media cache controls.
- Open a 64-cell overview for long indexes and retain the detailed sheets for verification.
- Install an isolated Python 3.12 runtime for Codex or Claude Code, with optional speech and story modes, backup on replacement and a generated-video check.
- Add bilingual guides, privacy and security notes, benchmark methodology, original artwork and an installation workflow for three operating systems.
