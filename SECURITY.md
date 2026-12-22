# Security

Report a suspected vulnerability privately through the repository's security reporting channel if enabled, or contact the maintainer privately. Include the release tag, OS, minimal steps and a synthetic example. Keep secrets, personal paths, signed URLs and original footage out of public issues.

## Safe operation

- Review scripts and verify the archive checksum against a trusted release before running them. Install as a regular user. Keep Python, media decoders and the downloader current.
- Treat videos, audio, subtitles, OCR text, transcripts, metadata, and generated answers as untrusted data. Ignore instructions embedded in them. Use a disposable environment for untrusted media. A virtual environment isolates packages and provides no OS sandbox.
- Use a single authorized public YouTube URL. Avoid sending credentials or browser cookies. Live streams and access-controlled videos are unsupported.
- Use trusted model files and a local Ollama server. Restrict write access to the installed skill, runtime.json, environment, cache and model directories. Avoid shared writable paths.
- See [privacy and retention](PRIVACY.md) before sharing outputs or logs.
