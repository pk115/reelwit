# Privacy and storage

- The base installer downloads wheels from Python package infrastructure. Optional speech fetches Whisper weights from Hugging Face. The story installer asks a local Ollama service to pull a model. Optional OCR or search tools can fetch missing assets.
- Local visual indexing works offline after installation. The Python story client posts inputs to Ollama at `127.0.0.1:11434`. Use a trusted local instance with local models. Your host agent may send any frames, captions, questions or files it reads to its own provider. Check its settings before handling sensitive footage.
- Public URL requests contact YouTube and its media services via yt-dlp. They can expose your IP address and requested video. ReelWit does not require browser cookies. Only process content you have permission to use.
- Outputs in `~/.cache/reelwit` may include source metadata, paths, frames, captions, prompts, answers, timestamps and logs in plaintext. Use `--cache DIR` to isolate a job in a private folder. Keep it outside shared or synchronized folders.
- `--discard-media` removes the selected YouTube media copy, including a previously cached copy. Other downloaded media unused for seven days is eligible for cleanup on a later YouTube run in that cache. Derived data persists. Delete the specific job folder after review if you want those outputs removed. Local input files remain in place.
- Installer environments and backups live in `~/.reelwit`. Model stores and custom output paths have separate lifetimes. The installer does not erase those stores on upgrade.
