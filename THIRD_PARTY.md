# Acknowledgment

ReelWit is an independent successor to work inspired by video-understand in andrewii23/ii23-skills, revision c93640f4cfdaceeeede08e81a244260b5f4bf216. Original upstream notice follows.

MIT License

Copyright (c) 2026 warodom (andrewii23)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

## YouTube support

ReelWit 4.1 uses [yt-dlp](https://github.com/yt-dlp/yt-dlp), [yt-dlp-ejs](https://github.com/yt-dlp/ejs), [Node.js](https://nodejs.org/) and FFmpeg as external dependencies. They are distributed separately under their own licenses. No source video or caption data is included in this skill.

## Components installed separately

The installer resolves packages listed in requirements.txt and optionally requirements-speech.txt. These include PyAV, PySceneDetect, OpenCV, NumPy, Pillow, Requests, imageio-ffmpeg (including the FFmpeg build it provides) and nodejs-wheel. Optional speech and analysis paths use faster-whisper, CTranslate2, Hugging Face Hub, Whisper, Ollama, Qwen, RapidOCR, ONNX Runtime, MiniLM and Meta SAM 2. Each project and model retains its own license. No model weights, third-party wheels or runtimes are redistributed in the source archive.

Automatic SAM 2 setup uses [Meta SAM 2](https://github.com/facebookresearch/sam2/tree/2b90b9f5ceec907a1c18123530e92e794ad901a4), Hiera Small 2.1 weights, PyTorch, torchvision, Hydra and iopath. They are fetched separately when requested. See the [upstream license](https://github.com/facebookresearch/sam2/blob/2b90b9f5ceec907a1c18123530e92e794ad901a4/LICENSE).
