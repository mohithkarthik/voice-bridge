# VoiceBridge — Automated Video Dubbing System

Dubs any YouTube video (any language) into natural-sounding English, preserving original timing and energy.

## Pipeline

```
YouTube URL → [yt-dlp] → [faster-whisper] → [edge-tts] → [ffmpeg] → dubbed_video.mp4
               Download   Transcribe+Translate  TTS        Stretch+Mix
```

## Requirements

### System tools (must be on PATH)
- **ffmpeg** + **ffprobe**: [ffmpeg.org](https://ffmpeg.org/download.html)
  - Windows: `winget install ffmpeg` or `choco install ffmpeg`
- **yt-dlp**: `pip install yt-dlp`

### Python packages
```bash
pip install -r requirements.txt
```

## Usage

```bash
# Basic usage (prompts for URL if not provided)
python dub.py

# With URL argument
python dub.py --url "https://www.youtube.com/watch?v=..."

# Choose a different voice
python dub.py --url "..." --voice en-US-JennyNeural

# Use a smaller/faster model (less accurate)
python dub.py --url "..." --model medium

> CPU-only machine? Use `--model small` or `--model medium` — the default `large-v3-turbo` is slow without a GPU.

# Preserve background music (requires: pip install demucs)
python dub.py --url "..." --keep-bgm

# Custom output directory
python dub.py --url "..." --output-dir D:/my_dubs
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--url`, `-u` | (prompted) | YouTube URL |
| `--model`, `-m` | `large-v3-turbo` | Whisper model size |
| `--voice`, `-v` | `en-US-GuyNeural` | edge-tts voice |
| `--keep-bgm` | off | Preserve background music (needs `demucs`) |
| `--output-dir`, `-o` | `./output` | Output directory |

## Voice Options

```bash
edge-tts --list-voices   # see all available voices
```

Popular English voices:
- `en-US-GuyNeural` — natural US male (default)
- `en-US-JennyNeural` — natural US female
- `en-US-AndrewNeural` — expressive US male
- `en-US-AvaNeural` — expressive US female
- `en-GB-RyanNeural` — British male
- `en-GB-SoniaNeural` — British female

## Model Sizes

| Model | Speed | Accuracy | VRAM |
|---|---|---|---|
| `tiny` | fastest | lowest | ~1 GB |
| `base` | fast | low | ~1 GB |
| `small` | fast | ok | ~2 GB |
| `medium` | medium | good | ~5 GB |
| `large-v3-turbo` | **recommended** | **best balance** | ~6 GB |
| `large-v3` | slow | highest | ~10 GB |

## Output Structure

```
output/
└── {video_id}/
    ├── video.mp4              ← downloaded original
    ├── audio.wav              ← extracted audio for Whisper
    ├── segments.json          ← cached transcript (resume support)
    ├── segments/
    │   ├── seg_0000.mp3       ← raw TTS per segment
    │   ├── seg_0000_stretched.wav  ← time-stretched to fit window
    │   └── ...
    ├── dubbed_audio.wav       ← assembled full dubbed track
    └── dubbed_{title}.mp4    ← FINAL OUTPUT
```

## Resume Support

The script caches `segments.json` and individual TTS/stretch files. If interrupted, re-run the same command and it will skip already-completed steps automatically.

## Architecture Decisions

1. **faster-whisper over openai-whisper**: 4–8× faster, built-in `task="translate"` handles 99 languages → English natively, VAD filtering skips silence.

2. **edge-tts for TTS**: Free, no API key, Microsoft neural voices sound natural. Runs async with up to 10 concurrent requests.

3. **atempo for timing**: FFmpeg's `atempo` filter time-stretches audio without pitch change (no chipmunk effect). Each TTS segment is compressed/expanded to fit its original `[start, end]` window. Ratio capped at 0.4–3.0× to preserve naturalness.

4. **adelay + amix for assembly**: Each stretched segment is placed at its exact timestamp, then all are mixed into one full-length audio track.

5. **-c:v copy for remixing**: Video stream is never re-encoded — fast and lossless quality.

6. **Checkpoint/resume**: Every expensive step writes output files before moving on; re-runs skip completed steps.


## Web Frontend

Run the interactive web app:

```bash
pip install -r requirements.txt
python app.py
```

Then open the local Gradio URL in your browser.

### Frontend Features
- Upload a video file
- Paste a video URL
- Choose Whisper model size
- Choose a TTS voice
- Optional background music preservation
- Colorful gradient theme with a step tracker (Transcribe → Voice synth → Remix)
