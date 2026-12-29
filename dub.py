#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Automated Video Dubbing System
-------------------------------
Takes a YouTube URL (any language) and produces an English-dubbed video.

Pipeline:
  1. Download  — yt-dlp downloads video + extracts audio WAV
  2. Transcribe — faster-whisper transcribes and translates to English
  3. Synthesize — edge-tts generates natural English speech per segment
  4. Stretch    — ffmpeg atempo fits each TTS clip to its original window
  5. Assemble   — ffmpeg adelay+amix places clips at exact timestamps
  6. Remix      — ffmpeg replaces audio track (no video re-encode)

Usage:
  python dub.py --url "https://www.youtube.com/watch?v=..."
  python dub.py --url "..." --model large-v3-turbo --voice en-US-GuyNeural
  python dub.py --url "..." --keep-bgm --output-dir ./my_output
"""

import argparse
import io
import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class Segment:
    """A single speech segment with start/end times and translated English text."""
    index: int
    start: float   # seconds
    end: float     # seconds
    text: str      # English translation

    @property
    def duration(self) -> float:
        return self.end - self.start


def normalize_segment_text(text: str) -> str:
    """Clean translated text and keep emotional cues readable for TTS."""
    if text is None:
        return ""

    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return ""

    lower = cleaned.lower()
    laughter_re = r"(?i)\b(?:hahaha+|haha|laughing|laughed|laugh|lol|giggle|snicker)\b"
    crying_re = r"(?i)\b(?:crying|cry|cried|sobbing|sob|tears|weep|weeping)\b"

    if lower.startswith(("haha", "laugh", "lol", "giggle", "snicker")):
        residual = re.sub(laughter_re, "", cleaned).strip()
        residual = re.sub(r"^[\W_]+|[\W_]+$", "", residual)
        if residual:
            return f"Laughing. {residual[0].upper()}{residual[1:]}"
        return "Laughing."

    if lower.startswith(("crying", "cry", "sob", "sobbing", "tears", "weep", "weeping")):
        residual = re.sub(crying_re, "", cleaned).strip()
        residual = re.sub(r"^[\W_]+|[\W_]+$", "", residual)
        if residual:
            return f"Crying. {residual[0].upper()}{residual[1:]}"
        return "Crying."

    return cleaned


def merge_close_segments(segments: List[Segment], gap_threshold: float = 0.75) -> List[Segment]:
    """Merge short gaps between adjacent translated segments to keep long videos joinable."""
    if not segments:
        return []

    merged: List[Segment] = []
    current = segments[0]

    for seg in segments[1:]:
        gap = seg.start - current.end
        if gap <= gap_threshold and current.text and seg.text:
            combined_text = f"{current.text.strip()} {normalize_segment_text(seg.text)}".strip()
            current = Segment(
                index=current.index,
                start=current.start,
                end=seg.end,
                text=combined_text,
            )
        else:
            merged.append(current)
            current = seg

    merged.append(current)
    return merged


def batch_segments(segments: List[Segment], batch_size: int = 5) -> List[List[Segment]]:
    """Split long segment lists into small batches for sequential processing."""
    batches: List[List[Segment]] = []
    for idx in range(0, len(segments), batch_size):
        batches.append(segments[idx:idx + batch_size])
    return batches


# ─────────────────────────────────────────────────────────────────────────────
# Terminal helpers
# ─────────────────────────────────────────────────────────────────────────────

# Force UTF-8 output on Windows to handle box-drawing chars and emoji
if sys.stdout.encoding and sys.stdout.encoding.lower() not in ("utf-8", "utf-8-sig"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")


class Colors:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    RED     = "\033[91m"
    DIM     = "\033[2m"
    MAGENTA = "\033[95m"


def banner():
    print(f"""
{Colors.CYAN}{Colors.BOLD}==========================================
   [*] Automated Video Dubbing System
        YouTube -> English Dub
==========================================={Colors.RESET}
""")


def step(n: int, total: int, label: str):
    """Print a progress step header (numbered, visually distinct)."""
    print(f"\n{Colors.CYAN}[{n}/{total}]{Colors.RESET} {Colors.BOLD}{label}{Colors.RESET}")


def ok(msg: str):
    print(f"  {Colors.GREEN}[OK]{Colors.RESET}  {msg}")


def info(msg: str):
    print(f"  {Colors.DIM}-->  {msg}{Colors.RESET}")


def warn(msg: str):
    print(f"  {Colors.YELLOW}[WARN]  {msg}{Colors.RESET}")


def err(msg: str):
    print(f"  {Colors.RED}[ERR]  {msg}{Colors.RESET}", file=sys.stderr)


def elapsed(start: float) -> str:
    secs = time.time() - start
    if secs < 60:
        return f"{secs:.1f}s"
    return f"{int(secs // 60)}m {int(secs % 60)}s"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Download
# ─────────────────────────────────────────────────────────────────────────────

def download_video(url: str, out_dir: Path) -> tuple:
    """
    Download video and extract audio WAV using yt-dlp.
    Returns (video_path, audio_path, video_title).
    """
    t = time.time()
    info(f"Fetching video info from: {url}")

    # First, get the video title/ID
    result = subprocess.run(
        ["yt-dlp", "--print", "%(id)s\n%(title)s", "--no-playlist", url],
        capture_output=True, text=True, check=True
    )
    lines = result.stdout.strip().splitlines()
    video_id = lines[0].strip()
    video_title = lines[1].strip() if len(lines) > 1 else video_id
    # Sanitize title for use as filename
    safe_title = "".join(c if c.isalnum() or c in " _-" else "_" for c in video_title)[:60].strip()

    vid_dir = out_dir / video_id
    vid_dir.mkdir(parents=True, exist_ok=True)

    video_path = vid_dir / "video.mp4"
    audio_path = vid_dir / "audio.wav"

    info(f"Title: {video_title}")
    info(f"Output directory: {vid_dir}")

    # Download best video+audio merged into mp4
    if not video_path.exists():
        info("Downloading video (this may take a while for long videos)...")
        subprocess.run(
            [
                "yt-dlp",
                "--no-playlist",
                "-f", "bestvideo[ext=mp4]+bestaudio[ext=m4a]/bestvideo+bestaudio/best",
                "--merge-output-format", "mp4",
                "-o", str(video_path),
                url,
            ],
            check=True,
        )
    else:
        info("Video already downloaded, skipping.")

    # Extract audio as WAV for Whisper (16kHz mono is ideal)
    if not audio_path.exists():
        info("Extracting audio for transcription...")
        subprocess.run(
            [
                "ffmpeg", "-y",
                "-i", str(video_path),
                "-vn",                   # no video
                "-acodec", "pcm_s16le",  # PCM WAV
                "-ar", "16000",          # 16 kHz — Whisper's preferred rate
                "-ac", "1",              # mono
                str(audio_path),
            ],
            check=True,
            capture_output=True,
        )
    else:
        info("Audio already extracted, skipping.")

    ok(f"Download complete ({elapsed(t)}) — \"{video_title}\"")
    return video_path, audio_path, safe_title


def extract_audio_from_video(video_path: Path, audio_path: Path) -> None:
    """Extract mono 16 kHz WAV audio from any local video file."""
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists():
        info("Audio already extracted, skipping.")
        return

    info("Extracting audio for transcription...")
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            str(audio_path),
        ],
        check=True,
        capture_output=True,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Transcribe + Translate
# ─────────────────────────────────────────────────────────────────────────────

def transcribe_and_translate(audio_path: Path, model_size: str) -> List[Segment]:
    """
    Use faster-whisper to transcribe and translate audio to English.
    Returns a list of Segment objects with timestamps.
    """
    t = time.time()
    info(f"Loading faster-whisper model: {model_size}")

    from faster_whisper import WhisperModel

    # Auto-detect CUDA; fall back to CPU with int8 quantization
    device = "cpu"
    compute_type = "int8"
    try:
        import torch
        if torch.cuda.is_available():
            device = "cuda"
            compute_type = "float16"
            info("GPU detected — using CUDA (float16) for fast inference")
        else:
            info("No GPU detected — using CPU (int8 quantization). This may be slow for long videos.")
    except ImportError:
        info("PyTorch not found — using CPU (int8 quantization).")

    model = WhisperModel(model_size, device=device, compute_type=compute_type)

    info("Transcribing and translating to English...")
    raw_segments, metadata = model.transcribe(
        str(audio_path),
        task="translate",      # translate any language → English
        beam_size=5,
        vad_filter=True,       # skip silent sections automatically
        vad_parameters=dict(min_silence_duration_ms=500),
        word_timestamps=False,
    )

    segments: List[Segment] = []
    detected_lang = metadata.language
    lang_prob = metadata.language_probability

    print(f"  {Colors.DIM}  Detected language: {Colors.BOLD}{detected_lang}{Colors.RESET}"
          f"{Colors.DIM} (confidence: {lang_prob:.0%}){Colors.RESET}")
    print(f"  {Colors.DIM}  Processing segments", end="", flush=True)

    for i, seg in enumerate(raw_segments):
        text = normalize_segment_text(seg.text)
        if not text:
            continue
        segments.append(Segment(index=i, start=seg.start, end=seg.end, text=text))
        if (i + 1) % 10 == 0:
            print(".", end="", flush=True)

    segments = merge_close_segments(segments, gap_threshold=0.75)
    for idx, seg in enumerate(segments):
        seg.index = idx

    print(f"  done{Colors.RESET}")

    ok(f"Transcription complete ({elapsed(t)}) — {len(segments)} segments, language: {detected_lang}")

    if not segments:
        raise RuntimeError("No speech segments found in audio. Is the video silent or audio missing?")

    return segments


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Synthesize (TTS)
# ─────────────────────────────────────────────────────────────────────────────

async def _synthesize_one(seg: Segment, voice: str, out_path: Path, retries: int = 5):
    """Generate TTS audio for a single segment with retry logic."""
    import edge_tts
    for attempt in range(retries):
        try:
            communicate = edge_tts.Communicate(seg.text, voice)
            await communicate.save(str(out_path))
            # Validate output is non-empty
            if out_path.exists() and out_path.stat().st_size > 1000:
                return
            warn(f"Segment {seg.index} TTS output too small, retrying ({attempt+1}/{retries})...")
        except Exception as e:
            if attempt == retries - 1:
                warn(f"Segment {seg.index} TTS failed after {retries} attempts: {e}")
                # Write silence placeholder
                _write_silence(out_path, seg.duration)
                return
            # Exponential backoff on failure (e.g. rate limit)
            delay = 2.0 ** attempt + 1.0
            warn(f"Segment {seg.index} TTS error ({e}). Retrying in {delay}s...")
            await asyncio.sleep(delay)



def _write_silence(out_path: Path, duration: float):
    """Generate a silent audio file as a fallback."""
    subprocess.run(
        [
            "ffmpeg", "-y",
            "-f", "lavfi",
            "-i", f"anullsrc=channel_layout=mono:sample_rate=22050",
            "-t", str(max(duration, 0.1)),
            str(out_path),
        ],
        capture_output=True,
    )


async def _tts_worker(queue: asyncio.Queue, voice: str, seg_dir: Path):
    """Worker task that pulls segments from a queue and generates TTS."""
    while True:
        seg = await queue.get()
        try:
            out_path = seg_dir / f"seg_{seg.index:04d}.mp3"
            await _synthesize_one(seg, voice, out_path)
            # Add a longer delay (3s) between requests to completely bypass rate limits
            await asyncio.sleep(3.0)
        finally:
            queue.task_done()

async def _synthesize_all_async(segments: List[Segment], voice: str, seg_dir: Path, batch_size: int = 5):
    """Process TTS synthesis in small sequential batches to avoid long-run overload."""
    for batch_index, batch in enumerate(batch_segments(segments, batch_size=batch_size), start=1):
        info(f"Processing TTS batch {batch_index} ({len(batch)} segments)...")
        queue = asyncio.Queue()

        for seg in batch:
            queue.put_nowait(seg)

        workers = []
        for _ in range(1):
            worker = asyncio.create_task(_tts_worker(queue, voice, seg_dir))
            workers.append(worker)

        await queue.join()

        for worker in workers:
            worker.cancel()

        await asyncio.sleep(1.0)


def synthesize_all(segments: List[Segment], voice: str, seg_dir: Path):
    """Synthesize English TTS for all segments in small batches."""
    t = time.time()
    info(f"Synthesizing {len(segments)} segments with voice: {voice}")

    missing = [s for s in segments if not (seg_dir / f"seg_{s.index:04d}.mp3").exists()]
    if missing:
        info(f"Generating TTS for {len(missing)} segments in batches...")
        asyncio.run(_synthesize_all_async(missing, voice, seg_dir, batch_size=5))
    else:
        info("All TTS segments already exist, skipping.")

    ok(f"Synthesis complete ({elapsed(t)})")


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Time-stretch each segment
# ─────────────────────────────────────────────────────────────────────────────

def get_audio_duration(path: Path) -> float:
    """Get duration of an audio file in seconds using ffprobe."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def build_atempo_chain(ratio: float) -> str:
    """
    Build an ffmpeg atempo filter chain.
    atempo is limited to [0.5, 2.0] per filter, so chain them for extreme ratios.
    ratio > 1.0 → speed up (TTS is longer than segment window → compress)
    ratio < 1.0 → slow down (TTS is shorter than segment window → expand)
    """
    filters = []
    r = ratio

    if r >= 1.0:
        # Speed up: chain atempo=2.0 as many times as needed
        while r > 2.0:
            filters.append("atempo=2.0")
            r /= 2.0
        filters.append(f"atempo={r:.6f}")
    else:
        # Slow down: chain atempo=0.5 as many times as needed
        while r < 0.5:
            filters.append("atempo=0.5")
            r /= 0.5
        filters.append(f"atempo={r:.6f}")

    return ",".join(filters)


def stretch_segment(tts_path: Path, target_duration: float, out_path: Path):
    """
    Stretch/compress TTS audio to fit target_duration using ffmpeg atempo.
    Preserves pitch (no chipmunk effect).
    """
    if out_path.exists():
        return  # already done

    tts_duration = get_audio_duration(tts_path)

    if tts_duration < 0.01:
        _write_silence(out_path, target_duration)
        return

    ratio = tts_duration / target_duration

    # Clamp ratio to avoid extreme distortion.
    # At extreme ratios, audio quality degrades badly; silence fill is better.
    ratio = max(0.4, min(ratio, 3.0))

    atempo = build_atempo_chain(ratio)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(tts_path),
            "-af", atempo,
            str(out_path),
        ],
        capture_output=True,
        check=True,
    )


def stretch_all(segments: List[Segment], seg_dir: Path):
    """Time-stretch all TTS segments to match their original durations."""
    t = time.time()
    info(f"Time-stretching {len(segments)} segments to match original timing...")

    total = len(segments)
    for i, seg in enumerate(segments):
        tts_path = seg_dir / f"seg_{seg.index:04d}.mp3"
        out_path = seg_dir / f"seg_{seg.index:04d}_stretched.wav"

        if out_path.exists():
            continue  # already done (resume support)

        if not tts_path.exists():
            warn(f"Missing TTS for segment {seg.index}, writing silence")
            _write_silence(out_path, seg.duration)
            continue

        stretch_segment(tts_path, seg.duration, out_path)

        # Print progress every 10%
        if (i + 1) % max(1, total // 10) == 0 or (i + 1) == total:
            pct = (i + 1) / total * 100
            print(f"  {Colors.DIM}  {i+1}/{total} ({pct:.0f}%){Colors.RESET}", flush=True)

    ok(f"Stretching complete ({elapsed(t)})")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Assemble full-length dubbed audio
# ─────────────────────────────────────────────────────────────────────────────

def get_video_duration(video_path: Path) -> float:
    """Get total video duration in seconds."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def assemble_audio(
    segments: List[Segment],
    seg_dir: Path,
    video_duration: float,
    dubbed_audio_path: Path,
):
    """
    Place each time-stretched segment at its exact timestamp using ffmpeg.
    Uses adelay to offset each clip, then amix to combine all into one track.
    """
    t = time.time()
    info(f"Assembling {len(segments)} audio segments into final dubbed track...")
    info(f"Total video duration: {video_duration:.1f}s")

    # Collect valid stretched segments
    valid_segments = []
    for seg in segments:
        stretched = seg_dir / f"seg_{seg.index:04d}_stretched.wav"
        if stretched.exists() and stretched.stat().st_size > 0:
            valid_segments.append(seg)

    if not valid_segments:
        raise RuntimeError("No valid audio segments to assemble!")

    info(f"Assembling {len(valid_segments)} valid segments...")

    # Build ffmpeg command dynamically
    cmd = ["ffmpeg", "-y"]

    # Input 0: silence base track (same duration as video)
    cmd += [
        "-f", "lavfi",
        "-i", f"anullsrc=channel_layout=stereo:sample_rate=44100",
    ]

    # Input 1..N: each stretched segment
    for seg in valid_segments:
        stretched = seg_dir / f"seg_{seg.index:04d}_stretched.wav"
        cmd += ["-i", str(stretched)]

    # Build filter_complex: adelay each segment, then amix everything
    filter_parts = []
    delay_labels = []
    for i, seg in enumerate(valid_segments):
        delay_ms = int(seg.start * 1000)
        label = f"[d{i}]"
        filter_parts.append(f"[{i+1}:a]adelay={delay_ms}|{delay_ms}[d{i}]")
        delay_labels.append(label)

    # amix all delayed segments + silence base
    all_inputs = "[0:a]" + "".join(delay_labels)
    n = len(valid_segments)
    filter_parts.append(
        f"{all_inputs}amix=inputs={n+1}:duration=first:dropout_transition=0:normalize=0[out]"
    )

    filter_complex = ";".join(filter_parts)

    cmd += [
        "-filter_complex", filter_complex,
        "-map", "[out]",
        "-t", str(video_duration),   # trim to exact video length
        "-acodec", "pcm_s16le",
        "-ar", "44100",
        str(dubbed_audio_path),
    ]

    subprocess.run(cmd, check=True, capture_output=True)
    ok(f"Assembly complete ({elapsed(t)})")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5b — Optional: separate background music (BGM)
# ─────────────────────────────────────────────────────────────────────────────

def extract_background(video_path: Path, seg_dir: Path) -> Optional[Path]:
    """
    Use demucs to separate vocals from background music.
    Returns path to background-only audio, or None if demucs not available.
    """
    try:
        import demucs.separate  # noqa: F401
    except ImportError:
        warn("demucs not installed — skipping background music preservation.")
        warn("Install with: pip install demucs")
        return None

    info("Separating background audio with demucs (this takes time)...")
    bgm_dir = seg_dir / "demucs_out"
    bgm_dir.mkdir(exist_ok=True)

    # Extract full audio first (stereo, 44.1kHz for demucs)
    orig_audio = seg_dir / "original_audio_stereo.wav"
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
            str(orig_audio),
        ],
        capture_output=True, check=True,
    )

    subprocess.run(
        [
            sys.executable, "-m", "demucs",
            "--two-stems=vocals",
            "-o", str(bgm_dir),
            str(orig_audio),
        ],
        check=True,
    )

    # demucs outputs to: bgm_dir/htdemucs/<stem_name>/no_vocals.wav
    for no_vocals in bgm_dir.rglob("no_vocals.wav"):
        ok(f"Background separated: {no_vocals}")
        return no_vocals

    warn("demucs did not produce expected output files.")
    return None


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Remix: replace audio in original video
# ─────────────────────────────────────────────────────────────────────────────

def remix_video(
    video_path: Path,
    dubbed_audio_path: Path,
    out_path: Path,
    bgm_path: Optional[Path] = None,
):
    """
    Replace video's audio track with the dubbed audio.
    -c:v copy means video is NOT re-encoded (fast, lossless quality).
    Optionally mix in background music at reduced volume.
    """
    t = time.time()
    info(f"Remixing video with dubbed audio...")

    if bgm_path and bgm_path.exists():
        info("Mixing background music at 25% volume under dubbed voice...")
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(dubbed_audio_path),
            "-i", str(bgm_path),
            "-filter_complex",
            "[1:a]volume=1.0[dub];[2:a]volume=1.0[bgm];[dub][bgm]amix=inputs=2:duration=first:normalize=0[out]",
            "-map", "0:v",
            "-map", "[out]",
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_path),
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", str(video_path),
            "-i", str(dubbed_audio_path),
            "-map", "0:v",
            "-map", "1:a",
            "-c:v", "copy",       # copy video stream, no re-encode
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            str(out_path),
        ]

    subprocess.run(cmd, check=True, capture_output=True)
    ok(f"Remix complete ({elapsed(t)})")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Automated Video Dubbing System — YouTube → English Dub",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python dub.py --url "https://www.youtube.com/watch?v=abc123"
  python dub.py --url "..." --model medium --voice en-US-JennyNeural
  python dub.py --url "..." --keep-bgm
  python dub.py --url "..." --output-dir D:/my_dubs

Available voices (selection):
  en-US-GuyNeural      (default) natural US male
  en-US-JennyNeural    natural US female
  en-US-AndrewNeural   expressive US male
  en-US-AvaNeural      expressive US female
  en-GB-RyanNeural     British male
  en-GB-SoniaNeural    British female
  Run 'edge-tts --list-voices' to see all available voices.
        """,
    )
    parser.add_argument(
        "--url", "-u",
        required=False,
        help="YouTube URL to dub (any language → English)",
    )
    parser.add_argument(
        "--model", "-m",
        default="large-v3-turbo",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3", "large-v3-turbo"],
        help="Whisper model size (default: large-v3-turbo — best accuracy/speed balance)",
    )
    parser.add_argument(
        "--voice-gender", "-g",
        choices=["male", "female"],
        default="male",
        help="Preferred TTS voice gender: male or female. If --voice is not set, a preset voice is used.",
    )
    parser.add_argument(
        "--voice", "-v",
        default=None,
        help="Exact edge-tts voice name. Examples: en-US-GuyNeural, en-US-JennyNeural, en-GB-RyanNeural, en-GB-SoniaNeural",
    )
    parser.add_argument(
        "--keep-bgm",
        action="store_true",
        help="Preserve original background music under dubbed voice (requires: pip install demucs)",
    )
    parser.add_argument(
        "--output-dir", "-o",
        default="./output",
        help="Directory to save outputs (default: ./output)",
    )
    return parser.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Dependency checks
# ─────────────────────────────────────────────────────────────────────────────

def check_dependencies(require_ytdlp: bool = True):
    """Verify required system tools and Python packages are available."""
    missing_tools = []
    required_tools = ["ffmpeg", "ffprobe"]
    if require_ytdlp:
        required_tools.append("yt-dlp")

    for tool in required_tools:
        find_cmd = "where" if sys.platform == "win32" else "which"
        result = subprocess.run([find_cmd, tool], capture_output=True)
        if result.returncode != 0:
            missing_tools.append(tool)

    if missing_tools:
        err(f"Missing required system tools: {', '.join(missing_tools)}")
        err("Install instructions:")
        if "ffmpeg" in missing_tools or "ffprobe" in missing_tools:
            err("  ffmpeg/ffprobe: https://ffmpeg.org/download.html  (must be on PATH)")
            err("  Windows: winget install ffmpeg  OR  choco install ffmpeg")
        if "yt-dlp" in missing_tools:
            err("  yt-dlp: pip install yt-dlp")
        sys.exit(1)

    # Check Python packages
    py_packages = {"faster_whisper": "faster-whisper", "edge_tts": "edge-tts"}
    missing_py = []
    for module, pip_name in py_packages.items():
        try:
            __import__(module)
        except ImportError:
            missing_py.append(pip_name)

    if missing_py:
        err(f"Missing Python packages: {', '.join(missing_py)}")
        err(f"Install with: pip install {' '.join(missing_py)}")
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers (resume interrupted runs)
# ─────────────────────────────────────────────────────────────────────────────

def save_segments(segments: List[Segment], path: Path):
    """Save segments to JSON for caching / resume support."""
    data = [{"index": s.index, "start": s.start, "end": s.end, "text": s.text}
            for s in segments]
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_segments(path: Path) -> List[Segment]:
    """Load segments from JSON cache."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return [Segment(index=d["index"], start=d["start"], end=d["end"], text=d["text"])
            for d in data]


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    banner()

    args = parse_args()

    # If no URL provided via flag, prompt the user interactively
    if not args.url:
        args.url = input(f"{Colors.CYAN}Enter YouTube URL:{Colors.RESET} ").strip()
        if not args.url:
            err("No URL provided. Exiting.")
            sys.exit(1)

    total_start = time.time()
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.voice is None:
        default_voice_by_gender = {
            "male": "en-US-GuyNeural",
            "female": "en-US-JennyNeural",
        }
        args.voice = default_voice_by_gender.get(args.voice_gender, "en-US-GuyNeural")

    print(f"{Colors.DIM}Checking dependencies...{Colors.RESET}")
    check_dependencies(require_ytdlp=True)
    ok("All dependencies found")

    TOTAL_STEPS = 6

    # ── Step 1: Download ──────────────────────────────────────────────────────
    step(1, TOTAL_STEPS, "Downloading video")
    video_path, audio_path, safe_title = download_video(args.url, out_dir)
    vid_dir = video_path.parent
    seg_dir = vid_dir / "segments"
    seg_dir.mkdir(exist_ok=True)

    # ── Step 2: Transcribe + Translate ────────────────────────────────────────
    step(2, TOTAL_STEPS, "Transcribing and translating to English")
    segments_json = vid_dir / "segments.json"
    if segments_json.exists():
        info("Loading cached transcription from segments.json")
        segments = load_segments(segments_json)
        ok(f"Loaded {len(segments)} cached segments")
    else:
        segments = transcribe_and_translate(audio_path, args.model)
        save_segments(segments, segments_json)
        info(f"Saved transcript to: {segments_json}")

    # Print a preview of the first 3 segments
    print(f"\n  {Colors.MAGENTA}Translation preview:{Colors.RESET}")
    for seg in segments[:3]:
        print(f"  {Colors.DIM}  [{seg.start:.1f}s → {seg.end:.1f}s]{Colors.RESET} {seg.text[:80]}")
    if len(segments) > 3:
        print(f"  {Colors.DIM}  ... and {len(segments) - 3} more segments{Colors.RESET}")

    # ── Step 3: Synthesize TTS ────────────────────────────────────────────────
    step(3, TOTAL_STEPS, f"Synthesizing English speech ({args.voice})")
    synthesize_all(segments, args.voice, seg_dir)

    # ── Step 4: Time-stretch ──────────────────────────────────────────────────
    step(4, TOTAL_STEPS, "Time-stretching segments to match original timing")
    stretch_all(segments, seg_dir)

    # ── Step 5: Assemble audio ────────────────────────────────────────────────
    step(5, TOTAL_STEPS, "Assembling dubbed audio track")
    dubbed_audio_path = vid_dir / "dubbed_audio.wav"
    video_duration = get_video_duration(video_path)
    info(f"Video duration: {video_duration:.1f}s ({video_duration/60:.1f} min)")

    bgm_path = None
    if args.keep_bgm:
        info("Extracting background music (--keep-bgm enabled)...")
        bgm_path = extract_background(video_path, seg_dir)

    assemble_audio(
        segments=segments,
        seg_dir=seg_dir,
        video_duration=video_duration,
        dubbed_audio_path=dubbed_audio_path,
    )

    # ── Step 6: Remix video ───────────────────────────────────────────────────
    step(6, TOTAL_STEPS, "Remixing video with dubbed audio")
    out_filename = f"dubbed_{safe_title}.mp4"
    final_output = vid_dir / out_filename
    remix_video(video_path, dubbed_audio_path, final_output, bgm_path=bgm_path)

    # ── Done ──────────────────────────────────────────────────────────────────
    total_time = elapsed(total_start)
    print(f"""
{Colors.GREEN}{Colors.BOLD}==========================================
   [DONE] Dubbing Complete!
==========================================={Colors.RESET}

  {Colors.BOLD}Total time:{Colors.RESET}   {total_time}
  {Colors.BOLD}Segments:{Colors.RESET}     {len(segments)}
  {Colors.BOLD}Voice:{Colors.RESET}        {args.voice}
  {Colors.BOLD}Model:{Colors.RESET}        {args.model}
  {Colors.BOLD}Output:{Colors.RESET}       {final_output}
""")


if __name__ == "__main__":
    main()
