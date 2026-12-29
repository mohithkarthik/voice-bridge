#!/usr/bin/env python3
"""
Web frontend for the Automated Video Dubbing System.

Supports:
- uploading a local video file
- pasting a video URL (YouTube or another yt-dlp supported source)

The app reuses the dubbing pipeline from dub.py.
"""

from __future__ import annotations

import shutil
import subprocess
import time
import uuid
from pathlib import Path

import gradio as gr

from dub import (
    assemble_audio,
    check_dependencies,
    download_video,
    elapsed,
    extract_background,
    get_video_duration,
    info,
    load_segments,
    remix_video,
    save_segments,
    stretch_all,
    synthesize_all,
    transcribe_and_translate,
)

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = ROOT_DIR / "output"

THEME = gr.themes.Soft(
    primary_hue=gr.themes.colors.violet,
    secondary_hue=gr.themes.colors.orange,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],
).set(
    button_primary_background_fill="linear-gradient(90deg, #7F77DD, #D85A30)",
    button_primary_background_fill_hover="linear-gradient(90deg, #6a61c9, #c14e28)",
    button_primary_text_color="#ffffff",
    block_radius="16px",
    block_shadow="0 2px 10px rgba(0,0,0,0.06)",
)

CUSTOM_CSS = """
.gradio-container {
    background: linear-gradient(160deg, #EEEDFE 0%, #FAECE7 55%, #E1F5EE 100%) !important;
}
#header-banner {
    background: linear-gradient(90deg, #534AB7, #D85A30);
    border-radius: 16px;
    padding: 24px 28px;
    color: white;
    margin-bottom: 18px;
}
#header-banner h1 {
    color: white !important;
    margin: 0 0 4px 0 !important;
}
#header-banner p {
    color: rgba(255,255,255,0.9) !important;
    margin: 0 !important;
}
#url-panel, #upload-panel {
    border-radius: 14px !important;
    padding: 12px !important;
}
#url-panel { background: #E1F5EE !important; }
#upload-panel { background: #FAECE7 !important; }
#step-strip {
    display: flex;
    gap: 10px;
    margin: 4px 0 12px 0;
}
#step-strip .step {
    flex: 1;
    text-align: center;
    border-radius: 10px;
    padding: 8px 4px;
    font-size: 13px;
    font-weight: 600;
    color: white;
}
.step-1 { background: #378ADD; }
.step-2 { background: #EF9F27; }
.step-3 { background: #639922; }
"""


def sanitize_filename(name: str, max_len: int = 60) -> str:
    stem = Path(name).stem if name else "uploaded_video"
    safe = "".join(c if c.isalnum() or c in " _-" else "_" for c in stem).strip()
    safe = safe[:max_len].strip("._ ")
    return safe or "uploaded_video"


def extract_audio_from_video(video_path: Path, audio_path: Path) -> None:
    audio_path.parent.mkdir(parents=True, exist_ok=True)
    if audio_path.exists():
        return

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


def prepare_uploaded_video(uploaded_path: str, output_dir: Path) -> tuple[Path, Path, str, Path]:
    source_path = Path(uploaded_path)
    video_id = f"upload_{uuid.uuid4().hex[:10]}"
    vid_dir = output_dir / video_id
    vid_dir.mkdir(parents=True, exist_ok=True)

    safe_title = sanitize_filename(source_path.name)
    target_video = vid_dir / f"source{source_path.suffix or '.mp4'}"
    shutil.copy2(source_path, target_video)

    audio_path = vid_dir / "audio.wav"
    extract_audio_from_video(target_video, audio_path)

    return target_video, audio_path, safe_title, vid_dir


def process_video(
    url: str,
    uploaded_video: str,
    model: str,
    voice: str,
    keep_bgm: bool,
    output_dir: str,
) -> tuple[str, str]:
    start = time.time()
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    url = (url or "").strip()

    if not url and not uploaded_video:
        raise gr.Error("Please upload a video file or paste a video URL.")

    # Only require yt-dlp when the user is using a URL.
    check_dependencies(require_ytdlp=bool(url))

    if uploaded_video:
        # Cast defensively in case Gradio ever passes a non-str filepath
        # object (e.g. a NamedString / TemporaryFile-like wrapper).
        uploaded_video = str(uploaded_video)

        video_path, audio_path, safe_title, vid_dir = prepare_uploaded_video(
            uploaded_video,
            output_path,
        )
        source_label = f"uploaded file: {Path(uploaded_video).name}"
    else:
        video_path, audio_path, safe_title = download_video(url, output_path)
        vid_dir = video_path.parent
        source_label = url

    seg_dir = vid_dir / "segments"
    seg_dir.mkdir(exist_ok=True)

    segments_json = vid_dir / "segments.json"
    logs: list[str] = []
    logs.append(f"Source: {source_label}")
    logs.append(f"Working folder: {vid_dir}")

    if segments_json.exists():
        logs.append("Loading cached transcription from segments.json")
        segments = load_segments(segments_json)
        logs.append(f"Loaded {len(segments)} cached segments")
    else:
        logs.append("Transcribing and translating to English...")
        segments = transcribe_and_translate(audio_path, model)
        save_segments(segments, segments_json)
        logs.append(f"Saved transcript to {segments_json}")

    if not segments:
        raise gr.Error("No speech segments were found in this video.")

    logs.append(f"Segments: {len(segments)}")
    logs.append(f"Voice: {voice}")
    logs.append(f"Model: {model}")

    synthesize_all(segments, voice, seg_dir)
    stretch_all(segments, seg_dir)

    dubbed_audio_path = vid_dir / "dubbed_audio.wav"
    video_duration = get_video_duration(video_path)

    bgm_path = None
    if keep_bgm:
        bgm_path = extract_background(video_path, seg_dir)
        logs.append("Background music extraction enabled.")

    assemble_audio(
        segments=segments,
        seg_dir=seg_dir,
        video_duration=video_duration,
        dubbed_audio_path=dubbed_audio_path,
    )

    final_output = vid_dir / f"dubbed_{safe_title}.mp4"
    remix_video(video_path, dubbed_audio_path, final_output, bgm_path=bgm_path)

    logs.append(f"Done in {elapsed(start)}")
    logs.append(f"Output: {final_output}")

    return str(final_output), "\n".join(logs)


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Video Dubbing Studio", theme=THEME, css=CUSTOM_CSS) as demo:
        gr.HTML(
            """
            <div id="header-banner">
                <h1>🎬 Dubverse Studio</h1>
                <p>Any video, any language — dubbed into natural-sounding English.</p>
            </div>
            """
        )

        with gr.Row():
            with gr.Column(elem_id="url-panel"):
                gr.Markdown("**🔗 Paste a video URL**")
                url_input = gr.Textbox(
                    label="Video URL",
                    placeholder="https://youtube.com/watch?v=...",
                    show_label=False,
                )
            with gr.Column(elem_id="upload-panel"):
                gr.Markdown("**📤 Or upload a file**")
                upload_input = gr.File(
                    label="Upload Video",
                    file_types=[".mp4", ".mov", ".avi", ".mkv", ".webm"],
                    type="filepath",
                )

        gr.HTML(
            """
            <div id="step-strip">
                <div class="step step-1">1 · Transcribe</div>
                <div class="step step-2">2 · Voice synth</div>
                <div class="step step-3">3 · Remix</div>
            </div>
            """
        )

        with gr.Row():
            model_input = gr.Dropdown(
                choices=["tiny", "base", "small", "medium", "large-v3-turbo", "large-v3"],
                value="large-v3-turbo",
                label="Whisper Model",
            )
            voice_input = gr.Dropdown(
                choices=[
                    "en-US-GuyNeural",
                    "en-US-JennyNeural",
                    "en-US-AndrewNeural",
                    "en-US-AvaNeural",
                    "en-GB-RyanNeural",
                    "en-GB-SoniaNeural",
                ],
                value="en-US-GuyNeural",
                label="Voice",
            )

        with gr.Row():
            keep_bgm_input = gr.Checkbox(label="🎵 Preserve background music", value=False)
            output_dir_input = gr.Textbox(label="Output Folder", value=str(DEFAULT_OUTPUT_DIR))

        run_btn = gr.Button("▶ Convert Video", variant="primary", size="lg")
        output_video = gr.Video(label="Dubbed Video")
        status_box = gr.Textbox(label="Status", lines=12)

        run_btn.click(
            fn=process_video,
            inputs=[url_input, upload_input, model_input, voice_input, keep_bgm_input, output_dir_input],
            outputs=[output_video, status_box],
        )

    return demo


if __name__ == "__main__":
    app = build_app()
    app.launch(server_name="0.0.0.0", server_port=7860)
