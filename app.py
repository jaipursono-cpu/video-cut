"""Convert any video to 1080x1920 (9:16): crop, blur or black bars, optional subtitles."""
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import lru_cache
from pathlib import Path

import gradio as gr

# Packaged .exe: use the ffmpeg.exe and ffprobe.exe bundled inside it
if getattr(sys, "frozen", False):
    os.environ["PATH"] = sys._MEIPASS + os.pathsep + os.environ["PATH"]

W, H = 1080, 1920
BLUR, BLACK = "Blurred Background", "Solid Black Bars"
CROP = "Crop to Fill (cuts the edges)"
LANGUAGES = ["Auto-detect", "Hindi", "English", "Hinglish (Roman script)"]
# A font that has both Latin and Devanagari glyphs on each OS
FONT = {"Windows": "Nirmala UI", "Darwin": "Arial Unicode MS"}.get(
    platform.system(), "Noto Sans Devanagari")


def probe(path: str) -> dict:
    """Return displayed width/height, duration and whether there is audio."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path],
        capture_output=True, text=True, encoding="utf-8", errors="replace")
    if out.returncode != 0:
        raise gr.Error("This file could not be read as a video.")
    data = json.loads(out.stdout)
    video = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    if video is None:
        raise gr.Error("No video stream found in this file.")

    w, h = float(video["width"]), float(video["height"])
    num, _, den = video.get("sample_aspect_ratio", "1:1").partition(":")
    if num.isdigit() and den.isdigit() and int(num) and int(den):
        w *= int(num) / int(den)  # non-square pixels

    rotation = video.get("tags", {}).get("rotate", 0)
    for side in video.get("side_data_list", []):
        rotation = side.get("rotation", rotation)
    if abs(int(float(rotation))) % 180 == 90:  # phone videos
        w, h = h, w

    return {
        "w": w, "h": h,
        "duration": float(data["format"].get("duration", 0) or 0),
        "audio": any(s["codec_type"] == "audio" for s in data["streams"]),
    }


@lru_cache(maxsize=1)
def load_model(size: str):
    from faster_whisper import WhisperModel
    return WhisperModel(size, device="cpu", compute_type="int8")


def transcribe(path, size, language, duration, progress):
    """Return a list of (start, end, text) subtitle cues."""
    progress(0.02, desc="Loading Whisper model (first run downloads it)...")
    model = load_model(size)

    options = {"word_timestamps": True, "vad_filter": True,
               "condition_on_previous_text": False}
    if language == "Hindi":
        options["language"] = "hi"
    elif language == "English":
        options["language"] = "en"
    elif language.startswith("Hinglish"):
        # Whisper has no Hinglish mode: this prompt nudges it to Roman script
        options["language"] = "en"
        options["initial_prompt"] = (
            "Haan dosto, aaj hum baat karenge ki yeh kaise kaam karta hai. "
            "Toh chaliye shuru karte hain, it's very simple.")
    else:
        options["multilingual"] = True  # re-detect language through the video

    segments, _ = model.transcribe(path, **options)

    cues, words = [], []

    def flush():
        if words:
            text = "".join(w.word for w in words).strip()
            cues.append((words[0].start, words[-1].end, text))
            words.clear()

    for segment in segments:  # generator: transcription happens here
        for word in segment.words or []:
            if words and (
                len("".join(w.word for w in words) + word.word) > 42
                or word.end - words[0].start > 3.5
                or word.start - words[-1].end > 0.8
            ):
                flush()
            words.append(word)
        flush()
        if duration:
            progress(0.05 + 0.45 * min(segment.end / duration, 1), desc="Transcribing...")
    return cues


def ass_time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def write_ass(cues, info, path: Path, cropped=False):
    """Place text just below the video if there is room, else in the lower third."""
    fg_height = H if cropped else min(H, W * info["h"] / info["w"])
    fg_bottom = (H + fg_height) / 2
    if H - fg_bottom >= 420:  # room below, clear of social-app buttons
        alignment, margin_v = 8, int(fg_bottom) + 40  # top-anchored
    else:
        alignment, margin_v = 2, 340  # bottom-anchored safe area

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{FONT},64,&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,{alignment},80,80,{margin_v},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    lines = []
    for start, end, text in cues:
        # Braces and backslashes are ASS control characters
        text = text.replace("\\", "/").replace("{", "(").replace("}", ")").replace("\n", " ")
        lines.append(
            f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{text}")
    path.write_text(header + "\n".join(lines) + "\n", encoding="utf-8-sig")


def build_filter(background: str, subtitles: bool) -> str:
    # Fit INSIDE 1080x1920: nothing is ever cropped from the foreground
    fit = (f"scale=trunc(iw*sar):ih,setsar=1,"
           f"scale={W}:{H}:force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1")
    if background == CROP:  # fill the whole frame, trim equally from both sides
        graph = (f"[0:v:0]scale=trunc(iw*sar):ih,setsar=1,"
                 f"scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},setsar=1")
    elif background == BLUR:
        graph = (
            "[0:v:0]split=2[a][b];"
            # Blur at quarter resolution: much faster, same look
            "[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,"
            f"gblur=sigma=12,eq=brightness=-0.08,scale={W}:{H},setsar=1[bg];"
            f"[b]{fit}[fg];"
            "[bg][fg]overlay=(W-w)/2:(H-h)/2")
    else:
        graph = f"[0:v:0]{fit},pad={W}:{H}:(ow-iw)/2:(oh-ih)/2:black"
    if subtitles:
        graph += ",ass=subs.ass"  # relative path avoids Windows escaping bugs
    return graph + ",format=yuv420p[v]"


def run_ffmpeg(source, output, graph, workdir, duration, progress, start_at):
    command = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostats",
        "-progress", "pipe:1", "-i", source,
        "-filter_complex", graph, "-map", "[v]", "-map", "0:a:0?",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", str(output),
    ]
    log = workdir / "ffmpeg.log"
    with log.open("w", encoding="utf-8") as errors:
        process = subprocess.Popen(
            command, cwd=workdir, stdout=subprocess.PIPE, stderr=errors,
            text=True, encoding="utf-8", errors="replace")
        try:
            for line in process.stdout:
                key, _, value = line.strip().partition("=")
                if key == "out_time_us" and value.isdigit() and duration:
                    done = min(int(value) / 1e6 / duration, 1)
                    progress(start_at + (0.99 - start_at) * done, desc="Rendering video...")
            process.wait()
        finally:
            if process.poll() is None:  # cancelled by the user
                process.kill()
    if process.returncode != 0:
        raise gr.Error("FFmpeg failed: " + log.read_text(encoding="utf-8", errors="replace")[-600:])


def convert(video, background, subtitles, model_size, language, progress=gr.Progress()):
    if not video:
        raise gr.Error("Please upload a video first.")
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise gr.Error("FFmpeg not found. Install it and add it to PATH, then restart.")

    source = str(Path(video).resolve())
    info = probe(source)
    workdir = Path(tempfile.mkdtemp(prefix="vertical_"))
    status, burn = "Done.", False

    if subtitles:
        if not info["audio"]:
            status = "Done. No audio track, so no subtitles were added."
        else:
            try:
                cues = transcribe(source, model_size, language, info["duration"], progress)
            except Exception as exc:
                raise gr.Error(f"Transcription failed: {exc}")
            if cues:
                write_ass(cues, info, workdir / "subs.ass", background == CROP)
                burn = True
                status = f"Done. {len(cues)} subtitle lines added."
            else:
                status = "Done. No speech detected, so no subtitles were added."

    output = workdir / f"{Path(source).stem}_9x16.mp4"
    run_ffmpeg(source, output, build_filter(background, burn), workdir,
               info["duration"], progress, 0.5 if burn else 0.0)
    progress(1.0, desc="Finished")
    return str(output), str(output), status


with gr.Blocks(title="9:16 Video Converter") as demo:
    gr.Markdown("# 📱 9:16 Video Converter\nRuns on your computer.")
    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Upload video", sources=["upload"])
            background = gr.Dropdown([CROP, BLUR, BLACK], value=CROP, label="Video style")
            subtitles = gr.Checkbox(label="Generate & Burn Subtitles", value=False)
            model_size = gr.Dropdown(["tiny", "base", "small"], value="small",
                                     label="Whisper model (small is best for Hindi)")
            language = gr.Dropdown(LANGUAGES, value=LANGUAGES[0], label="Spoken language / style")
            button = gr.Button("Convert Video", variant="primary")
        with gr.Column():
            video_out = gr.Video(label="Preview (9:16)", height=640)
            file_out = gr.File(label="Download MP4")
            status_out = gr.Textbox(label="Status", interactive=False)

    button.click(convert,
                 [video_in, background, subtitles, model_size, language],
                 [video_out, file_out, status_out],
                 concurrency_limit=1)

if __name__ == "__main__":
    demo.queue().launch(inbrowser=True)
