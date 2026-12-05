"""Continuity anchors: last-frame extraction and state notes."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from uvg_core.ir import ContinuityAnchor, GenerationSegment


def extract_last_frame(video_path: str | Path, output_path: str | Path) -> Path:
    """Extract the last frame of a video using ffmpeg."""
    video_path = Path(video_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Seek near end then grab one frame
    cmd = [
        "ffmpeg",
        "-y",
        "-sseof",
        "-0.1",
        "-i",
        str(video_path),
        "-frames:v",
        "1",
        "-q:v",
        "2",
        str(output_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not output_path.exists():
        # Fallback: use select=eq(n\\,0) style mid-seek via duration probe
        cmd2 = [
            "ffmpeg",
            "-y",
            "-i",
            str(video_path),
            "-vf",
            "select=eq(n\\,0)",
            "-vframes",
            "1",
            str(output_path),
        ]
        # Actually get last frame via reverse is expensive; use ffprobe duration
        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
        )
        if probe.returncode == 0 and probe.stdout.strip():
            try:
                dur = float(probe.stdout.strip())
                seek = max(0.0, dur - 0.05)
                cmd2 = [
                    "ffmpeg",
                    "-y",
                    "-ss",
                    f"{seek:.3f}",
                    "-i",
                    str(video_path),
                    "-frames:v",
                    "1",
                    "-q:v",
                    "2",
                    str(output_path),
                ]
            except ValueError:
                pass
        result2 = subprocess.run(cmd2, capture_output=True, text=True)
        if result2.returncode != 0 or not output_path.exists():
            raise RuntimeError(
                f"Failed to extract last frame from {video_path}: {result.stderr or result2.stderr}"
            )
    return output_path


def build_state_notes(segment: GenerationSegment, previous: ContinuityAnchor | None = None) -> str:
    """Lightweight state card for the next segment (StateAgent-lite)."""
    parts = [
        f"Continue seamlessly from segment {segment.index}.",
        f"Prior prompt context: {segment.prompt[:240]}",
        "Maintain identical characters, wardrobe, lighting, camera language, and environment.",
    ]
    if previous and previous.state_notes:
        parts.append(f"Inherited state: {previous.state_notes}")
    return " ".join(parts)


def make_anchor(
    segment: GenerationSegment,
    *,
    frame_uri: str | None,
    seed: int | None = None,
    previous: ContinuityAnchor | None = None,
) -> ContinuityAnchor:
    return ContinuityAnchor(
        segment_id=segment.id,
        frame_uri=frame_uri,
        state_notes=build_state_notes(segment, previous),
        seed=seed if seed is not None else segment.seed,
    )


def create_placeholder_frame(
    path: str | Path,
    *,
    text: str,
    width: int = 1280,
    height: int = 720,
    color: tuple[int, int, int] = (24, 32, 48),
) -> Path:
    """Create a labeled placeholder image (used by mock adapter)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (width, height), color)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None
    draw.rectangle([(40, 40), (width - 40, height - 40)], outline=(220, 220, 220), width=3)
    draw.text((60, height // 2 - 10), text[:120], fill=(240, 240, 240), font=font)
    img.save(path, format="PNG")
    return path


def frames_to_color_video(
    output_path: str | Path,
    *,
    duration_seconds: float,
    fps: int,
    color: str = "c=0x1E293B",
    label_frame: str | Path | None = None,
) -> Path:
    """Synthesize a short video (mock / tests) optionally starting from a still."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frames = max(1, int(duration_seconds * fps))

    if label_frame and Path(label_frame).exists():
        cmd = [
            "ffmpeg",
            "-y",
            "-loop",
            "1",
            "-i",
            str(label_frame),
            "-c:v",
            "libx264",
            "-t",
            f"{duration_seconds:.3f}",
            "-pix_fmt",
            "yuv420p",
            "-r",
            str(fps),
            str(output_path),
        ]
    else:
        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color={color}:s=1280x720:d={duration_seconds:.3f}:r={fps}",
            "-frames:v",
            str(frames),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0 or not output_path.exists():
        raise RuntimeError(f"ffmpeg failed to create video: {result.stderr}")
    return output_path


def with_temp_dir() -> tempfile.TemporaryDirectory[str]:
    return tempfile.TemporaryDirectory(prefix="uvg_")
