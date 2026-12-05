"""Assemble segment clips into a final video."""

from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

from uvg_core.config import AssemblyConfig
from uvg_core.ir import AssemblyResult


def _run(cmd: list[str]) -> None:
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")


def stitch_hard_cut(paths: list[Path], output: Path, cfg: AssemblyConfig) -> Path:
    with tempfile.TemporaryDirectory() as td:
        lst = Path(td) / "list.txt"
        lines = []
        for p in paths:
            # ffmpeg concat demuxer requires escaped quotes
            escaped = str(p.resolve()).replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        lst.write_text("\n".join(lines), encoding="utf-8")
        _run(
            [
                "ffmpeg",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(lst),
                "-c:v",
                cfg.output_codec,
                "-pix_fmt",
                cfg.output_pix_fmt,
                str(output),
            ]
        )
    return output


def stitch_crossfade(paths: list[Path], output: Path, cfg: AssemblyConfig, fps: int = 24) -> Path:
    if len(paths) == 1:
        _run(["ffmpeg", "-y", "-i", str(paths[0]), "-c:v", cfg.output_codec, "-pix_fmt", cfg.output_pix_fmt, str(output)])
        return output
    if len(paths) == 0:
        raise ValueError("No clips to assemble")

    # For MVP: trim overlap-ish head of subsequent clips then hard-concat,
    # then optional short xfade between pairs when only a few clips.
    overlap_s = cfg.crossfade_frames / float(fps)
    if len(paths) > 8:
        # Many clips: prefer concat after trimming heads
        trimmed: list[Path] = []
        with tempfile.TemporaryDirectory() as td:
            for i, p in enumerate(paths):
                out_p = Path(td) / f"t{i}.mp4"
                if i == 0:
                    _run(["ffmpeg", "-y", "-i", str(p), "-c", "copy", str(out_p)])
                else:
                    _run(
                        [
                            "ffmpeg",
                            "-y",
                            "-ss",
                            f"{overlap_s:.3f}",
                            "-i",
                            str(p),
                            "-c:v",
                            cfg.output_codec,
                            "-pix_fmt",
                            cfg.output_pix_fmt,
                            str(out_p),
                        ]
                    )
                trimmed.append(out_p)
            # copy trimmed out of temp before leaving context — write to staging
            staging = output.parent / f".staging_{output.name}"
            stitch_hard_cut(trimmed, staging, cfg)
            staging.replace(output)
        return output

    # Pairwise xfade for small N
    with tempfile.TemporaryDirectory() as td:
        current = paths[0]
        for i, nxt in enumerate(paths[1:], start=1):
            out_p = Path(td) / f"xf_{i}.mp4"
            # Probe duration of current
            probe = subprocess.run(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-show_entries",
                    "format=duration",
                    "-of",
                    "default=noprint_wrappers=1:nokey=1",
                    str(current),
                ],
                capture_output=True,
                text=True,
            )
            dur = float(probe.stdout.strip()) if probe.returncode == 0 else 5.0
            offset = max(0.0, dur - overlap_s)
            filter_complex = (
                f"[0:v][1:v]xfade=transition=fade:duration={overlap_s:.3f}:offset={offset:.3f}[v]"
            )
            _run(
                [
                    "ffmpeg",
                    "-y",
                    "-i",
                    str(current),
                    "-i",
                    str(nxt),
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[v]",
                    "-c:v",
                    cfg.output_codec,
                    "-pix_fmt",
                    cfg.output_pix_fmt,
                    str(out_p),
                ]
            )
            current = out_p
        _run(["ffmpeg", "-y", "-i", str(current), "-c:v", cfg.output_codec, "-pix_fmt", cfg.output_pix_fmt, str(output)])
    return output


def assemble_clips(
    clip_paths: list[str | Path],
    output_path: str | Path,
    *,
    config: AssemblyConfig | None = None,
    fps: int = 24,
    method: str | None = None,
) -> AssemblyResult:
    cfg = config or AssemblyConfig()
    method = method or cfg.method
    paths = [Path(p) for p in clip_paths]
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing clip: {p}")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    if method == "hard_cut":
        stitch_hard_cut(paths, output, cfg)
    else:
        stitch_crossfade(paths, output, cfg, fps=fps)

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(output),
        ],
        capture_output=True,
        text=True,
    )
    duration = float(probe.stdout.strip()) if probe.returncode == 0 and probe.stdout.strip() else 0.0
    return AssemblyResult(
        final_video_uri=str(output),
        duration_seconds=duration,
        segment_count=len(paths),
        method=method,
    )
