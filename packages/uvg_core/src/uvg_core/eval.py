"""Segment quality evaluation (filesystem + optional Qwen VL reasoning)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from uvg_core.config import EvaluationConfig
from uvg_core.ir import GenerationSegment, SegmentArtifact


@dataclass
class EvalResult:
    passed: bool
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _probe_duration(path: Path) -> float | None:
    import subprocess

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(path),
        ],
        capture_output=True,
        text=True,
    )
    if probe.returncode != 0:
        return None
    try:
        return float(probe.stdout.strip())
    except ValueError:
        return None


def evaluate_segment(
    segment: GenerationSegment,
    artifact: SegmentArtifact,
    *,
    local_video_path: str | Path | None = None,
    config: EvaluationConfig | None = None,
) -> EvalResult:
    cfg = config or EvaluationConfig()
    if not cfg.enabled:
        return EvalResult(passed=True, metrics={"skipped": True})

    reasons: list[str] = []
    metrics: dict[str, Any] = {}

    if not artifact.video_uri:
        reasons.append("missing video_uri")

    path = Path(local_video_path) if local_video_path else None
    if cfg.check_file_exists and path is not None:
        if not path.exists() or path.stat().st_size < 100:
            reasons.append("video file missing or too small")
        else:
            metrics["bytes"] = path.stat().st_size
            dur = _probe_duration(path)
            if dur is not None:
                metrics["duration"] = dur
                min_dur = segment.duration_seconds * cfg.check_min_duration_ratio
                if dur < min_dur:
                    reasons.append(f"duration {dur:.2f}s < min {min_dur:.2f}s")

    return EvalResult(passed=len(reasons) == 0, reasons=reasons, metrics=metrics)


async def evaluate_segment_async(
    segment: GenerationSegment,
    artifact: SegmentArtifact,
    *,
    local_video_path: str | Path | None = None,
    last_frame_path: str | Path | None = None,
    prior_frame_path: str | Path | None = None,
    config: EvaluationConfig | None = None,
) -> EvalResult:
    cfg = config or EvaluationConfig()
    base = evaluate_segment(segment, artifact, local_video_path=local_video_path, config=cfg)
    if not base.passed or not cfg.use_qwen_vl:
        return base

    try:
        from uvg_adapters.llm import reason_segment_with_qwen_vl

        verdict = await reason_segment_with_qwen_vl(
            prompt=segment.prompt,
            video_path=local_video_path,
            last_frame_path=last_frame_path,
            prior_frame_path=prior_frame_path,
        )
        base.metrics["qwen_vl"] = verdict
        if verdict.get("skipped"):
            return base
        if not verdict.get("passed", True):
            base.passed = False
            base.reasons.extend(verdict.get("reasons") or ["qwen_vl_rejected"])
    except Exception as exc:  # noqa: BLE001
        base.metrics["qwen_vl_error"] = str(exc)
    return base
