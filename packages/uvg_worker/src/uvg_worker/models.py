"""Serializable workflow state models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class VideoJobRequest:
    prompt: str
    duration_seconds: float
    fps: int = 24
    aspect_ratio: str = "16:9"
    style: str | None = None
    strategy: str = "agentic"
    model_id: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    callback_url: str | None = None
    max_cost_usd: float | None = None
    dry_run: bool = False


@dataclass
class SegmentState:
    segment_id: str
    status: str
    attempt: int = 0
    artifact_uri: str | None = None
    last_frame_uri: str | None = None
    error: str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class WorkflowStatus:
    job_id: str
    status: str
    segments_total: int = 0
    segments_done: int = 0
    segments_failed: int = 0
    current_segment_id: str | None = None
    final_video_uri: str | None = None
    error: str | None = None
    segments: list[SegmentState] = field(default_factory=list)
    ir_json: str | None = None


@dataclass
class RepairSignal:
    segment_id: str
    reason: str | None = None
