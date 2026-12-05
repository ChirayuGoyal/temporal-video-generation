"""API request/response schemas."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class CreateVideoRequest(BaseModel):
    prompt: str = Field(min_length=1)
    duration_seconds: float = Field(gt=0, le=3600)
    fps: int = Field(default=24, ge=1, le=60)
    aspect_ratio: str = "16:9"
    style: str | None = None
    strategy: str = "agentic"
    model_id: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    callback_url: str | None = None
    max_cost_usd: float | None = None
    dry_run: bool | None = None  # None = use config.json dry_run


class CreateVideoResponse(BaseModel):
    job_id: str
    status: str


class SegmentView(BaseModel):
    segment_id: str
    status: str
    attempt: int = 0
    artifact_uri: str | None = None
    last_frame_uri: str | None = None
    error: str | None = None
    metrics: dict[str, Any] = Field(default_factory=dict)


class JobView(BaseModel):
    job_id: str
    status: str
    prompt: str | None = None
    duration_seconds: float | None = None
    progress: dict[str, Any] = Field(default_factory=dict)
    segments: list[SegmentView] = Field(default_factory=list)
    final_video_uri: str | None = None
    error: str | None = None
    dry_run: bool = False
    budget: dict[str, Any] | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ArtifactsView(BaseModel):
    job_id: str
    final_video_uri: str | None = None
    final_video_presigned: str | None = None
    segments: list[dict[str, Any]] = Field(default_factory=list)


class RepairRequest(BaseModel):
    reason: str | None = None


class ModelInfo(BaseModel):
    id: str
    provider: str
    modes: list[str]
    max_duration: float
    fps: int
    max_frames: int
    cost_per_call: float
    notes: str | None = None
