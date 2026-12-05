"""Universal Video Intermediate Representation (IR)."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid4().hex[:12]}"


class JobStatus(str, Enum):
    QUEUED = "queued"
    PLANNING = "planning"
    GENERATING = "generating"
    ASSEMBLING = "assembling"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SegmentStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    PASSED = "passed"
    FAILED = "failed"
    REPAIRING = "repairing"
    SKIPPED = "skipped"


class VideoIntent(BaseModel):
    prompt: str
    duration_seconds: float = Field(gt=0, le=3600)
    fps: int = Field(default=24, ge=1, le=60)
    aspect_ratio: str = "16:9"
    style: str | None = None
    strategy: str = "agentic"  # agentic | adaptive | fixed
    model_id: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    callback_url: str | None = None
    max_cost_usd: float | None = None


class ContinuityAnchor(BaseModel):
    segment_id: str
    frame_uri: str | None = None
    state_notes: str | None = None
    seed: int | None = None
    latent_uri: str | None = None
    camera_state: dict[str, Any] | None = None
    audio_state: dict[str, Any] | None = None
    world_state_version: int | None = None


class GenerationSegment(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("seg"))
    scene_id: str
    shot_id: str
    index: int
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    prompt: str
    negative_prompt: str | None = None
    depends_on: list[str] = Field(default_factory=list)
    mode: str = "t2v"  # t2v | i2v
    model_id: str
    status: SegmentStatus = SegmentStatus.PENDING
    attempt: int = 0
    overlap_frames: int = 0
    anchor_in: ContinuityAnchor | None = None
    anchor_out: ContinuityAnchor | None = None
    artifact_uri: str | None = None
    error: str | None = None
    seed: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Shot(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("shot"))
    scene_id: str
    index: int
    start_seconds: float
    end_seconds: float
    prompt: str
    cinematic: dict[str, Any] = Field(default_factory=dict)
    segments: list[GenerationSegment] = Field(default_factory=list)


class Scene(BaseModel):
    id: str = Field(default_factory=lambda: _new_id("scene"))
    index: int
    title: str
    start_seconds: float
    end_seconds: float
    prompt: str
    parallel_group: str | None = None
    location: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    shots: list[Shot] = Field(default_factory=list)


class GenerationBudget(BaseModel):
    base_segments: int
    overlap_inflation: int
    estimated_calls: int
    estimated_cost_usd: float
    estimated_time_seconds: float
    model_id: str
    model_max_duration: float
    within_budget: bool = True
    warnings: list[str] = Field(default_factory=list)


class SegmentArtifact(BaseModel):
    segment_id: str
    video_uri: str
    last_frame_uri: str | None = None
    duration_seconds: float | None = None
    attempt: int = 1
    metrics: dict[str, Any] = Field(default_factory=dict)


class AssemblyResult(BaseModel):
    final_video_uri: str
    duration_seconds: float
    segment_count: int
    method: str


class VideoIR(BaseModel):
    version: str = "1.0"
    job_id: str
    intent: VideoIntent
    scenes: list[Scene] = Field(default_factory=list)
    budget: GenerationBudget | None = None
    world_state: dict[str, Any] = Field(default_factory=dict)
    storyboard: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=_utcnow)
    metadata: dict[str, Any] = Field(default_factory=dict)

    def all_segments(self) -> list[GenerationSegment]:
        segs: list[GenerationSegment] = []
        for scene in self.scenes:
            for shot in scene.shots:
                segs.extend(shot.segments)
        return segs

    def segment_map(self) -> dict[str, GenerationSegment]:
        return {s.id: s for s in self.all_segments()}

    def ready_segments(self, completed_ids: set[str]) -> list[GenerationSegment]:
        ready: list[GenerationSegment] = []
        for seg in self.all_segments():
            if seg.status not in (SegmentStatus.PENDING, SegmentStatus.FAILED):
                continue
            if all(dep in completed_ids for dep in seg.depends_on):
                ready.append(seg)
        return ready


class JobProgress(BaseModel):
    segments_total: int = 0
    segments_done: int = 0
    segments_failed: int = 0
    current_segment_id: str | None = None
    percent: float = 0.0


class JobRecord(BaseModel):
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    intent: VideoIntent
    ir: VideoIR | None = None
    progress: JobProgress = Field(default_factory=JobProgress)
    artifacts: list[SegmentArtifact] = Field(default_factory=list)
    final_video_uri: str | None = None
    error: str | None = None
    created_at: datetime = Field(default_factory=_utcnow)
    updated_at: datetime = Field(default_factory=_utcnow)
    dry_run: bool = False
