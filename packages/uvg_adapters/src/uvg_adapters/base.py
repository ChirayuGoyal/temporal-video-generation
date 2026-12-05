"""Adapter protocol and shared request/result types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class GenerateRequest:
    prompt: str
    mode: str  # t2v | i2v
    model_id: str
    endpoint: str
    duration_seconds: float
    fps: int
    num_frames: int | None = None
    image_path: str | None = None
    image_url: str | None = None
    negative_prompt: str | None = None
    seed: int | None = None
    resolution: str = "720p"
    aspect_ratio: str = "16:9"
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class GenerateResult:
    local_video_path: str
    seed: int | None = None
    provider_request_id: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)


class ModelAdapter(ABC):
    provider: str

    @abstractmethod
    async def generate(self, request: GenerateRequest) -> GenerateResult:
        raise NotImplementedError
