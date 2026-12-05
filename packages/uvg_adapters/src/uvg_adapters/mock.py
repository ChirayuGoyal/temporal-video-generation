"""Deterministic mock adapter for CI / dry-run."""

from __future__ import annotations

import hashlib
from pathlib import Path

from uvg_adapters.base import GenerateRequest, GenerateResult, ModelAdapter
from uvg_core.continuity import create_placeholder_frame, frames_to_color_video


class MockAdapter(ModelAdapter):
    provider = "mock"

    def __init__(self, work_dir: str | Path | None = None) -> None:
        self.work_dir = Path(work_dir or Path.cwd() / ".uvg_mock")
        self.work_dir.mkdir(parents=True, exist_ok=True)

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        digest = hashlib.sha1(
            f"{request.prompt}|{request.mode}|{request.seed}|{request.image_path}".encode()
        ).hexdigest()[:10]
        out_dir = self.work_dir / digest
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = out_dir / "segment.mp4"

        # Color from hash for visual distinction across segments
        color_hex = digest[:6]
        label = out_dir / "label.png"
        create_placeholder_frame(
            label,
            text=f"{request.mode.upper()} {digest} | {request.prompt[:80]}",
            color=(
                int(color_hex[0:2], 16) % 180 + 30,
                int(color_hex[2:4], 16) % 180 + 30,
                int(color_hex[4:6], 16) % 180 + 30,
            ),
        )

        start_frame = request.image_path if request.mode == "i2v" and request.image_path else str(label)
        frames_to_color_video(
            video_path,
            duration_seconds=request.duration_seconds,
            fps=request.fps,
            label_frame=start_frame,
        )
        return GenerateResult(
            local_video_path=str(video_path),
            seed=request.seed,
            provider_request_id=f"mock-{digest}",
            raw={"mock": True, "digest": digest},
        )
