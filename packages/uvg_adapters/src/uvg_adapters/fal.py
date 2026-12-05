"""Fal.ai adapter for Wan2.1 / CogVideoX."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

from uvg_adapters.base import GenerateRequest, GenerateResult, ModelAdapter


class FalAdapter(ModelAdapter):
    provider = "fal"

    def __init__(self, api_key: str | None = None) -> None:
        from uvg_core.settings import get_settings

        self.api_key = api_key or get_settings().fal_key
        if not self.api_key:
            raise RuntimeError("fal_key is required in config.json for FalAdapter")

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        try:
            import fal_client
        except ImportError as exc:
            raise RuntimeError("fal-client is not installed") from exc

        os.environ.setdefault("FAL_KEY", self.api_key)
        arguments = self._build_args(request)

        # Upload local image if needed
        if request.mode == "i2v" and request.image_path and not request.image_url:
            arguments["image_url"] = await asyncio.to_thread(
                fal_client.upload_file, request.image_path
            )
        elif request.image_url:
            arguments["image_url"] = request.image_url

        handler = await asyncio.to_thread(
            fal_client.submit, request.endpoint, arguments=arguments
        )
        result: dict[str, Any] = await asyncio.to_thread(handler.get)

        video_url = self._extract_video_url(result)
        if not video_url:
            raise RuntimeError(f"Fal response missing video URL: {result}")

        local = await self._download(video_url)
        return GenerateResult(
            local_video_path=local,
            seed=request.seed,
            provider_request_id=getattr(handler, "request_id", None),
            raw=result if isinstance(result, dict) else {"result": result},
        )

    def _build_args(self, request: GenerateRequest) -> dict[str, Any]:
        args: dict[str, Any] = {
            "prompt": request.prompt,
        }
        if request.negative_prompt:
            args["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            args["seed"] = request.seed
        if request.num_frames:
            args["num_frames"] = request.num_frames
        if "wan" in request.endpoint:
            args["frames_per_second"] = request.fps
            args["resolution"] = request.resolution
            args["aspect_ratio"] = request.aspect_ratio
        args.update(request.extra)
        return args

    def _extract_video_url(self, result: Any) -> str | None:
        if not isinstance(result, dict):
            return None
        video = result.get("video")
        if isinstance(video, dict) and video.get("url"):
            return video["url"]
        if isinstance(video, str):
            return video
        if result.get("url"):
            return result["url"]
        return None

    async def _download(self, url: str) -> str:
        suffix = Path(urlparse_path(url)).suffix or ".mp4"
        fd, path = tempfile.mkstemp(prefix="uvg_fal_", suffix=suffix)
        os.close(fd)
        async with httpx.AsyncClient(timeout=120.0, follow_redirects=True) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            Path(path).write_bytes(resp.content)
        return path


def urlparse_path(url: str) -> str:
    from urllib.parse import urlparse

    return urlparse(url).path
