"""Replicate adapter (secondary backend)."""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

from uvg_adapters.base import GenerateRequest, GenerateResult, ModelAdapter


class ReplicateAdapter(ModelAdapter):
    provider = "replicate"

    def __init__(self, api_token: str | None = None) -> None:
        from uvg_core.settings import get_settings

        self.api_token = api_token or get_settings().replicate_api_token
        if not self.api_token:
            raise RuntimeError("replicate_api_token is required in config.json for ReplicateAdapter")

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        # Minimal REST client to avoid hard dependency on replicate SDK versioning
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
            "Prefer": "wait",
        }
        input_payload: dict[str, Any] = {"prompt": request.prompt}
        if request.negative_prompt:
            input_payload["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            input_payload["seed"] = request.seed
        if request.mode == "i2v" and (request.image_url or request.image_path):
            # Replicate typically accepts URI; local path upload not implemented in stub
            if request.image_url:
                input_payload["image"] = request.image_url
            else:
                raise NotImplementedError(
                    "ReplicateAdapter currently requires image_url for i2v (upload via Fal or public URI)"
                )

        body = {"input": input_payload}
        model = request.endpoint  # e.g. owner/name or owner/name:version
        async with httpx.AsyncClient(timeout=600.0) as client:
            if ":" in model:
                owner_name, version = model.rsplit(":", 1)
                # predictions API with version
                resp = await client.post(
                    "https://api.replicate.com/v1/predictions",
                    headers=headers,
                    json={"version": version, "input": input_payload},
                )
            else:
                resp = await client.post(
                    f"https://api.replicate.com/v1/models/{model}/predictions",
                    headers=headers,
                    json=body,
                )
            resp.raise_for_status()
            prediction = resp.json()

            # Poll if not completed
            get_url = prediction.get("urls", {}).get("get") or f"https://api.replicate.com/v1/predictions/{prediction['id']}"
            while prediction.get("status") not in ("succeeded", "failed", "canceled"):
                await asyncio.sleep(2.0)
                r = await client.get(get_url, headers=headers)
                r.raise_for_status()
                prediction = r.json()

            if prediction.get("status") != "succeeded":
                raise RuntimeError(f"Replicate prediction failed: {prediction}")

            output = prediction.get("output")
            video_url = self._extract_url(output)
            if not video_url:
                raise RuntimeError(f"No video URL in Replicate output: {output}")

            local = await self._download(client, video_url)
            return GenerateResult(
                local_video_path=local,
                seed=request.seed,
                provider_request_id=prediction.get("id"),
                raw=prediction,
            )

    def _extract_url(self, output: Any) -> str | None:
        if isinstance(output, str) and output.startswith("http"):
            return output
        if isinstance(output, list) and output:
            first = output[0]
            if isinstance(first, str):
                return first
        if isinstance(output, dict):
            return output.get("url") or output.get("video")
        return None

    async def _download(self, client: httpx.AsyncClient, url: str) -> str:
        resp = await client.get(url, follow_redirects=True)
        resp.raise_for_status()
        fd, path = tempfile.mkstemp(prefix="uvg_replicate_", suffix=".mp4")
        os.close(fd)
        Path(path).write_bytes(resp.content)
        return path
