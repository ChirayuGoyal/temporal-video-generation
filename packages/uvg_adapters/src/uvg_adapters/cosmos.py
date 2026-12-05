"""NVIDIA Cosmos 3 Super adapter (NIM POST /v1/infer)."""

from __future__ import annotations

import base64
import os
import tempfile
from pathlib import Path
from typing import Any

import httpx

from uvg_adapters.base import GenerateRequest, GenerateResult, ModelAdapter


class CosmosAdapter(ModelAdapter):
    """Calls Cosmos3-Generator NIM. Mode is inferred: image present => I2V else T2V."""

    provider = "cosmos"

    def __init__(self, base_url: str | None = None, api_key: str | None = None) -> None:
        from uvg_core.settings import get_settings

        settings = get_settings()
        self.base_url = (base_url or settings.cosmos_base_url or "http://localhost:8001").rstrip("/")
        self.api_key = api_key if api_key is not None else settings.cosmos_api_key

    async def generate(self, request: GenerateRequest) -> GenerateResult:
        endpoint = request.endpoint if request.endpoint.startswith("http") else f"{self.base_url}{request.endpoint}"
        if not endpoint.endswith("/infer") and "/v1/" not in endpoint:
            endpoint = f"{self.base_url}/v1/infer"

        payload: dict[str, Any] = {
            "prompt": request.prompt,
        }
        if request.negative_prompt:
            payload["negative_prompt"] = request.negative_prompt
        if request.seed is not None:
            payload["seed"] = request.seed

        # I2V: attach image as data URI
        if request.mode == "i2v" and (request.image_path or request.image_url):
            payload["image"] = await self._image_payload(request)

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        async with httpx.AsyncClient(timeout=900.0) as client:
            resp = await client.post(endpoint, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()

        b64 = data.get("b64_video") or data.get("video_b64")
        if not b64:
            raise RuntimeError(f"Cosmos response missing b64_video: keys={list(data.keys())}")

        fd, path = tempfile.mkstemp(prefix="uvg_cosmos_", suffix=".mp4")
        os.close(fd)
        Path(path).write_bytes(base64.b64decode(b64))
        return GenerateResult(
            local_video_path=path,
            seed=request.seed,
            provider_request_id=data.get("request_id") or data.get("id"),
            raw={"keys": list(data.keys())},
        )

    async def _image_payload(self, request: GenerateRequest) -> str:
        if request.image_url and (
            request.image_url.startswith("http") or request.image_url.startswith("data:")
        ):
            if request.image_url.startswith("data:"):
                return request.image_url
            # Fetch and convert to data URI for NIM
            async with httpx.AsyncClient(timeout=60.0) as client:
                r = await client.get(request.image_url)
                r.raise_for_status()
                mime = r.headers.get("content-type", "image/png").split(";")[0]
                return f"data:{mime};base64,{base64.b64encode(r.content).decode('ascii')}"

        path = Path(request.image_path or "")
        if not path.exists():
            raise FileNotFoundError(f"I2V image not found: {request.image_path}")
        mime = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"
