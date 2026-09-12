"""OpenAI-compatible clients for Nemotron Omni (planner) and Qwen VL (reasoner)."""

from __future__ import annotations

import base64
import json
import re
from pathlib import Path
from typing import Any

import httpx

from uvg_core.settings import get_settings


class OpenAICompatibleClient:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 180.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
            resp.raise_for_status()
            data = resp.json()
        return data["choices"][0]["message"]["content"]


def nemotron_client() -> OpenAICompatibleClient:
    s = get_settings()
    return OpenAICompatibleClient(s.nemotron_base_url, s.nemotron_api_key, s.nemotron_model)


def qwen_vl_client() -> OpenAICompatibleClient:
    s = get_settings()
    return OpenAICompatibleClient(s.qwen_vl_base_url, s.qwen_vl_api_key, s.qwen_vl_model, timeout=300.0)


def _file_data_uri(path: str | Path, mime: str) -> str:
    raw = Path(path).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


async def plan_shots_with_nemotron(
    prompt: str,
    duration_seconds: float,
    *,
    style: str | None = None,
) -> list[dict[str, Any]] | None:
    """Return [{title, start, end, prompt}] or None on failure."""
    system = (
        "You are a cinematic temporal planner for AI video generation. "
        "Split the user request into contiguous shots that sum to the target duration. "
        "Each shot should be 3-8 seconds when possible. "
        "Respond with ONLY valid JSON: "
        '{"shots":[{"title":"...","start_seconds":0,"end_seconds":5,"prompt":"..."}]}'
    )
    user = (
        f"Target duration: {duration_seconds}s\n"
        f"Style: {style or 'cinematic'}\n"
        f"Request: {prompt}\n"
        "Keep character/scene continuity across shots."
    )
    try:
        client = nemotron_client()
        text = await client.chat(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return None
        data = json.loads(match.group(0))
        shots = data.get("shots")
        if not isinstance(shots, list) or not shots:
            return None
        return shots
    except Exception:
        return None


async def reason_segment_with_qwen_vl(
    *,
    prompt: str,
    video_path: str | Path | None = None,
    last_frame_path: str | Path | None = None,
    prior_frame_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return {passed: bool, score: float, reasons: list[str]}."""
    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "You are a video continuity judge. Given the intended prompt and frame(s), "
                "decide if the segment is acceptable for a multi-segment film pipeline. "
                "Check: prompt adherence, identity consistency, no teleportation, usable quality. "
                'Reply ONLY JSON: {"passed": true/false, "score": 0-1, "reasons": ["..."]}'
            ),
        },
        {"type": "text", "text": f"Intended prompt: {prompt}"},
    ]
    if prior_frame_path and Path(prior_frame_path).exists():
        content.append({"type": "text", "text": "Previous segment end frame:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _file_data_uri(prior_frame_path, "image/png")},
            }
        )
    if last_frame_path and Path(last_frame_path).exists():
        content.append({"type": "text", "text": "Current segment end frame:"})
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": _file_data_uri(last_frame_path, "image/png")},
            }
        )
    # Prefer frames over full video for MVP bandwidth; video optional if path given as image sequence later
    if video_path and Path(video_path).exists() and not last_frame_path:
        content.append({"type": "text", "text": f"(Video on disk: {video_path} — using frame checks only in MVP.)"})

    try:
        client = qwen_vl_client()
        text = await client.chat([{"role": "user", "content": content}], max_tokens=512)
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            return {"passed": True, "score": 0.5, "reasons": ["qwen_vl_unparseable"], "raw": text[:500]}
        data = json.loads(match.group(0))
        return {
            "passed": bool(data.get("passed", True)),
            "score": float(data.get("score", 0.5)),
            "reasons": list(data.get("reasons") or []),
        }
    except Exception as exc:  # noqa: BLE001
        # Soft-fail: do not block pipeline if reasoner is down
        return {"passed": True, "score": 0.0, "reasons": [f"qwen_vl_unavailable:{exc}"], "skipped": True}
