"""Thin HTTP client for the UVG API."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import httpx


class UVGClient:
    def __init__(self, base_url: str = "http://localhost:8000", timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def _client(self) -> httpx.Client:
        return httpx.Client(base_url=self.base_url, timeout=self.timeout)

    def generate(
        self,
        prompt: str,
        duration: float = 10.0,
        *,
        fps: int = 24,
        model_id: str | None = None,
        style: str | None = None,
        strategy: str = "fixed",
        dry_run: bool | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        payload = {
            "prompt": prompt,
            "duration_seconds": duration,
            "fps": fps,
            "model_id": model_id,
            "style": style,
            "strategy": strategy,
            **kwargs,
        }
        if dry_run is not None:
            payload["dry_run"] = dry_run
        with self._client() as client:
            r = client.post("/v1/videos", json=payload)
            r.raise_for_status()
            return r.json()

    def get(self, job_id: str) -> dict[str, Any]:
        with self._client() as client:
            r = client.get(f"/v1/videos/{job_id}")
            r.raise_for_status()
            return r.json()

    def artifacts(self, job_id: str) -> dict[str, Any]:
        with self._client() as client:
            r = client.get(f"/v1/videos/{job_id}/artifacts")
            r.raise_for_status()
            return r.json()

    def wait(
        self,
        job_id: str,
        *,
        poll_interval: float = 2.0,
        timeout: float = 3600.0,
        terminal: tuple[str, ...] = ("completed", "failed", "cancelled"),
    ) -> dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = self.get(job_id)
            if job.get("status") in terminal:
                return job
            time.sleep(poll_interval)
        raise TimeoutError(f"Job {job_id} did not finish within {timeout}s")

    def cancel(self, job_id: str) -> dict[str, Any]:
        with self._client() as client:
            r = client.post(f"/v1/videos/{job_id}/cancel")
            r.raise_for_status()
            return r.json()

    def repair(self, job_id: str, segment_id: str, reason: str | None = None) -> dict[str, Any]:
        with self._client() as client:
            r = client.post(
                f"/v1/videos/{job_id}/segments/{segment_id}/repair",
                json={"reason": reason},
            )
            r.raise_for_status()
            return r.json()

    def download(self, job_id: str, dest: str | Path) -> Path:
        arts = self.artifacts(job_id)
        url = arts.get("final_video_presigned") or arts.get("final_video_uri")
        if not url:
            raise RuntimeError(f"No final video for job {job_id}")
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with httpx.Client(timeout=120.0, follow_redirects=True) as client:
            r = client.get(url)
            r.raise_for_status()
            dest.write_bytes(r.content)
        return dest

    def list_models(self) -> list[dict[str, Any]]:
        with self._client() as client:
            r = client.get("/v1/models")
            r.raise_for_status()
            return r.json()


def generate_video(prompt: str, duration: float = 10.0, **kwargs: Any) -> dict[str, Any]:
    """Convenience helper matching the report's SDK sketch."""
    client = UVGClient(base_url=kwargs.pop("base_url", "http://localhost:8000"))
    job = client.generate(prompt, duration, **kwargs)
    return client.wait(job["job_id"])
