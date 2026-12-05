"""Local filesystem job index (MVP — no Postgres)."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from uvg_core.ir import VideoIntent
from uvg_core.settings import get_settings


def _jobs_dir() -> Path:
    settings = get_settings()
    root = Path(getattr(settings, "data_dir", None) or os.getenv("UVG_DATA_DIR", "data"))
    path = root / "jobs"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _job_path(job_id: str) -> Path:
    return _jobs_dir() / f"{job_id}.json"


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _read(job_id: str) -> dict[str, Any] | None:
    path = _job_path(job_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write(job_id: str, data: dict[str, Any]) -> None:
    path = _job_path(job_id)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, default=str, indent=2), encoding="utf-8")
    tmp.replace(path)


async def init_db() -> None:
    _jobs_dir()


async def upsert_job(job_id: str, payload: dict[str, Any], intent: VideoIntent) -> None:
    now = _utcnow().isoformat()
    existing = _read(job_id) or {}
    data = {
        **existing,
        "job_id": job_id,
        "status": payload.get("status", existing.get("status", "queued")),
        "intent": intent.model_dump(mode="json"),
        "ir": payload.get("ir", existing.get("ir")),
        "progress": payload.get("progress", existing.get("progress") or {}),
        "artifacts": payload.get("artifacts", existing.get("artifacts") or []),
        "final_video_uri": payload.get("final_video_uri", existing.get("final_video_uri")),
        "error": payload.get("error", existing.get("error")),
        "dry_run": payload.get("dry_run", existing.get("dry_run", True)),
        "created_at": existing.get("created_at", now),
        "updated_at": now,
    }
    _write(job_id, data)


async def patch_job(job_id: str, patch: dict[str, Any]) -> None:
    now = _utcnow().isoformat()
    existing = _read(job_id) or {
        "job_id": job_id,
        "status": "queued",
        "intent": {},
        "progress": {},
        "artifacts": [],
        "created_at": now,
    }
    for key in ("status", "error", "final_video_uri", "ir", "progress", "artifacts", "dry_run"):
        if key in patch:
            existing[key] = patch[key]
    existing["updated_at"] = now
    _write(job_id, existing)


async def get_job(job_id: str) -> dict[str, Any] | None:
    return _read(job_id)


async def create_job_row(job_id: str, intent: VideoIntent, dry_run: bool) -> None:
    await upsert_job(
        job_id,
        {
            "status": "queued",
            "dry_run": dry_run,
            "progress": {"segments_total": 0, "segments_done": 0, "percent": 0.0},
            "artifacts": [],
        },
        intent,
    )


async def list_jobs(limit: int = 50) -> list[dict[str, Any]]:
    jobs = []
    for path in sorted(_jobs_dir().glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            jobs.append(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            continue
        if len(jobs) >= limit:
            break
    return jobs
