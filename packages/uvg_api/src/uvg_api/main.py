"""FastAPI main application."""

from __future__ import annotations

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from temporalio.client import Client
from temporalio.exceptions import WorkflowAlreadyStartedError

from uvg_api.schemas import (
    ArtifactsView,
    CreateVideoRequest,
    CreateVideoResponse,
    JobView,
    ModelInfo,
    RepairRequest,
    SegmentView,
)
from uvg_core.config import load_models_config
from uvg_core.ir import VideoIntent
from uvg_core.settings import get_settings
from uvg_core.storage import ArtifactStore
from uvg_worker.db import create_job_row, get_job, init_db
from uvg_worker.models import VideoJobRequest
from uvg_worker.workflows import GenerateVideoWorkflow

logger = logging.getLogger("uvg_api")

_temporal: Client | None = None


async def get_temporal() -> Client:
    global _temporal
    if _temporal is None:
        settings = get_settings()
        _temporal = await Client.connect(settings.temporal_host, namespace=settings.temporal_namespace)
    return _temporal


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    try:
        await init_db()
    except Exception as exc:  # noqa: BLE001
        logger.warning("DB init failed: %s", exc)
    try:
        await get_temporal()
    except Exception as exc:  # noqa: BLE001
        logger.warning("Temporal connect failed at startup: %s", exc)
    Path(os.getenv("UVG_JOB_MIRROR_DIR", ".uvg_jobs")).mkdir(parents=True, exist_ok=True)
    yield


app = FastAPI(
    title="Universal Video Generation API",
    version="0.1.0",
    description="Model-agnostic long-horizon video generation with JobID-backed Temporal workflows",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _new_job_id() -> str:
    return f"vid_{uuid4().hex[:16]}"


def _mirror_path(job_id: str) -> Path:
    return Path(os.getenv("UVG_JOB_MIRROR_DIR", ".uvg_jobs")) / f"{job_id}.json"


def _read_mirror(job_id: str) -> dict[str, Any] | None:
    path = _mirror_path(job_id)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/v1/models", response_model=list[ModelInfo])
async def list_models() -> list[ModelInfo]:
    settings = get_settings()
    cfg = load_models_config(settings.models_config)
    return [
        ModelInfo(
            id=m.id,
            provider=m.provider,
            modes=m.modes,
            max_duration=m.max_duration,
            fps=m.fps,
            max_frames=m.max_frames,
            cost_per_call=m.cost_per_call,
            notes=m.notes,
        )
        for m in cfg.models.values()
    ]


@app.post("/v1/videos", response_model=CreateVideoResponse)
async def create_video(body: CreateVideoRequest) -> CreateVideoResponse:
    settings = get_settings()
    dry_run = settings.dry_run if body.dry_run is None else body.dry_run
    job_id = _new_job_id()

    intent = VideoIntent(
        prompt=body.prompt,
        duration_seconds=body.duration_seconds,
        fps=body.fps,
        aspect_ratio=body.aspect_ratio,
        style=body.style,
        strategy=body.strategy,
        model_id=body.model_id or ("mock" if dry_run else settings.default_model),
        negative_prompt=body.negative_prompt,
        seed=body.seed,
        callback_url=body.callback_url,
        max_cost_usd=body.max_cost_usd,
    )

    try:
        await create_job_row(job_id, intent, dry_run)
    except Exception as exc:  # noqa: BLE001
        logger.warning("create_job_row failed: %s", exc)
        _mirror_path(job_id).write_text(
            json.dumps(
                {
                    "job_id": job_id,
                    "status": "queued",
                    "intent": intent.model_dump(mode="json"),
                    "dry_run": dry_run,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    request = VideoJobRequest(
        prompt=body.prompt,
        duration_seconds=body.duration_seconds,
        fps=body.fps,
        aspect_ratio=body.aspect_ratio,
        style=body.style,
        strategy=body.strategy,
        model_id=intent.model_id,
        negative_prompt=body.negative_prompt,
        seed=body.seed,
        callback_url=body.callback_url,
        max_cost_usd=body.max_cost_usd,
        dry_run=dry_run,
    )

    try:
        client = await get_temporal()
        await client.start_workflow(
            GenerateVideoWorkflow.run,
            args=[job_id, request],
            id=job_id,
            task_queue=settings.task_queue,
        )
    except WorkflowAlreadyStartedError:
        raise HTTPException(status_code=409, detail="Job already exists") from None
    except Exception as exc:  # noqa: BLE001
        logger.exception("Failed to start workflow")
        raise HTTPException(status_code=503, detail=f"Temporal unavailable: {exc}") from exc

    return CreateVideoResponse(job_id=job_id, status="queued")


@app.get("/v1/videos/{job_id}", response_model=JobView)
async def get_video(job_id: str) -> JobView:
    settings = get_settings()
    # Prefer live Temporal query
    try:
        client = await get_temporal()
        handle = client.get_workflow_handle(job_id)
        status = await handle.query(GenerateVideoWorkflow.get_status)
        db = await get_job(job_id)
        intent = (db or {}).get("intent") or _read_mirror(job_id) or {}
        if isinstance(intent, dict) and "intent" in intent:
            intent = intent.get("intent") or intent
        return JobView(
            job_id=job_id,
            status=status.status,
            prompt=intent.get("prompt") if isinstance(intent, dict) else None,
            duration_seconds=intent.get("duration_seconds") if isinstance(intent, dict) else None,
            progress={
                "segments_total": status.segments_total,
                "segments_done": status.segments_done,
                "segments_failed": status.segments_failed,
                "current_segment_id": status.current_segment_id,
                "percent": (
                    round(100.0 * status.segments_done / status.segments_total, 1)
                    if status.segments_total
                    else 0.0
                ),
            },
            segments=[
                SegmentView(
                    segment_id=s.segment_id,
                    status=s.status,
                    attempt=s.attempt,
                    artifact_uri=s.artifact_uri,
                    last_frame_uri=s.last_frame_uri,
                    error=s.error,
                    metrics=s.metrics,
                )
                for s in status.segments
            ],
            final_video_uri=status.final_video_uri,
            error=status.error,
            dry_run=bool((db or {}).get("dry_run", settings.dry_run)),
            budget=((db or {}).get("ir") or {}).get("budget") if db else None,
            created_at=(db or {}).get("created_at"),
            updated_at=(db or {}).get("updated_at"),
        )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.info("Temporal query failed, falling back to DB/mirror: %s", exc)

    db = await get_job(job_id)
    mirror = _read_mirror(job_id)
    if not db and not mirror:
        raise HTTPException(status_code=404, detail="Job not found")
    data = db or mirror or {}
    intent = data.get("intent") or {}
    ir = data.get("ir") or {}
    progress = data.get("progress") or {}
    return JobView(
        job_id=job_id,
        status=data.get("status", "unknown"),
        prompt=intent.get("prompt"),
        duration_seconds=intent.get("duration_seconds"),
        progress=progress,
        segments=[],
        final_video_uri=data.get("final_video_uri"),
        error=data.get("error"),
        dry_run=bool(data.get("dry_run", True)),
        budget=(ir or {}).get("budget"),
        created_at=data.get("created_at"),
        updated_at=data.get("updated_at"),
    )


@app.get("/v1/videos/{job_id}/artifacts", response_model=ArtifactsView)
async def get_artifacts(job_id: str) -> ArtifactsView:
    job = await get_video(job_id)
    store = ArtifactStore()
    final_presigned = None
    if job.final_video_uri:
        try:
            final_presigned = store.presign(job.final_video_uri)
        except Exception:  # noqa: BLE001
            final_presigned = job.final_video_uri
    segs = []
    for s in job.segments:
        item: dict[str, Any] = {"segment_id": s.segment_id, "status": s.status}
        if s.artifact_uri:
            try:
                item["video_presigned"] = store.presign(s.artifact_uri)
            except Exception:  # noqa: BLE001
                item["video_presigned"] = s.artifact_uri
            item["video_uri"] = s.artifact_uri
        if s.last_frame_uri:
            item["last_frame_uri"] = s.last_frame_uri
        segs.append(item)
    return ArtifactsView(
        job_id=job_id,
        final_video_uri=job.final_video_uri,
        final_video_presigned=final_presigned,
        segments=segs,
    )


@app.post("/v1/videos/{job_id}/cancel")
async def cancel_video(job_id: str) -> dict[str, str]:
    try:
        client = await get_temporal()
        handle = client.get_workflow_handle(job_id)
        await handle.signal(GenerateVideoWorkflow.cancel)
        return {"job_id": job_id, "status": "cancel_requested"}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=f"Unable to cancel: {exc}") from exc


@app.post("/v1/videos/{job_id}/segments/{segment_id}/repair")
async def repair_segment(job_id: str, segment_id: str, body: RepairRequest | None = None) -> dict[str, str]:
    try:
        client = await get_temporal()
        handle = client.get_workflow_handle(job_id)
        await handle.signal(
            GenerateVideoWorkflow.flag_segment_for_repair,
            args=[segment_id, (body.reason if body else None)],
        )
        return {"job_id": job_id, "segment_id": segment_id, "status": "repair_requested"}
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=404, detail=f"Unable to signal repair: {exc}") from exc
