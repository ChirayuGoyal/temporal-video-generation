"""Temporal activities for plan / generate / eval / repair / assemble."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

from temporalio import activity

from uvg_adapters.base import GenerateRequest
from uvg_adapters.factory import get_adapter
from uvg_core.assembly import assemble_clips
from uvg_core.config import load_generation_config, load_models_config
from uvg_core.continuity import extract_last_frame
from uvg_core.eval import evaluate_segment_async
from uvg_core.ir import GenerationSegment, JobProgress, JobStatus, SegmentArtifact, VideoIntent
from uvg_core.planner import plan_video_async
from uvg_core.settings import get_settings
from uvg_core.storage import ArtifactStore
from uvg_worker.models import VideoJobRequest


def _store() -> ArtifactStore:
    settings = get_settings()
    os.environ["UVG_FORCE_LOCAL_STORAGE"] = "true"
    os.environ.setdefault("UVG_LOCAL_ARTIFACT_ROOT", str(Path(settings.data_dir) / "artifacts"))
    store = ArtifactStore(local_root=Path(settings.data_dir) / "artifacts")
    store._use_local = True
    store.ensure_bucket()
    return store


def _update_job_file(job_id: str, patch: dict[str, Any]) -> None:
    settings = get_settings()
    root = Path(settings.data_dir) / "jobs"
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{job_id}.json"
    data: dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    data.update(patch)
    data["job_id"] = job_id
    path.write_text(json.dumps(data, default=str, indent=2), encoding="utf-8")


@activity.defn
async def plan_activity(job_id: str, request: VideoJobRequest) -> dict[str, Any]:
    settings = get_settings()
    dry_run = request.dry_run if request.dry_run is not None else settings.dry_run
    intent = VideoIntent(
        prompt=request.prompt,
        duration_seconds=request.duration_seconds,
        fps=request.fps,
        aspect_ratio=request.aspect_ratio,
        style=request.style,
        strategy=request.strategy,
        model_id=request.model_id or ("mock" if dry_run else settings.default_model),
        negative_prompt=request.negative_prompt,
        seed=request.seed,
        callback_url=request.callback_url,
        max_cost_usd=request.max_cost_usd,
    )
    ir = await plan_video_async(job_id, intent, dry_run=dry_run)
    payload = {
        "status": JobStatus.PLANNING.value,
        "ir": ir.model_dump(mode="json"),
        "progress": JobProgress(
            segments_total=len(ir.all_segments()),
            percent=0.0,
        ).model_dump(),
        "dry_run": dry_run,
    }
    _update_job_file(job_id, payload)
    await _db_upsert(job_id, payload, intent)
    return ir.model_dump(mode="json")


@activity.defn
async def generate_segment_activity(
    job_id: str,
    segment: dict[str, Any],
    anchor_frame_uri: str | None,
    dry_run: bool,
    world_state: dict[str, Any] | None = None,
    refined_prompt: str | None = None,
) -> dict[str, Any]:
    settings = get_settings()
    gen_cfg = load_generation_config(settings.generation_config)
    models = load_models_config(settings.models_config)
    model = models.get(segment["model_id"])
    store = _store()

    attempt = int(segment.get("attempt", 0)) + 1
    seed = segment.get("seed")
    if seed is not None and attempt > 1:
        seed = int(seed) + attempt * 9973

    prompt = refined_prompt or segment["prompt"]
    if world_state:
        from uvg_core.world_state import WorldState

        ws = WorldState.model_validate(world_state)
        prompt = f"{prompt}\n\n{ws.to_prompt_block()}"

    with tempfile.TemporaryDirectory(prefix=f"uvg_{job_id}_") as td:
        td_path = Path(td)
        local_image: str | None = None
        prior_frame: str | None = None
        if anchor_frame_uri and segment.get("mode") == "i2v":
            local_image = str(td_path / "anchor.png")
            try:
                if Path(anchor_frame_uri).exists():
                    shutil.copyfile(anchor_frame_uri, local_image)
                elif anchor_frame_uri.startswith("http"):
                    import httpx

                    async with httpx.AsyncClient(timeout=60.0) as client:
                        r = await client.get(anchor_frame_uri)
                        r.raise_for_status()
                        Path(local_image).write_bytes(r.content)
                else:
                    store.download_file(anchor_frame_uri, local_image)
                prior_frame = local_image
            except Exception:
                if Path(anchor_frame_uri).exists():
                    local_image = anchor_frame_uri
                    prior_frame = local_image
                else:
                    local_image = None

        adapter = get_adapter(segment["model_id"] if not dry_run else "mock")
        num_frames = min(model.max_frames, max(8, int(float(segment["duration_seconds"]) * model.fps)))
        req = GenerateRequest(
            prompt=prompt,
            mode=segment["mode"],
            model_id=segment["model_id"],
            endpoint=model.endpoint,
            duration_seconds=float(segment["duration_seconds"]),
            fps=model.fps,
            num_frames=num_frames,
            image_path=local_image,
            negative_prompt=segment.get("negative_prompt"),
            seed=seed,
            resolution=model.resolution,
            aspect_ratio="16:9",
        )
        activity.heartbeat({"phase": "generate", "segment_id": segment["id"], "attempt": attempt})
        result = await adapter.generate(req)

        video_key = store.key_for(job_id, "segments", segment["id"], f"attempt_{attempt}.mp4")
        video_uri = store.upload_file(result.local_video_path, video_key, content_type="video/mp4")

        last_frame_uri = None
        frame_path = td_path / "last.png"
        if gen_cfg.continuity.extract_last_frame:
            try:
                extract_last_frame(result.local_video_path, frame_path)
                frame_key = store.key_for(job_id, "anchors", segment["id"], f"attempt_{attempt}.png")
                last_frame_uri = store.upload_file(frame_path, frame_key, content_type="image/png")
            except Exception as exc:  # noqa: BLE001
                activity.logger.warning("last frame extract failed: %s", exc)

        artifact = SegmentArtifact(
            segment_id=segment["id"],
            video_uri=video_uri,
            last_frame_uri=last_frame_uri,
            duration_seconds=float(segment["duration_seconds"]),
            attempt=attempt,
        )
        seg_obj = GenerationSegment.model_validate({**segment, "prompt": prompt})
        eval_result = await evaluate_segment_async(
            seg_obj,
            artifact,
            local_video_path=result.local_video_path,
            last_frame_path=frame_path if frame_path.exists() else None,
            prior_frame_path=prior_frame,
            config=gen_cfg.evaluation,
        )
        artifact.metrics = eval_result.metrics

        out = {
            "segment_id": segment["id"],
            "attempt": attempt,
            "artifact": artifact.model_dump(mode="json"),
            "passed": eval_result.passed,
            "reasons": eval_result.reasons,
            "last_frame_uri": last_frame_uri,
            "local_last_frame": str(frame_path) if frame_path.exists() else None,
            "seed": seed,
            "prompt_used": prompt,
        }
        _update_job_file(job_id, {"status": JobStatus.GENERATING.value, "last_segment": out})
        return out


@activity.defn
async def closed_loop_activity(
    job_id: str,
    world_state: dict[str, Any],
    segment: dict[str, Any],
    last_frame_uri: str | None,
    next_segment_prompt: str | None,
    dry_run: bool,
) -> dict[str, Any]:
    """CoTriSyGen / StateAgent closed loop: observe → update memory → refine next prompt."""
    from uvg_adapters.agentic import predict_and_update_world_state, refine_segment_prompt
    from uvg_core.world_state import WorldState

    settings = get_settings()
    gen_cfg = load_generation_config(settings.generation_config)
    if dry_run or not gen_cfg.continuity.closed_loop:
        return {
            "world_state": world_state,
            "refined_next_prompt": next_segment_prompt,
            "skipped": True,
        }

    store = _store()
    local_frame: str | None = None
    with tempfile.TemporaryDirectory(prefix=f"uvg_loop_{job_id}_") as td:
        if last_frame_uri:
            dest = Path(td) / "frame.png"
            try:
                if Path(last_frame_uri).exists():
                    shutil.copyfile(last_frame_uri, dest)
                else:
                    store.download_file(last_frame_uri, dest)
                local_frame = str(dest)
            except Exception as exc:  # noqa: BLE001
                activity.logger.warning("closed_loop frame load failed: %s", exc)

        ws = WorldState.model_validate(world_state or {})
        ws = await predict_and_update_world_state(
            ws,
            segment_prompt=segment.get("prompt", ""),
            last_frame_path=local_frame,
            next_segment_prompt=next_segment_prompt,
            segment_id=segment["id"],
        )
        refined = next_segment_prompt
        if next_segment_prompt:
            refined = await refine_segment_prompt(
                base_prompt=next_segment_prompt,
                world_state=ws,
                cinematic=(segment.get("metadata") or {}).get("cinematic"),
            )

        payload = {
            "world_state": ws.model_dump(mode="json"),
            "refined_next_prompt": refined,
            "skipped": False,
        }
        _update_job_file(job_id, {"world_state": payload["world_state"]})
        return payload


@activity.defn
async def assemble_activity(job_id: str, artifacts: list[dict[str, Any]], fps: int) -> dict[str, Any]:
    settings = get_settings()
    gen_cfg = load_generation_config(settings.generation_config)
    store = _store()

    with tempfile.TemporaryDirectory(prefix=f"uvg_asm_{job_id}_") as td:
        td_path = Path(td)
        local_clips: list[Path] = []
        for i, art in enumerate(artifacts):
            uri = art["video_uri"]
            dest = td_path / f"clip_{i:04d}.mp4"
            if Path(uri).exists():
                shutil.copyfile(uri, dest)
            elif uri.startswith("http"):
                import httpx

                async with httpx.AsyncClient(timeout=120.0) as client:
                    r = await client.get(uri)
                    r.raise_for_status()
                    dest.write_bytes(r.content)
            else:
                store.download_file(uri, dest)
            local_clips.append(dest)

        output = td_path / "final.mp4"
        result = assemble_clips(
            local_clips,
            output,
            config=gen_cfg.assembly,
            fps=fps,
            method=gen_cfg.assembly.method,
        )
        key = store.key_for(job_id, "final", "video.mp4")
        final_uri = store.upload_file(output, key, content_type="video/mp4")
        payload = {
            "status": JobStatus.COMPLETED.value,
            "final_video_uri": final_uri,
            "assembly": {
                "duration_seconds": result.duration_seconds,
                "segment_count": result.segment_count,
                "method": result.method,
            },
        }
        _update_job_file(job_id, payload)
        await _db_patch(job_id, payload)
        return {"final_video_uri": final_uri, **payload["assembly"]}


@activity.defn
async def mark_job_status_activity(job_id: str, status: str, error: str | None = None) -> None:
    patch: dict[str, Any] = {"status": status}
    if error:
        patch["error"] = error
    _update_job_file(job_id, patch)
    await _db_patch(job_id, patch)


async def _db_upsert(job_id: str, payload: dict[str, Any], intent: VideoIntent) -> None:
    from uvg_worker.db import upsert_job

    await upsert_job(job_id, payload, intent)


async def _db_patch(job_id: str, patch: dict[str, Any]) -> None:
    from uvg_worker.db import patch_job

    await patch_job(job_id, patch)
