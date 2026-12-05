"""GenerateVideoWorkflow — agentic long-horizon pipeline with closed-loop continuity."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

from temporalio import workflow
from temporalio.common import RetryPolicy

with workflow.unsafe.imports_passed_through():
    from uvg_worker.activities import (
        assemble_activity,
        closed_loop_activity,
        generate_segment_activity,
        mark_job_status_activity,
        plan_activity,
    )
    from uvg_worker.models import RepairSignal, SegmentState, VideoJobRequest, WorkflowStatus


@workflow.defn
class GenerateVideoWorkflow:
    def __init__(self) -> None:
        self._status = "queued"
        self._cancelled = False
        self._repair_requests: list[RepairSignal] = []
        self._segments: dict[str, SegmentState] = {}
        self._final_video_uri: str | None = None
        self._error: str | None = None
        self._ir: dict[str, Any] | None = None
        self._job_id: str = ""
        self._world_state: dict[str, Any] = {}

    @workflow.query
    def get_status(self) -> WorkflowStatus:
        segs = list(self._segments.values())
        done = sum(1 for s in segs if s.status == "passed")
        failed = sum(1 for s in segs if s.status == "failed")
        current = next((s.segment_id for s in segs if s.status in ("running", "repairing")), None)
        total = len(segs)
        if not total and self._ir:
            total = sum(
                len(sh["segments"]) for sc in self._ir.get("scenes", []) for sh in sc.get("shots", [])
            )
        return WorkflowStatus(
            job_id=self._job_id,
            status=self._status,
            segments_total=total,
            segments_done=done,
            segments_failed=failed,
            current_segment_id=current,
            final_video_uri=self._final_video_uri,
            error=self._error,
            segments=segs,
            ir_json=None,
        )

    @workflow.signal
    def cancel(self) -> None:
        self._cancelled = True

    @workflow.signal
    def flag_segment_for_repair(self, segment_id: str, reason: str | None = None) -> None:
        self._repair_requests.append(RepairSignal(segment_id=segment_id, reason=reason))

    @workflow.run
    async def run(self, job_id: str, request: VideoJobRequest) -> WorkflowStatus:
        self._job_id = job_id
        self._status = "planning"
        retry = RetryPolicy(maximum_attempts=3, initial_interval=timedelta(seconds=2))
        plan_timeout = timedelta(minutes=10)  # multi-step Nemotron agentic plan
        long = timedelta(minutes=20)

        try:
            ir = await workflow.execute_activity(
                plan_activity,
                args=[job_id, request],
                start_to_close_timeout=plan_timeout,
                retry_policy=retry,
            )
            self._ir = ir
            self._world_state = dict(ir.get("world_state") or {})

            segments: list[dict[str, Any]] = []
            for scene in ir["scenes"]:
                for shot in scene["shots"]:
                    segments.extend(shot["segments"])
            segments.sort(key=lambda s: s["index"])

            for seg in segments:
                self._segments[seg["id"]] = SegmentState(segment_id=seg["id"], status="pending")

            refined_prompts: dict[str, str] = {s["id"]: s["prompt"] for s in segments}

            self._status = "generating"
            await workflow.execute_activity(
                mark_job_status_activity,
                args=[job_id, "generating", None],
                start_to_close_timeout=timedelta(seconds=30),
            )

            completed: set[str] = set()
            anchors: dict[str, str | None] = {}
            artifacts_ordered: list[dict[str, Any]] = []
            max_parallel = 2

            while len(completed) < len(segments):
                if self._cancelled:
                    self._status = "cancelled"
                    await workflow.execute_activity(
                        mark_job_status_activity,
                        args=[job_id, "cancelled", "cancelled by signal"],
                        start_to_close_timeout=timedelta(seconds=30),
                    )
                    return self.get_status()

                while self._repair_requests:
                    req = self._repair_requests.pop(0)
                    if req.segment_id in completed:
                        completed.discard(req.segment_id)
                        self._segments[req.segment_id].status = "pending"
                        artifacts_ordered = [a for a in artifacts_ordered if a["segment_id"] != req.segment_id]

                ready = [
                    s
                    for s in segments
                    if s["id"] not in completed
                    and self._segments[s["id"]].status in ("pending", "failed")
                    and all(dep in completed for dep in s.get("depends_on", []))
                ]
                if not ready:
                    pending = [s["id"] for s in segments if s["id"] not in completed]
                    raise RuntimeError(f"No ready segments; pending={pending}")

                # Launch independent branches in parallel; sequential chains one-at-a-time
                independent = [s for s in ready if not s.get("depends_on")]
                batch = (independent or ready)[:max_parallel]
                if len(batch) > 1 and any(s.get("depends_on") for s in batch):
                    batch = batch[:1]

                # Process batch sequentially in workflow for simpler world-state updates;
                # true parallel only when all are independent roots.
                for seg in batch:
                    st = self._segments[seg["id"]]
                    st.status = "running"
                    anchor = None
                    deps = seg.get("depends_on") or []
                    if deps:
                        anchor = anchors.get(deps[0])

                    # Find next segment in global order for closed-loop refinement target
                    next_prompt = None
                    for cand in segments:
                        if cand["index"] == seg["index"] + 1:
                            next_prompt = refined_prompts.get(cand["id"], cand["prompt"])
                            break

                    max_attempts = 3
                    passed = False
                    last_out: dict[str, Any] | None = None
                    while not passed and st.attempt < max_attempts:
                        if self._cancelled:
                            break
                        st.attempt += 1
                        st.status = "repairing" if st.attempt > 1 else "running"
                        seg_payload = {**seg, "attempt": st.attempt - 1}
                        last_out = await workflow.execute_activity(
                            generate_segment_activity,
                            args=[
                                job_id,
                                seg_payload,
                                anchor,
                                request.dry_run,
                                self._world_state,
                                refined_prompts.get(seg["id"]),
                            ],
                            start_to_close_timeout=long,
                            heartbeat_timeout=timedelta(seconds=90),
                            retry_policy=RetryPolicy(maximum_attempts=2),
                        )
                        passed = bool(last_out.get("passed"))
                        st.artifact_uri = last_out["artifact"]["video_uri"]
                        st.last_frame_uri = last_out.get("last_frame_uri")
                        st.metrics = last_out["artifact"].get("metrics") or {}
                        if not passed:
                            st.error = "; ".join(last_out.get("reasons") or ["eval failed"])
                            st.status = "failed"

                    if self._cancelled:
                        break
                    if not passed or last_out is None:
                        self._status = "failed"
                        self._error = st.error or f"Segment {seg['id']} failed"
                        await workflow.execute_activity(
                            mark_job_status_activity,
                            args=[job_id, "failed", self._error],
                            start_to_close_timeout=timedelta(seconds=30),
                        )
                        return self.get_status()

                    st.status = "passed"
                    st.error = None
                    completed.add(seg["id"])
                    anchors[seg["id"]] = last_out.get("last_frame_uri")
                    artifacts_ordered.append(
                        {
                            "segment_id": seg["id"],
                            "video_uri": last_out["artifact"]["video_uri"],
                            "index": seg["index"],
                        }
                    )

                    # Closed-loop: update world state + refine next prompt
                    loop_out = await workflow.execute_activity(
                        closed_loop_activity,
                        args=[
                            job_id,
                            self._world_state,
                            seg,
                            last_out.get("last_frame_uri"),
                            next_prompt,
                            request.dry_run,
                        ],
                        start_to_close_timeout=timedelta(minutes=5),
                        retry_policy=RetryPolicy(maximum_attempts=2),
                    )
                    self._world_state = loop_out.get("world_state") or self._world_state
                    if next_prompt and loop_out.get("refined_next_prompt"):
                        for cand in segments:
                            if cand["index"] == seg["index"] + 1:
                                refined_prompts[cand["id"]] = loop_out["refined_next_prompt"]
                                break

            artifacts_ordered.sort(key=lambda a: a["index"])

            self._status = "assembling"
            await workflow.execute_activity(
                mark_job_status_activity,
                args=[job_id, "assembling", None],
                start_to_close_timeout=timedelta(seconds=30),
            )
            asm = await workflow.execute_activity(
                assemble_activity,
                args=[job_id, artifacts_ordered, request.fps],
                start_to_close_timeout=long,
                retry_policy=retry,
            )
            self._final_video_uri = asm["final_video_uri"]
            self._status = "completed"
            return self.get_status()

        except Exception as exc:  # noqa: BLE001
            self._status = "failed"
            self._error = str(exc)
            await workflow.execute_activity(
                mark_job_status_activity,
                args=[job_id, "failed", self._error],
                start_to_close_timeout=timedelta(seconds=30),
            )
            raise
