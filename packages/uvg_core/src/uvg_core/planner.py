"""Temporal execution planner: agentic (default) + fixed fallback.

Agentic path follows research:
  User Intent → Nemotron storyboard (VGoT) → Scenes/Shots → model-limited Segments
  with DAG dependencies (sequential within shot/scene; parallel across independent scenes).
"""

from __future__ import annotations

from typing import Any

from uvg_core.budget import estimate_budget
from uvg_core.config import GenerationSettings, ModelSpec, ModelsConfig, load_generation_config, load_models_config
from uvg_core.ir import GenerationSegment, Scene, Shot, VideoIntent, VideoIR
from uvg_core.world_state import WorldState


class TemporalPlanner:
    def __init__(
        self,
        models: ModelsConfig | None = None,
        settings: GenerationSettings | None = None,
    ) -> None:
        self.models = models or load_models_config()
        self.settings = settings or load_generation_config()

    def resolve_models(self, intent: VideoIntent, dry_run: bool = False) -> tuple[ModelSpec, ModelSpec]:
        defaults = self.models.defaults
        if dry_run:
            mid = defaults.get("dry_run_model", "mock")
            m = self.models.get(mid)
            return m, m
        t2v_id = intent.model_id or defaults.get("t2v_model", "cosmos3_super")
        t2v = self.models.get(t2v_id)
        i2v = t2v if "i2v" in t2v.modes else self.models.get(defaults.get("i2v_model", t2v_id))
        return t2v, i2v

    def _segmentize_shot(
        self,
        *,
        scene: Scene,
        shot: Shot,
        base_prompt: str,
        intent: VideoIntent,
        t2v: ModelSpec,
        i2v: ModelSpec,
        start_index: int,
        chain_prev_id: str | None,
        cinematic: dict[str, Any] | None = None,
        force_independent: bool = False,
    ) -> tuple[list[GenerationSegment], int, str | None]:
        seg_cfg = self.settings.segment
        seg_dur = seg_cfg.duration_seconds or t2v.max_duration
        overlap = seg_cfg.overlap_frames
        overlap_seconds = overlap / float(t2v.fps) if t2v.fps else 0.0
        step = max(seg_dur - overlap_seconds, seg_dur * 0.5)

        segments: list[GenerationSegment] = []
        t = shot.start_seconds
        idx = start_index
        prev_id = None if force_independent else chain_prev_id
        end = shot.end_seconds

        while t < end - 1e-6:
            seg_end = min(t + seg_dur, end)
            duration = seg_end - t
            if duration < seg_cfg.min_duration_seconds and segments:
                segments[-1].end_seconds = end
                segments[-1].duration_seconds = segments[-1].end_seconds - segments[-1].start_seconds
                break

            is_first_in_chain = prev_id is None
            model = t2v if is_first_in_chain else i2v
            mode = "t2v" if is_first_in_chain or "i2v" not in model.modes else "i2v"
            cine_bits = ""
            if cinematic:
                cine_bits = (
                    f" Camera: {cinematic.get('camera_movements', '')}."
                    f" Lighting: {cinematic.get('hdr_lighting', '')}."
                    f" Continuity: {cinematic.get('background_continuity', '')}."
                    f" Action: {cinematic.get('character_dynamics', '')}."
                )
            seg = GenerationSegment(
                scene_id=scene.id,
                shot_id=shot.id,
                index=idx,
                start_seconds=t,
                end_seconds=seg_end,
                duration_seconds=duration,
                prompt=f"{base_prompt}.{cine_bits} Time {t:.1f}s–{seg_end:.1f}s.",
                negative_prompt=intent.negative_prompt,
                depends_on=[] if is_first_in_chain else [prev_id],  # type: ignore[list-item]
                mode=mode,
                model_id=model.id,
                overlap_frames=0 if is_first_in_chain else overlap,
                seed=intent.seed if is_first_in_chain else (None if intent.seed is None else intent.seed + idx),
                metadata={
                    "cinematic": cinematic or {},
                    "shot_title": shot.prompt[:80],
                },
            )
            segments.append(seg)
            prev_id = seg.id
            idx += 1
            t += step
            if t >= end:
                break
        return segments, idx, prev_id

    def plan_from_storyboard(
        self,
        job_id: str,
        intent: VideoIntent,
        storyboard: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> VideoIR:
        t2v, i2v = self.resolve_models(intent, dry_run=dry_run)
        overlap = self.settings.segment.overlap_frames
        budget = estimate_budget(
            duration_seconds=intent.duration_seconds,
            model=t2v,
            overlap_frames=overlap,
            budget_cfg=self.settings.budget,
            max_cost_usd=intent.max_cost_usd,
        )
        if not budget.within_budget:
            raise ValueError(
                f"Budget exceeded: estimated ${budget.estimated_cost_usd:.2f}. "
                f"Warnings: {'; '.join(budget.warnings)}"
            )

        world = WorldState.model_validate(storyboard.get("world_state") or {"summary": storyboard.get("logline", "")})
        scenes_out: list[Scene] = []
        idx = 0

        # Track last segment id per parallel_group for cross-scene chaining
        group_tail: dict[str, str | None] = {"__seq__": None}
        sb_scenes = storyboard.get("scenes") or []

        for si, sc in enumerate(sb_scenes):
            start = float(sc.get("start_seconds", 0))
            end = float(sc.get("end_seconds", intent.duration_seconds))
            parallel_group = sc.get("parallel_group")
            scene = Scene(
                index=si,
                title=str(sc.get("title") or f"Scene {si + 1}"),
                start_seconds=start,
                end_seconds=end,
                prompt=str(sc.get("prompt") or intent.prompt),
                parallel_group=str(parallel_group) if parallel_group else None,
                location=str(sc.get("location") or ""),
                metadata={"time_of_day": sc.get("time_of_day")},
            )
            # Chain key: independent groups don't wait on __seq__
            if parallel_group:
                chain_key = str(parallel_group)
                prev_id = group_tail.get(chain_key)
                if prev_id is None:
                    force_independent_first = True
                else:
                    force_independent_first = False
            else:
                chain_key = "__seq__"
                prev_id = group_tail.get(chain_key)
                force_independent_first = prev_id is None

            shots_out: list[Shot] = []
            shot_list = sc.get("shots") or [
                {
                    "title": scene.title,
                    "start_seconds": start,
                    "end_seconds": end,
                    "prompt": scene.prompt,
                    "depends_on_previous": True,
                }
            ]
            for shi, sh in enumerate(shot_list):
                s0 = float(sh.get("start_seconds", start))
                s1 = float(sh.get("end_seconds", end))
                shot = Shot(
                    scene_id=scene.id,
                    index=shi,
                    start_seconds=s0,
                    end_seconds=s1,
                    prompt=str(sh.get("prompt") or scene.prompt),
                    cinematic={
                        "character_dynamics": sh.get("character_dynamics"),
                        "background_continuity": sh.get("background_continuity"),
                        "relationship_evolution": sh.get("relationship_evolution"),
                        "camera_movements": sh.get("camera_movements"),
                        "hdr_lighting": sh.get("hdr_lighting"),
                        "entities_present": sh.get("entities_present"),
                    },
                )
                depends_prev = bool(sh.get("depends_on_previous", True))
                # First shot of a parallel scene with no prior tail starts independent
                start_independent = force_independent_first and shi == 0
                if not depends_prev and shi == 0:
                    start_independent = True

                segs, idx, prev_id = self._segmentize_shot(
                    scene=scene,
                    shot=shot,
                    base_prompt=shot.prompt,
                    intent=intent,
                    t2v=t2v,
                    i2v=i2v,
                    start_index=idx,
                    chain_prev_id=None if start_independent else prev_id,
                    cinematic=shot.cinematic,
                    force_independent=start_independent,
                )
                # If first segment was independent, subsequent segments in shot already chained
                force_independent_first = False
                shot.segments = segs
                shots_out.append(shot)

            scene.shots = shots_out
            scenes_out.append(scene)
            group_tail[chain_key] = prev_id

        return VideoIR(
            job_id=job_id,
            intent=intent,
            scenes=scenes_out,
            budget=budget,
            world_state=world.model_dump(mode="json"),
            storyboard={
                "title": storyboard.get("title"),
                "logline": storyboard.get("logline"),
                "global_style": storyboard.get("global_style"),
                "entities": storyboard.get("entities"),
            },
            metadata={
                "t2v_model": t2v.id,
                "i2v_model": i2v.id,
                "strategy": "agentic",
                "dry_run": dry_run,
                "segment_count": len([s for sc in scenes_out for sh in sc.shots for s in sh.segments]),
                "planner": "nemotron_agentic",
            },
        )

    def plan_fixed(self, job_id: str, intent: VideoIntent, dry_run: bool = False) -> VideoIR:
        """Legacy evenly spaced segments (fallback only)."""
        t2v, i2v = self.resolve_models(intent, dry_run=dry_run)
        storyboard = {
            "title": "Fixed plan",
            "logline": intent.prompt,
            "global_style": intent.style,
            "entities": [],
            "world_state": {"summary": intent.prompt},
            "scenes": [
                {
                    "title": "Scene 1",
                    "start_seconds": 0,
                    "end_seconds": intent.duration_seconds,
                    "prompt": intent.prompt,
                    "parallel_group": None,
                    "shots": [
                        {
                            "title": "Shot 1",
                            "start_seconds": 0,
                            "end_seconds": intent.duration_seconds,
                            "prompt": intent.prompt,
                            "depends_on_previous": True,
                        }
                    ],
                }
            ],
        }
        ir = self.plan_from_storyboard(job_id, intent, storyboard, dry_run=dry_run)
        ir.metadata["strategy"] = "fixed"
        ir.metadata["planner"] = "fixed"
        return ir


# Back-compat alias
FixedTemporalPlanner = TemporalPlanner


def plan_video(
    job_id: str,
    intent: VideoIntent,
    *,
    dry_run: bool = False,
    models: ModelsConfig | None = None,
    settings: GenerationSettings | None = None,
    storyboard: dict[str, Any] | None = None,
) -> VideoIR:
    planner = TemporalPlanner(models=models, settings=settings)
    if storyboard:
        return planner.plan_from_storyboard(job_id, intent, storyboard, dry_run=dry_run)
    return planner.plan_fixed(job_id, intent, dry_run=dry_run)


async def plan_video_async(
    job_id: str,
    intent: VideoIntent,
    *,
    dry_run: bool = False,
    models: ModelsConfig | None = None,
    settings: GenerationSettings | None = None,
) -> VideoIR:
    """Default: full agentic Nemotron storyboard. Dry-run or failure → fixed fallback."""
    cfg = settings or load_generation_config()
    planner = TemporalPlanner(models=models, settings=cfg)
    strategy = (intent.strategy or cfg.segment.strategy or "agentic").lower()

    if dry_run or strategy == "fixed":
        return planner.plan_fixed(job_id, intent, dry_run=dry_run)

    # agentic | adaptive → full agentic planning
    t2v, _ = planner.resolve_models(intent, dry_run=False)
    try:
        from uvg_adapters.agentic import agentic_storyboard

        storyboard = await agentic_storyboard(
            intent.prompt,
            intent.duration_seconds,
            style=intent.style,
            model_max_duration=t2v.max_duration,
        )
        return planner.plan_from_storyboard(job_id, intent, storyboard, dry_run=False)
    except Exception as exc:
        if not cfg.planning.fallback_to_fixed:
            raise
        ir = planner.plan_fixed(job_id, intent, dry_run=False)
        ir.metadata["planner_error"] = str(exc)
        ir.metadata["planner"] = "fixed_fallback"
        return ir
