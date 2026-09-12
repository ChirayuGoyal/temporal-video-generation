"""Agentic planning agents (VideoGen-of-Thought + StateAgent + CoTriSyGen).

Nemotron Omni: story → scenes → shots → cinematic specs → self-validate → state prediction.
Qwen VL: visual evidence → continuity judgment → memory updates.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from uvg_adapters.llm import (
    _file_data_uri,
    nemotron_client,
    qwen_vl_client,
    reason_segment_with_qwen_vl,
)
from uvg_core.world_state import WorldState


def _extract_json(text: str) -> dict[str, Any] | None:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        # try trim trailing junk
        raw = match.group(0)
        for i in range(len(raw), 0, -1):
            try:
                data = json.loads(raw[:i])
                return data if isinstance(data, dict) else None
            except json.JSONDecodeError:
                continue
    return None


async def agentic_storyboard(
    prompt: str,
    duration_seconds: float,
    *,
    style: str | None = None,
    model_max_duration: float = 5.0,
) -> dict[str, Any]:
    """Multi-step VGoT-style plan via Nemotron Omni.

    Returns a validated storyboard dict with scenes/shots/entities/world_state seed.
    """
    client = nemotron_client()

    # --- Step 1: Narrative decomposition ---
    step1 = await client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a showrunner AI (VideoGen-of-Thought style). "
                    "Decompose a user video request into a structured narrative outline. "
                    "Respond ONLY with JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"User request: {prompt}\n"
                    f"Target duration: {duration_seconds} seconds\n"
                    f"Style: {style or 'cinematic naturalistic'}\n"
                    f"Model native chunk length: ~{model_max_duration}s\n\n"
                    "Return JSON:\n"
                    "{\n"
                    '  "title": "...",\n'
                    '  "logline": "...",\n'
                    '  "global_style": "...",\n'
                    '  "entities": [{"id":"...", "name":"...", "appearance":"...", "role":"..."}],\n'
                    '  "scene_outline": [{"title":"...", "location":"...", "time_of_day":"...", '
                    '"approx_duration_seconds": 20, "beat":"...", "parallel_group": null}]\n'
                    "}\n"
                    "Rules: scene durations MUST sum to the target duration (±1s). "
                    "parallel_group: null for sequential story; same string for independent parallel scenes."
                ),
            },
        ],
        max_tokens=3000,
    )
    outline = _extract_json(step1)
    if not outline:
        raise RuntimeError(f"Nemotron storyboard step1 failed to parse JSON: {step1[:400]}")

    # --- Step 2: Cinematic shot elaboration (5 domains) ---
    step2 = await client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You are a cinematographer AI. Expand a narrative outline into timed shots "
                    "with five domains: character_dynamics, background_continuity, "
                    "relationship_evolution, camera_movements, hdr_lighting. "
                    "Respond ONLY with JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Outline JSON:\n{json.dumps(outline, ensure_ascii=False)}\n"
                    f"Total duration: {duration_seconds}s\n"
                    f"Max generation segment: {model_max_duration}s\n\n"
                    "Return JSON:\n"
                    "{\n"
                    '  "scenes": [{\n'
                    '    "title": "...", "location": "...", "time_of_day": "...",\n'
                    '    "start_seconds": 0, "end_seconds": 20, "parallel_group": null,\n'
                    '    "prompt": "scene-level prompt",\n'
                    '    "shots": [{\n'
                    '      "title": "...", "start_seconds": 0, "end_seconds": 5,\n'
                    '      "prompt": "dense shot prompt for video model",\n'
                    '      "character_dynamics": "...",\n'
                    '      "background_continuity": "...",\n'
                    '      "relationship_evolution": "...",\n'
                    '      "camera_movements": "...",\n'
                    '      "hdr_lighting": "...",\n'
                    '      "entities_present": ["id"],\n'
                    '      "depends_on_previous": true\n'
                    "    }]\n"
                    "  }]\n"
                    "}\n"
                    "Rules: shot windows contiguous within each scene; no gaps; "
                    "shot length preferably ≤ model max; keep entity appearance consistent."
                ),
            },
        ],
        max_tokens=4000,
    )
    elaborated = _extract_json(step2)
    if not elaborated or not elaborated.get("scenes"):
        raise RuntimeError(f"Nemotron storyboard step2 failed: {step2[:400]}")

    # --- Step 3: Self-validation / repair ---
    step3 = await client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You validate cinematic plans for long-video generation frameworks. "
                    "Fix timing gaps/overlaps, enforce duration budget, ensure continuity fields. "
                    "Respond ONLY with corrected JSON of the same schema (scenes/shots)."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Target duration: {duration_seconds}\n"
                    f"Entities: {json.dumps(outline.get('entities', []), ensure_ascii=False)}\n"
                    f"Plan to validate:\n{json.dumps(elaborated, ensure_ascii=False)}\n"
                    "Return the corrected full plan JSON including title/logline/global_style/entities/scenes."
                ),
            },
        ],
        max_tokens=4000,
    )
    validated = _extract_json(step3) or elaborated
    validated.setdefault("title", outline.get("title", "Untitled"))
    validated.setdefault("logline", outline.get("logline", ""))
    validated.setdefault("global_style", outline.get("global_style", style or ""))
    validated.setdefault("entities", outline.get("entities", []))

    # --- Step 4: Seed world state (StateAgent) ---
    step4 = await client.chat(
        [
            {
                "role": "system",
                "content": (
                    "You maintain a world-state memory for video continuation (StateAgent). "
                    "Respond ONLY with JSON world state."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Plan:\n{json.dumps(validated, ensure_ascii=False)[:6000]}\n\n"
                    "Return JSON:\n"
                    "{\n"
                    '  "summary": "...",\n'
                    '  "entities": [{"id":"...","name":"...","appearance":"...","location":"...","pose_or_action":"..."}],\n'
                    '  "camera": {"shot_type":"...","movement":"...","angle":"...","notes":"..."},\n'
                    '  "environment": {"location":"...","time_of_day":"...","lighting":"...","weather":"...","atmosphere":"..."},\n'
                    '  "predicted_next_end_state": "what should be true at the end of the first segment"\n'
                    "}"
                ),
            },
        ],
        max_tokens=2000,
    )
    world = _extract_json(step4) or {
        "summary": validated.get("logline", ""),
        "entities": validated.get("entities", []),
        "predicted_next_end_state": "Establish opening composition",
    }
    validated["world_state"] = world
    return validated


async def predict_and_update_world_state(
    world_state: WorldState,
    *,
    segment_prompt: str,
    last_frame_path: str | Path | None,
    next_segment_prompt: str | None,
    segment_id: str,
) -> WorldState:
    """Closed-loop memory update: Qwen VL observes frame; Nemotron merges + predicts next end state."""
    observation: dict[str, Any] = {}
    if last_frame_path and Path(last_frame_path).exists():
        try:
            client = qwen_vl_client()
            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": (
                        "Observe this end frame from a generated video segment. "
                        "Extract entity appearances, locations, camera, environment. "
                        "Reply ONLY JSON: "
                        '{"summary":"...","entities":[{"id":"...","name":"...","appearance":"...",'
                        '"location":"...","pose_or_action":"..."}],'
                        '"camera":{"shot_type":"...","movement":"...","angle":"...","notes":"..."},'
                        '"environment":{"location":"...","time_of_day":"...","lighting":"...","atmosphere":"..."},'
                        '"history_note":"one sentence of what just happened"}'
                    ),
                },
                {"type": "text", "text": f"Segment prompt was: {segment_prompt}"},
                {
                    "type": "image_url",
                    "image_url": {"url": _file_data_uri(last_frame_path, "image/png")},
                },
            ]
            text = await client.chat([{"role": "user", "content": content}], max_tokens=1200)
            observation = _extract_json(text) or {}
        except Exception as exc:  # noqa: BLE001
            observation = {"history_note": f"vlm_observe_failed:{exc}"}

    # Nemotron merges observation + predicts next end state (StateAgent)
    try:
        client = nemotron_client()
        text = await client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You are StateAgent. Merge prior world state with new visual observation, "
                        "then predict the post-action end state needed by the NEXT segment prompt. "
                        "Respond ONLY JSON world-state update."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"PRIOR WORLD STATE:\n{world_state.model_dump_json()}\n\n"
                        f"OBSERVATION:\n{json.dumps(observation, ensure_ascii=False)}\n\n"
                        f"NEXT SEGMENT PROMPT:\n{next_segment_prompt or 'continue story'}\n\n"
                        "Return JSON with summary, entities, camera, environment, "
                        "predicted_next_end_state, history_note."
                    ),
                },
            ],
            max_tokens=2000,
        )
        update = _extract_json(text) or observation
    except Exception:
        update = observation

    if last_frame_path:
        update["last_frame_uri"] = str(last_frame_path)
    return world_state.merge_update(update, segment_id=segment_id)


async def refine_segment_prompt(
    *,
    base_prompt: str,
    world_state: WorldState,
    cinematic: dict[str, Any] | None = None,
) -> str:
    """CoTriSyGen inter-shot refinement: rewrite prompt grounded in realized memory."""
    try:
        client = nemotron_client()
        cine = json.dumps(cinematic or {}, ensure_ascii=False)
        text = await client.chat(
            [
                {
                    "role": "system",
                    "content": (
                        "You rewrite video-model prompts for continuity. "
                        "Preserve creative intent but ground identity, wardrobe, location, lighting, "
                        "and camera in the provided world state. "
                        "Return ONLY the rewritten prompt string (no JSON)."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"{world_state.to_prompt_block()}\n\n"
                        f"CINEMATIC SPECS: {cine}\n\n"
                        f"BASE PROMPT: {base_prompt}\n\n"
                        "Rewritten prompt:"
                    ),
                },
            ],
            max_tokens=500,
            temperature=0.3,
        )
        cleaned = text.strip().strip('"')
        return cleaned or base_prompt
    except Exception:
        return f"{base_prompt}\n{world_state.to_prompt_block()}"


# Re-export judge for convenience
__all__ = [
    "agentic_storyboard",
    "predict_and_update_world_state",
    "refine_segment_prompt",
    "reason_segment_with_qwen_vl",
]
