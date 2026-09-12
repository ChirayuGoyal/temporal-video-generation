"""Temporal budgeting for long-horizon video jobs."""

from __future__ import annotations

import math

from uvg_core.config import BudgetConfig, ModelSpec
from uvg_core.ir import GenerationBudget


def estimate_budget(
    *,
    duration_seconds: float,
    model: ModelSpec,
    overlap_frames: int,
    budget_cfg: BudgetConfig,
    max_cost_usd: float | None = None,
    seconds_per_call: float = 45.0,
) -> GenerationBudget:
    seg_dur = model.max_duration
    if seg_dur <= 0:
        raise ValueError("model.max_duration must be > 0")

    overlap_seconds = overlap_frames / float(model.fps) if model.fps else 0.0
    effective = max(seg_dur - overlap_seconds, seg_dur * 0.5)

    base = max(1, math.ceil(duration_seconds / seg_dur))
    # With overlap, need slightly more calls to cover wall-clock duration
    with_overlap = max(1, math.ceil(duration_seconds / effective))
    inflation = max(0, with_overlap - base)

    estimated_calls = math.ceil(with_overlap * (1.0 + budget_cfg.retry_overhead_ratio))
    cost = estimated_calls * model.cost_per_call
    time_s = estimated_calls * seconds_per_call

    ceiling = max_cost_usd if max_cost_usd is not None else budget_cfg.max_cost_usd
    warnings: list[str] = []
    if cost >= budget_cfg.warn_cost_usd:
        warnings.append(f"Estimated cost ${cost:.2f} exceeds warn threshold ${budget_cfg.warn_cost_usd:.2f}")
    within = cost <= ceiling
    if not within:
        warnings.append(f"Estimated cost ${cost:.2f} exceeds max ${ceiling:.2f}")

    return GenerationBudget(
        base_segments=base,
        overlap_inflation=inflation,
        estimated_calls=estimated_calls,
        estimated_cost_usd=round(cost, 4),
        estimated_time_seconds=round(time_s, 1),
        model_id=model.id,
        model_max_duration=seg_dur,
        within_budget=within,
        warnings=warnings,
    )
