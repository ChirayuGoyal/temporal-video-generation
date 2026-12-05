"""Configuration loading for model registry and generation settings."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    id: str
    provider: str
    endpoint: str
    modes: list[str]
    max_frames: int
    fps: int
    max_duration: float
    concurrency: int = 1
    cost_per_call: float = 0.0
    resolution: str = "720p"
    notes: str | None = None


class ModelsConfig(BaseModel):
    models: dict[str, ModelSpec]
    defaults: dict[str, str] = Field(default_factory=dict)

    def get(self, model_id: str) -> ModelSpec:
        if model_id not in self.models:
            raise KeyError(f"Unknown model_id: {model_id}")
        return self.models[model_id]


class ContinuityConfig(BaseModel):
    mode: str = "first_frame_plus_state"
    extract_last_frame: bool = True
    state_notes: bool = True
    closed_loop: bool = True


class RepairConfig(BaseModel):
    enabled: bool = True
    max_attempts: int = 3
    k_seed_search: int = 2
    fail_threshold_lpips: float = 0.45


class EvaluationConfig(BaseModel):
    enabled: bool = True
    check_file_exists: bool = True
    check_min_duration_ratio: float = 0.5
    boundary_lpips: bool = False
    use_qwen_vl: bool = True


class PlanningConfig(BaseModel):
    use_nemotron: bool = True
    agentic: bool = True
    fallback_to_fixed: bool = True
    self_validate: bool = True


class SegmentConfig(BaseModel):
    strategy: str = "agentic"
    duration_seconds: float | None = None
    overlap_frames: int = 8
    min_duration_seconds: float = 2.0
    max_duration_seconds: float = 5.0


class AssemblyConfig(BaseModel):
    method: str = "crossfade"
    crossfade_frames: int = 6
    output_codec: str = "libx264"
    output_pix_fmt: str = "yuv420p"


class BudgetConfig(BaseModel):
    warn_cost_usd: float = 5.0
    max_cost_usd: float = 25.0
    retry_overhead_ratio: float = 0.1


class ExecutionConfig(BaseModel):
    max_parallel_segments: int = 4
    max_parallel_per_scene: int = 2
    activity_timeout_seconds: int = 600
    heartbeat_seconds: int = 30


class StorageConfig(BaseModel):
    backend: str = "local"
    bucket: str = "uvg-artifacts"
    prefix: str = "jobs"
    retention_days: int = 14


class GenerationSettings(BaseModel):
    segment: SegmentConfig = Field(default_factory=SegmentConfig)
    continuity: ContinuityConfig = Field(default_factory=ContinuityConfig)
    repair: RepairConfig = Field(default_factory=RepairConfig)
    evaluation: EvaluationConfig = Field(default_factory=EvaluationConfig)
    planning: PlanningConfig = Field(default_factory=PlanningConfig)
    assembly: AssemblyConfig = Field(default_factory=AssemblyConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    storage: StorageConfig = Field(default_factory=StorageConfig)


def _resolve_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_file():
        return p
    root = Path(os.getenv("UVG_CONFIG_ROOT", ".")).resolve()
    candidate = root / path
    if candidate.is_file():
        return candidate
    # Walk up from cwd for monorepo usage
    cwd = Path.cwd()
    for parent in [cwd, *cwd.parents]:
        alt = parent / path
        if alt.is_file():
            return alt
        alt2 = parent / "configs" / Path(path).name
        if alt2.is_file():
            return alt2
    raise FileNotFoundError(f"Config not found: {path}")


def _load_yaml(path: str | Path) -> dict[str, Any]:
    with _resolve_path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


@lru_cache(maxsize=4)
def load_models_config(path: str | None = None) -> ModelsConfig:
    cfg_path = path or os.getenv("UVG_MODELS_CONFIG", "configs/models.yaml")
    raw = _load_yaml(cfg_path)
    models_raw = raw.get("models", {})
    models: dict[str, ModelSpec] = {}
    for mid, spec in models_raw.items():
        models[mid] = ModelSpec(id=mid, **spec)
    return ModelsConfig(models=models, defaults=raw.get("defaults", {}))


@lru_cache(maxsize=4)
def load_generation_config(path: str | None = None) -> GenerationSettings:
    cfg_path = path or os.getenv("UVG_GENERATION_CONFIG", "configs/generation.yaml")
    raw = _load_yaml(cfg_path)
    gen = raw.get("generation", {})
    return GenerationSettings(
        segment=SegmentConfig(**gen.get("segment", {})),
        continuity=ContinuityConfig(**gen.get("continuity", {})),
        repair=RepairConfig(**gen.get("repair", {})),
        evaluation=EvaluationConfig(**gen.get("evaluation", {})),
        planning=PlanningConfig(**gen.get("planning", {})),
        assembly=AssemblyConfig(**gen.get("assembly", {})),
        budget=BudgetConfig(**gen.get("budget", {})),
        execution=ExecutionConfig(**raw.get("execution", {})),
        storage=StorageConfig(**raw.get("storage", {})),
    )


def clear_config_cache() -> None:
    load_models_config.cache_clear()
    load_generation_config.cache_clear()
