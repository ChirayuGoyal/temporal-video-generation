"""Shared settings via environment."""

from __future__ import annotations

import os

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_prefix="UVG_",
    )

    api_host: str = "0.0.0.0"
    api_port: int = 8000
    data_dir: str = "data"
    temporal_host: str = "localhost:7233"
    temporal_namespace: str = "default"
    task_queue: str = "uvg-video-generation"
    default_model: str = "cosmos3_super"
    dry_run: bool = False
    models_config: str = "configs/models.yaml"
    generation_config: str = "configs/generation.yaml"
    force_local_storage: bool = True

    # Cosmos 3 Super (video generation NIM)
    cosmos_base_url: str = "http://localhost:8001"
    cosmos_api_key: str | None = None

    # Nemotron Omni 30B-A3B (planner / multimodal LLM — OpenAI-compatible)
    nemotron_base_url: str = "http://localhost:8002/v1"
    nemotron_api_key: str = "not-needed"
    nemotron_model: str = "nemotron-omni-30b-a3b"

    # Qwen VL 8B (video reasoning / segment eval — OpenAI-compatible)
    qwen_vl_base_url: str = "http://localhost:8003/v1"
    qwen_vl_api_key: str = "not-needed"
    qwen_vl_model: str = "qwen-vl-8b"

    # Legacy cloud (optional)
    fal_key: str | None = None
    replicate_api_token: str | None = None


def get_settings() -> Settings:
    s = Settings()
    if not s.fal_key:
        object.__setattr__(s, "fal_key", os.getenv("FAL_KEY") or os.getenv("UVG_FAL_KEY"))
    if not s.replicate_api_token:
        object.__setattr__(
            s,
            "replicate_api_token",
            os.getenv("REPLICATE_API_TOKEN") or os.getenv("UVG_REPLICATE_API_TOKEN"),
        )
    if os.getenv("COSMOS_BASE_URL"):
        object.__setattr__(s, "cosmos_base_url", os.getenv("COSMOS_BASE_URL"))
    if os.getenv("NEMOTRON_BASE_URL"):
        object.__setattr__(s, "nemotron_base_url", os.getenv("NEMOTRON_BASE_URL"))
    if os.getenv("QWEN_VL_BASE_URL"):
        object.__setattr__(s, "qwen_vl_base_url", os.getenv("QWEN_VL_BASE_URL"))
    # Force local artifact root under data_dir
    os.environ.setdefault("UVG_FORCE_LOCAL_STORAGE", "true" if s.force_local_storage else "false")
    os.environ.setdefault("UVG_LOCAL_ARTIFACT_ROOT", str(os.path.join(s.data_dir, "artifacts")))
    os.environ.setdefault("UVG_JOB_MIRROR_DIR", str(os.path.join(s.data_dir, "jobs")))
    return s
