"""Load runtime settings from config.json (not .env)."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field


def _resolve_config_path() -> Path:
    """Locate config.json via UVG_CONFIG_JSON, UVG_CONFIG_ROOT, or walk-up from cwd."""
    explicit = os.getenv("UVG_CONFIG_JSON")
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"UVG_CONFIG_JSON not found: {explicit}")

    candidates = [
        Path.cwd() / "config.json",
        Path(os.getenv("UVG_CONFIG_ROOT", ".")) / "config.json",
    ]
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        candidates.append(parent / "config.json")
        if parent.name == "Temporal_Video_Generation" or (parent / "configs" / "models.yaml").exists():
            break

    for c in candidates:
        if c.is_file():
            return c.resolve()

    # Fall back to example template next to this package's repo root
    example = Path.cwd() / "config.example.json"
    if example.is_file():
        return example.resolve()
    raise FileNotFoundError(
        "config.json not found. Copy config.example.json to config.json and edit endpoints."
    )


class Settings(BaseModel):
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
    config_root: str = "."
    force_local_storage: bool = True

    cosmos_base_url: str = "http://localhost:8001"
    cosmos_api_key: str | None = None

    nemotron_base_url: str = "http://localhost:8002/v1"
    nemotron_api_key: str = "not-needed"
    nemotron_model: str = "nemotron-omni-30b-a3b"

    qwen_vl_base_url: str = "http://localhost:8003/v1"
    qwen_vl_api_key: str = "not-needed"
    qwen_vl_model: str = "qwen-vl-8b"

    fal_key: str | None = None
    replicate_api_token: str | None = None

    config_path: str | None = Field(default=None, exclude=True)


def _from_json(raw: dict[str, Any], config_path: Path) -> Settings:
    temporal = raw.get("temporal") or {}
    cosmos = raw.get("cosmos") or {}
    nemotron = raw.get("nemotron") or {}
    qwen = raw.get("qwen_vl") or {}

    return Settings(
        api_host=raw.get("api_host", "0.0.0.0"),
        api_port=int(raw.get("api_port", 8000)),
        data_dir=raw.get("data_dir", "data"),
        force_local_storage=bool(raw.get("force_local_storage", True)),
        config_root=raw.get("config_root", str(config_path.parent)),
        models_config=raw.get("models_config", "configs/models.yaml"),
        generation_config=raw.get("generation_config", "configs/generation.yaml"),
        default_model=raw.get("default_model", "cosmos3_super"),
        dry_run=bool(raw.get("dry_run", False)),
        temporal_host=temporal.get("host", raw.get("temporal_host", "localhost:7233")),
        temporal_namespace=temporal.get("namespace", raw.get("temporal_namespace", "default")),
        task_queue=temporal.get("task_queue", raw.get("task_queue", "uvg-video-generation")),
        cosmos_base_url=cosmos.get("base_url", raw.get("cosmos_base_url", "http://localhost:8001")),
        cosmos_api_key=cosmos.get("api_key") or raw.get("cosmos_api_key") or None,
        nemotron_base_url=nemotron.get("base_url", raw.get("nemotron_base_url", "http://localhost:8002/v1")),
        nemotron_api_key=nemotron.get("api_key", raw.get("nemotron_api_key", "not-needed")),
        nemotron_model=nemotron.get("model", raw.get("nemotron_model", "nemotron-omni-30b-a3b")),
        qwen_vl_base_url=qwen.get("base_url", raw.get("qwen_vl_base_url", "http://localhost:8003/v1")),
        qwen_vl_api_key=qwen.get("api_key", raw.get("qwen_vl_api_key", "not-needed")),
        qwen_vl_model=qwen.get("model", raw.get("qwen_vl_model", "qwen-vl-8b")),
        fal_key=raw.get("fal_key") or None,
        replicate_api_token=raw.get("replicate_api_token") or None,
        config_path=str(config_path),
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    path = _resolve_config_path()
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"config.json must be an object: {path}")
    s = _from_json(raw, path)

    # Align path-based YAML loaders / local storage helpers
    os.environ.setdefault("UVG_CONFIG_ROOT", s.config_root)
    os.environ.setdefault("UVG_MODELS_CONFIG", s.models_config)
    os.environ.setdefault("UVG_GENERATION_CONFIG", s.generation_config)
    os.environ.setdefault("UVG_FORCE_LOCAL_STORAGE", "true" if s.force_local_storage else "false")
    os.environ.setdefault("UVG_LOCAL_ARTIFACT_ROOT", str(Path(s.data_dir) / "artifacts"))
    os.environ.setdefault("UVG_JOB_MIRROR_DIR", str(Path(s.data_dir) / "jobs"))
    os.environ.setdefault("UVG_DATA_DIR", s.data_dir)
    return s


def clear_settings_cache() -> None:
    get_settings.cache_clear()


def reload_settings() -> Settings:
    clear_settings_cache()
    return get_settings()
