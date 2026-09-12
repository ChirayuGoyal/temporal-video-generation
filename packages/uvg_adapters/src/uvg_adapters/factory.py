"""Adapter factory."""

from __future__ import annotations

from uvg_adapters.base import ModelAdapter
from uvg_adapters.cosmos import CosmosAdapter
from uvg_adapters.fal import FalAdapter
from uvg_adapters.mock import MockAdapter
from uvg_adapters.replicate import ReplicateAdapter
from uvg_core.config import ModelSpec, load_models_config
from uvg_core.settings import get_settings


def get_adapter(model_id: str | None = None, *, provider: str | None = None) -> ModelAdapter:
    settings = get_settings()
    models = load_models_config(settings.models_config)

    mid = model_id or settings.default_model
    if settings.dry_run or mid == "mock":
        return MockAdapter()

    if mid:
        spec: ModelSpec = models.get(mid)
        provider = provider or spec.provider
    provider = provider or "cosmos"

    if provider == "mock":
        return MockAdapter()
    if provider == "cosmos":
        return CosmosAdapter(base_url=settings.cosmos_base_url, api_key=settings.cosmos_api_key)
    if provider == "fal":
        return FalAdapter(api_key=settings.fal_key)
    if provider == "replicate":
        return ReplicateAdapter(api_token=settings.replicate_api_token)
    raise ValueError(f"Unsupported provider: {provider}")
