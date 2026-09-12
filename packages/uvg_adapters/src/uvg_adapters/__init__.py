"""Model adapters for segment generation."""

from uvg_adapters.base import GenerateRequest, GenerateResult, ModelAdapter
from uvg_adapters.factory import get_adapter

__all__ = ["GenerateRequest", "GenerateResult", "ModelAdapter", "get_adapter"]
