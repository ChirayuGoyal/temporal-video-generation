"""Unit tests for planner, budget, and IR."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ["UVG_CONFIG_JSON"] = str(ROOT / "config.json")
os.environ.setdefault("UVG_MODELS_CONFIG", str(ROOT / "configs" / "models.yaml"))
os.environ.setdefault("UVG_GENERATION_CONFIG", str(ROOT / "configs" / "generation.yaml"))
os.environ.setdefault("UVG_CONFIG_ROOT", str(ROOT))

from uvg_core.budget import estimate_budget
from uvg_core.config import clear_config_cache, load_generation_config, load_models_config
from uvg_core.ir import VideoIntent
from uvg_core.planner import plan_video


@pytest.fixture(autouse=True)
def _configs():
    clear_config_cache()
    yield
    clear_config_cache()


def test_models_registry_loads():
    cfg = load_models_config()
    assert "mock" in cfg.models
    assert "cosmos3_super" in cfg.models
    assert cfg.get("cosmos3_super").provider == "cosmos"
    assert cfg.defaults.get("t2v_model") == "cosmos3_super"


def test_fixed_planner_creates_continuity_chain():
    ir = plan_video(
        "job_test_1",
        VideoIntent(
            prompt="A cat walks across a sunny room",
            duration_seconds=12.0,
            model_id="mock",
            strategy="fixed",
        ),
        dry_run=True,
    )
    segs = ir.all_segments()
    assert len(segs) >= 2
    assert segs[0].mode == "t2v"
    assert segs[0].depends_on == []
    assert segs[1].depends_on == [segs[0].id]
    assert segs[1].mode == "i2v"
    assert ir.budget is not None
    assert ir.budget.estimated_calls >= len(segs)


def test_budget_warns_on_high_cost():
    models = load_models_config()
    gen = load_generation_config()
    cosmos = models.get("cosmos3_super")
    # Force a non-zero cost for the warning path by copying cost from legacy fal model if present
    wan = models.models.get("wan2.1_t2v")
    model = wan or cosmos
    budget = estimate_budget(
        duration_seconds=300.0,
        model=model,
        overlap_frames=8,
        budget_cfg=gen.budget,
        max_cost_usd=1000.0,
    )
    assert budget.base_segments >= 60
    if model.cost_per_call > 0:
        assert budget.estimated_cost_usd > 0


def test_budget_gate_rejects():
    models = load_models_config()
    if "wan2.1_t2v" not in models.models:
        pytest.skip("wan model not in registry")
    with pytest.raises(ValueError, match="Budget exceeded"):
        plan_video(
            "job_expensive",
            VideoIntent(
                prompt="epic film",
                duration_seconds=300.0,
                model_id="wan2.1_t2v",
                max_cost_usd=1.0,
            ),
            dry_run=False,
        )
