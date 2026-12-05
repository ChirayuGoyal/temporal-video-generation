"""Mock adapter generation + assembly smoke tests (requires ffmpeg)."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("UVG_MODELS_CONFIG", str(ROOT / "configs" / "models.yaml"))
os.environ.setdefault("UVG_GENERATION_CONFIG", str(ROOT / "configs" / "generation.yaml"))
os.environ.setdefault("UVG_CONFIG_ROOT", str(ROOT))
os.environ["UVG_DRY_RUN"] = "true"

ffmpeg = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(ffmpeg is None, reason="ffmpeg not installed")


@pytest.mark.asyncio
async def test_mock_adapter_generates_video(tmp_path: Path):
    from uvg_adapters.base import GenerateRequest
    from uvg_adapters.mock import MockAdapter

    adapter = MockAdapter(work_dir=tmp_path / "mock")
    result = await adapter.generate(
        GenerateRequest(
            prompt="test scene",
            mode="t2v",
            model_id="mock",
            endpoint="mock://generate",
            duration_seconds=2.0,
            fps=8,
            seed=1,
        )
    )
    assert Path(result.local_video_path).exists()
    assert Path(result.local_video_path).stat().st_size > 500


@pytest.mark.asyncio
async def test_continuity_chain_and_assemble(tmp_path: Path):
    from uvg_adapters.base import GenerateRequest
    from uvg_adapters.mock import MockAdapter
    from uvg_core.assembly import assemble_clips
    from uvg_core.continuity import extract_last_frame

    adapter = MockAdapter(work_dir=tmp_path / "mock")
    first = await adapter.generate(
        GenerateRequest(
            prompt="seg1",
            mode="t2v",
            model_id="mock",
            endpoint="mock://generate",
            duration_seconds=2.0,
            fps=8,
            seed=10,
        )
    )
    frame = tmp_path / "last.png"
    extract_last_frame(first.local_video_path, frame)
    second = await adapter.generate(
        GenerateRequest(
            prompt="seg2",
            mode="i2v",
            model_id="mock",
            endpoint="mock://generate",
            duration_seconds=2.0,
            fps=8,
            image_path=str(frame),
            seed=11,
        )
    )
    out = tmp_path / "final.mp4"
    result = assemble_clips(
        [first.local_video_path, second.local_video_path],
        out,
        fps=8,
        method="hard_cut",
    )
    assert Path(result.final_video_uri).exists()
    assert result.segment_count == 2
