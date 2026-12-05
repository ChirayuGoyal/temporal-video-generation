"""In-process dry-run pipeline (no Temporal/MinIO) for local verification."""

from __future__ import annotations

import argparse
import asyncio
import os
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("UVG_MODELS_CONFIG", str(ROOT / "configs" / "models.yaml"))
os.environ.setdefault("UVG_GENERATION_CONFIG", str(ROOT / "configs" / "generation.yaml"))
os.environ.setdefault("UVG_CONFIG_ROOT", str(ROOT))
os.environ["UVG_DRY_RUN"] = "true"
os.environ["UVG_FORCE_LOCAL_STORAGE"] = "true"


async def run(prompt: str, duration: float, out: Path) -> Path:
    from uvg_adapters.base import GenerateRequest
    from uvg_adapters.factory import get_adapter
    from uvg_core.assembly import assemble_clips
    from uvg_core.config import load_models_config
    from uvg_core.continuity import extract_last_frame
    from uvg_core.ir import VideoIntent
    from uvg_core.planner import plan_video

    job_id = f"local_{uuid4().hex[:8]}"
    ir = plan_video(job_id, VideoIntent(prompt=prompt, duration_seconds=duration, model_id="mock"), dry_run=True)
    models = load_models_config()
    adapter = get_adapter("mock")
    clips: list[Path] = []
    anchor: str | None = None

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        for seg in ir.all_segments():
            model = models.get("mock")
            req = GenerateRequest(
                prompt=seg.prompt,
                mode=seg.mode,
                model_id="mock",
                endpoint=model.endpoint,
                duration_seconds=seg.duration_seconds,
                fps=model.fps,
                image_path=anchor,
                seed=seg.seed,
            )
            result = await adapter.generate(req)
            clip = td_path / f"{seg.id}.mp4"
            shutil.copyfile(result.local_video_path, clip)
            clips.append(clip)
            frame = td_path / f"{seg.id}.png"
            extract_last_frame(clip, frame)
            anchor = str(frame)

        out.parent.mkdir(parents=True, exist_ok=True)
        assemble_clips(clips, out, fps=24, method="hard_cut")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Local UVG dry-run without Temporal")
    parser.add_argument("--prompt", default="A cat walks through a sunny kitchen")
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--out", default="artifacts/local_final.mp4")
    args = parser.parse_args()
    path = asyncio.run(run(args.prompt, args.duration, Path(args.out)))
    print(f"Wrote {path.resolve()}")


if __name__ == "__main__":
    main()
