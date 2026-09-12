"""Pytest path/bootstrap for local package imports."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGES = [
    ROOT / "packages" / "uvg_core" / "src",
    ROOT / "packages" / "uvg_adapters" / "src",
    ROOT / "packages" / "uvg_worker" / "src",
    ROOT / "packages" / "uvg_api" / "src",
    ROOT / "packages" / "uvg_sdk" / "src",
]
for p in PACKAGES:
    sys.path.insert(0, str(p))

os.environ.setdefault("UVG_MODELS_CONFIG", str(ROOT / "configs" / "models.yaml"))
os.environ.setdefault("UVG_GENERATION_CONFIG", str(ROOT / "configs" / "generation.yaml"))
os.environ.setdefault("UVG_CONFIG_ROOT", str(ROOT))
os.environ.setdefault("UVG_FORCE_LOCAL_STORAGE", "true")
os.environ.setdefault("UVG_DRY_RUN", "true")
