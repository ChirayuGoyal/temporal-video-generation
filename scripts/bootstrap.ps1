# Install editable packages then run unit tests.
# Usage: powershell -File scripts/bootstrap.ps1

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot\..

if (-not (Test-Path .venv)) {
  python -m venv .venv
}

.\.venv\Scripts\python -m pip install -U pip
.\.venv\Scripts\pip install -e packages/uvg_core -e packages/uvg_adapters -e packages/uvg_worker -e packages/uvg_api -e packages/uvg_sdk
.\.venv\Scripts\pip install pytest pytest-asyncio

$env:UVG_MODELS_CONFIG = (Resolve-Path configs\models.yaml)
$env:UVG_GENERATION_CONFIG = (Resolve-Path configs\generation.yaml)
$env:UVG_CONFIG_ROOT = (Resolve-Path .)
$env:UVG_FORCE_LOCAL_STORAGE = "true"
$env:UVG_DRY_RUN = "true"

.\.venv\Scripts\pytest tests -q
