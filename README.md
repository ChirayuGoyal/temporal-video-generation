# Universal Video Generation (UVG)

Long-horizon video pipeline with **Temporal JobIDs**, local disk state (MVP), and your GPU model stack:

| Role | Model | Endpoint env |
|------|--------|--------------|
| Video generation | **Cosmos 3 Super** | `UVG_COSMOS_BASE_URL` (NIM `/v1/infer`) |
| Temporal planning | **Nemotron Omni 30B-A3B** | `UVG_NEMOTRON_BASE_URL` (OpenAI-compatible) |
| Segment reasoning | **Qwen VL 8B** | `UVG_QWEN_VL_BASE_URL` (OpenAI-compatible) |

App jobs + artifacts live under `./data/` (JSON + files). No MinIO / app Postgres. Temporal still uses Postgres for its own workflow history only.

See [REPORT.md](REPORT.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Server deploy

```bash
cp .env.example .env
# Point URLs at your Cosmos / Nemotron / Qwen servers
mkdir -p data
docker compose up --build -d
```

| Service | Port |
|---------|------|
| API | 8000 |
| Web UI | 5173 |
| Temporal UI | 8080 |

### Create a job

```bash
curl -X POST http://<host>:8000/v1/videos \
  -H "content-type: application/json" \
  -d '{"prompt":"A bottle on a sunlit counter","duration_seconds":10,"model_id":"cosmos3_super","strategy":"fixed"}'
```

## Agentic planning (default)

Nemotron Omni runs a **VideoGen-of-Thought** multi-step plan (outline → cinematic shots → self-validate → StateAgent world-state seed).  
During generation, a **CoTriSyGen closed loop** runs after each segment: Qwen VL observes the end frame → Nemotron updates world memory → Nemotron rewrites the next prompt.  
Cosmos Super generates each segment (T2V then I2V with last-frame anchors).

```bash
curl -X POST http://<host>:8000/v1/videos \
  -H "content-type: application/json" \
  -d '{"prompt":"60s whimsical product ad","duration_seconds":60,"strategy":"agentic"}'
```

Use `"strategy":"fixed"` only to skip agentic planning.

Poll: `GET /v1/videos/{job_id}` — JobID = Temporal workflow ID.  
Artifacts: `data/artifacts/jobs/<job_id>/…`  
Job JSON: `data/jobs/<job_id>.json`

### Dry-run without GPUs

```
UVG_DRY_RUN=true
UVG_DEFAULT_MODEL=mock
```

## Model wiring

1. **Cosmos 3 Super** — T2V (first segment) then I2V (continuity via last frame) through `POST {COSMOS}/v1/infer`, decode `b64_video`.
2. **Nemotron Omni** — when `strategy=adaptive`, plans shot boundaries + prompts; falls back to fixed chunking if unreachable.
3. **Qwen VL 8B** — after each segment, judges continuity/prompt adherence from end frames; soft-fails open if the service is down.

## Config

- [`configs/models.yaml`](configs/models.yaml)
- [`configs/generation.yaml`](configs/generation.yaml)
- [`.env.example`](.env.example)
