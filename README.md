# Universal Video Generation (UVG)

Long-horizon video pipeline with **Temporal JobIDs**, local disk state, and your GPU model stack.

| Role | Model | `config.json` key |
|------|--------|-------------------|
| Video generation | **Cosmos 3 Super** | `cosmos.base_url` |
| Temporal planning | **Nemotron Omni 30B-A3B** | `nemotron.base_url` |
| Segment reasoning | **Qwen VL 8B** | `qwen_vl.base_url` |

App jobs + artifacts live under `./data/`. See [REPORT.md](REPORT.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

## Config

All runtime settings live in **[`config.json`](config.json)** (template: [`config.example.json`](config.example.json)).

```bash
cp config.example.json config.json
# edit cosmos / nemotron / qwen_vl URLs and keys
```

For Docker Compose, use [`config.docker.json`](config.docker.json) (Temporal host + `host.docker.internal` model URLs):

```bash
cp config.docker.json config.json
docker compose up --build -d
```

Override path with `UVG_CONFIG_JSON=/path/to/config.json` if needed.

## Server deploy

```bash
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
  -d '{"prompt":"A bottle on a sunlit counter","duration_seconds":10,"strategy":"agentic"}'
```

## Agentic planning (default)

Nemotron Omni runs a **VideoGen-of-Thought** multi-step plan.  
Closed loop after each segment: Qwen VL observes → Nemotron updates world state → next prompt refined.  
Cosmos Super generates segments (T2V then I2V).

Poll: `GET /v1/videos/{job_id}`  
Artifacts: `data/artifacts/jobs/<job_id>/…`  
Jobs: `data/jobs/<job_id>.json`

### Dry-run without GPUs

In `config.json`:

```json
"default_model": "mock",
"dry_run": true
```

## Also

- [`configs/models.yaml`](configs/models.yaml) — model registry
- [`configs/generation.yaml`](configs/generation.yaml) — chunking / continuity / repair
