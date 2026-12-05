# Architecture

Agentic long-horizon video generation with **local storage**. Models:

| Role | Model |
|------|--------|
| Story / temporal planning / state prediction / prompt rewrite | **Nemotron Omni 30B-A3B** |
| Segment generation (T2V / I2V) | **Cosmos 3 Super** |
| Visual observation + continuity judge | **Qwen VL 8B** |

## Research-aligned pipeline

```
User Intent
  → Nemotron agentic storyboard (VGoT: outline → cinematic shots → self-validate → seed world state)
  → Video IR (Video → Scene → Shot → Generation Segment) + dependency DAG
  → Temporal scheduler (JobID)
  → Cosmos segment generate (first-frame I2V continuity)
  → Qwen VL evaluate
  → Closed loop (CoTriSyGen/StateAgent): Qwen observes end frame → Nemotron updates world state
       → Nemotron refines next segment prompt
  → Assemble (local ffmpeg) → data/artifacts
```

All runtime settings live in **config.json** (not `.env`).

## Storage (MVP)

- Jobs: `data/jobs/<job_id>.json`
- Artifacts / anchors: `data/artifacts/**`
- Temporal uses its own Postgres only for workflow durability

## Strategies

- `agentic` (default): full Nemotron multi-step plan + closed loop
- `adaptive`: same agentic path
- `fixed`: even model-window chunks (fallback / dry-run)
