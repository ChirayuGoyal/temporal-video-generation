import { FormEvent, useEffect, useMemo, useState } from "react";

type Segment = {
  segment_id: string;
  status: string;
  attempt: number;
  artifact_uri?: string | null;
  last_frame_uri?: string | null;
  error?: string | null;
};

type Job = {
  job_id: string;
  status: string;
  prompt?: string;
  duration_seconds?: number;
  progress: {
    segments_total?: number;
    segments_done?: number;
    percent?: number;
    current_segment_id?: string | null;
  };
  segments: Segment[];
  final_video_uri?: string | null;
  error?: string | null;
  dry_run?: boolean;
};

type Model = {
  id: string;
  provider: string;
  max_duration: number;
  notes?: string;
};

const API = import.meta.env.VITE_API_BASE || "";

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(text || res.statusText);
  }
  return res.json();
}

export default function App() {
  const [prompt, setPrompt] = useState(
    "A whimsical product ad: a glass bottle of sparkling water on a sunlit kitchen counter, soft camera push-in"
  );
  const [duration, setDuration] = useState(10);
  const [modelId, setModelId] = useState("cosmos3_super");
  const [dryRun, setDryRun] = useState(false);
  const [models, setModels] = useState<Model[]>([]);
  const [jobId, setJobId] = useState<string | null>(null);
  const [job, setJob] = useState<Job | null>(null);
  const [artifacts, setArtifacts] = useState<any>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api<Model[]>("/v1/models")
      .then(setModels)
      .catch(() => setModels([{ id: "mock", provider: "mock", max_duration: 5 }]));
  }, []);

  useEffect(() => {
    if (!jobId) return;
    let alive = true;
    const tick = async () => {
      try {
        const j = await api<Job>(`/v1/videos/${jobId}`);
        if (!alive) return;
        setJob(j);
        if (["completed", "failed", "cancelled"].includes(j.status)) {
          const arts = await api(`/v1/videos/${jobId}/artifacts`);
          if (alive) setArtifacts(arts);
          return;
        }
      } catch (e: any) {
        if (alive) setError(e.message);
      }
      if (alive) window.setTimeout(tick, 2000);
    };
    tick();
    return () => {
      alive = false;
    };
  }, [jobId]);

  const percent = useMemo(() => job?.progress?.percent ?? 0, [job]);

  async function onSubmit(e: FormEvent) {
    e.preventDefault();
    setError(null);
    setBusy(true);
    setArtifacts(null);
    setJob(null);
    try {
      const created = await api<{ job_id: string }>("/v1/videos", {
        method: "POST",
        body: JSON.stringify({
          prompt,
          duration_seconds: duration,
          model_id: modelId,
          dry_run: dryRun,
          strategy: "agentic",
        }),
      });
      setJobId(created.job_id);
    } catch (err: any) {
      setError(err.message || String(err));
    } finally {
      setBusy(false);
    }
  }

  async function repair(segmentId: string) {
    if (!jobId) return;
    await api(`/v1/videos/${jobId}/segments/${segmentId}/repair`, {
      method: "POST",
      body: JSON.stringify({ reason: "user flagged" }),
    });
  }

  async function cancel() {
    if (!jobId) return;
    await api(`/v1/videos/${jobId}/cancel`, { method: "POST" });
  }

  return (
    <div className="app">
      <h1 className="brand">UVG</h1>
      <p className="lede">
        Long-horizon video generation as a background pipeline. Plan segments, carry continuity
        anchors, and track every job by ID.
      </p>

      <form className="panel" onSubmit={onSubmit}>
        <label htmlFor="prompt">Prompt</label>
        <textarea id="prompt" value={prompt} onChange={(e) => setPrompt(e.target.value)} required />

        <div className="row">
          <div>
            <label htmlFor="duration">Duration (seconds)</label>
            <input
              id="duration"
              type="number"
              min={2}
              max={300}
              value={duration}
              onChange={(e) => setDuration(Number(e.target.value))}
            />
          </div>
          <div>
            <label htmlFor="model">Model</label>
            <select id="model" value={modelId} onChange={(e) => setModelId(e.target.value)}>
              {models.map((m) => (
                <option key={m.id} value={m.id}>
                  {m.id} ({m.provider})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="dry">Mode</label>
            <select
              id="dry"
              value={dryRun ? "dry" : "live"}
              onChange={(e) => setDryRun(e.target.value === "dry")}
            >
              <option value="dry">Dry-run (mock)</option>
              <option value="live">Live cloud APIs</option>
            </select>
          </div>
        </div>

        <div className="actions">
          <button type="submit" disabled={busy}>
            {busy ? "Starting…" : "Generate video"}
          </button>
          {jobId && job && !["completed", "failed", "cancelled"].includes(job.status) && (
            <button type="button" className="secondary" onClick={cancel}>
              Cancel job
            </button>
          )}
        </div>
        {error && <p className="error">{error}</p>}
      </form>

      {jobId && (
        <section className="panel" style={{ marginTop: "2rem" }}>
          <div className="job-meta">
            <span className="job-id">{jobId}</span>
            <span className={`status ${job?.status || ""}`}>{job?.status || "queued"}</span>
            {job?.dry_run && <span className="status">dry-run</span>}
          </div>
          <div className="bar">
            <span style={{ width: `${percent}%` }} />
          </div>

          <div className="timeline">
            {(job?.segments || []).map((s) => (
              <div key={s.segment_id} className={`seg ${s.status}`}>
                <span className="dot" />
                <div>
                  <div>{s.segment_id}</div>
                  <small>
                    {s.status}
                    {s.attempt ? ` · attempt ${s.attempt}` : ""}
                    {s.error ? ` · ${s.error}` : ""}
                  </small>
                </div>
                <button type="button" className="secondary" onClick={() => repair(s.segment_id)}>
                  Regenerate
                </button>
              </div>
            ))}
          </div>

          {(artifacts?.final_video_presigned || job?.final_video_uri) && (
            <div className="preview">
              <label>Final video</label>
              <video
                controls
                src={artifacts?.final_video_presigned || job?.final_video_uri || undefined}
              />
            </div>
          )}
        </section>
      )}
    </div>
  );
}
