export type Health = {
  status: string;
  chunks: number;
  store: string;
  offline_default: boolean;
};

export type IngestResponse = {
  documents: number;
  chunks: number;
  sources: string[];
};

export type TraceEvent = {
  name: string;
  timestamp: string;
  payload: Record<string, unknown>;
};

export type Citation = {
  chunk_id: string;
  source: string;
  text: string;
  score: number;
  metadata: Record<string, unknown>;
};

export type QueryResponse = {
  answer: string;
  citations: Citation[];
  traces: TraceEvent[];
};

export type EvalRun = {
  run_id: string;
  status: "completed" | "failed";
  total_cases: number;
  metrics: Record<string, number>;
  cases: Array<{
    question: string;
    expected_source: string;
    context_hit: boolean;
    retrieval_score: number;
    answer_overlap: number;
  }>;
  report_paths: Record<string, string>;
  error?: string | null;
};

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init
  });
  if (!response.ok) {
    const body = await response.text();
    let parsed: { detail?: unknown; error?: unknown } | null = null;
    try {
      parsed = JSON.parse(body) as { detail?: unknown; error?: unknown };
    } catch {
      parsed = null;
    }
    const detail = parsed?.detail ?? parsed?.error;
    if (typeof detail === "string") {
      throw new Error(detail);
    }
    if (Array.isArray(detail)) {
      throw new Error(detail.map((item) => JSON.stringify(item)).join("; "));
    }
    throw new Error(body || `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  health: () => request<Health>("/health"),
  ingestSample: () => request<IngestResponse>("/documents/ingest-sample", { method: "POST" }),
  ingestInline: (text: string) =>
    request<IngestResponse>("/documents/ingest", {
      method: "POST",
      body: JSON.stringify({ texts: [text], paths: [], metadata: { source: "ui" } })
    }),
  query: (question: string, topK: number) =>
    request<QueryResponse>("/query", {
      method: "POST",
      body: JSON.stringify({ question, top_k: topK, include_traces: true })
    }),
  runEval: () =>
    request<EvalRun>("/eval/runs", {
      method: "POST",
      body: JSON.stringify({ dataset_path: "data/eval_sets/sample_qa.jsonl", top_k: 5, include_ragas: false })
    })
};
