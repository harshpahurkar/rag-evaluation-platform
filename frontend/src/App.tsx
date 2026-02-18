import {
  Activity,
  Beaker,
  BrainCircuit,
  Database,
  FileSearch,
  FlaskConical,
  Gauge,
  Loader2,
  MessageSquareText,
  PanelRightOpen,
  SearchCheck,
  ShieldCheck,
  Sparkles,
  X
} from "lucide-react";
import { useEffect, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, EvalRun, IngestResponse, QueryResponse, TraceEvent } from "./api";

const nav = [
  { id: "workbench", label: "Add docs", icon: Database },
  { id: "ask", label: "Ask question", icon: MessageSquareText },
  { id: "scores", label: "See scores", icon: SearchCheck },
  { id: "eval", label: "Run eval", icon: FlaskConical },
  { id: "traces", label: "Inspect traces", icon: PanelRightOpen }
];
const navIds = nav.map((item) => item.id);

function formatNumber(value: number | undefined) {
  if (value === undefined || Number.isNaN(value)) return "0";
  return value.toFixed(value > 1 ? 0 : 3);
}

function getTrace(traces: TraceEvent[] | undefined, name: string) {
  return traces?.find((trace) => trace.name === name);
}

function sourceFile(source: string) {
  return source.split(/[\\/]/).pop() ?? source;
}

function scoreClass(value: number) {
  if (value >= 0.7) return "score-cell score-high";
  if (value < 0.3) return "score-cell score-low";
  return "score-cell score-mid";
}

function useActiveSection(ids: string[]) {
  const [active, setActive] = useState(ids[0]);

  useEffect(() => {
    const observer = new IntersectionObserver(
      (entries) => {
        const visible = entries
          .filter((entry) => entry.isIntersecting)
          .sort((left, right) => right.intersectionRatio - left.intersectionRatio)[0];
        if (visible?.target.id) {
          setActive(visible.target.id);
        }
      },
      { rootMargin: "-18% 0px -68% 0px", threshold: [0.1, 0.35, 0.6] }
    );

    ids.forEach((id) => {
      const element = document.getElementById(id);
      if (element) observer.observe(element);
    });

    return () => observer.disconnect();
  }, [ids]);

  return active;
}

function retrievalRows(result?: QueryResponse) {
  const hybrid = (getTrace(result?.traces, "retrieval.hybrid")?.payload.results ?? []) as Array<Record<string, unknown>>;
  const reranked = (getTrace(result?.traces, "retrieval.reranked")?.payload.results ?? []) as Array<Record<string, unknown>>;
  return hybrid.map((row, index) => {
    const rerank = reranked.find((item) => item.chunk_id === row.chunk_id);
    return {
      rank: index + 1,
      chunk_id: String(row.chunk_id),
      source: String(row.source),
      vector_score: Number(row.vector_score ?? 0),
      lexical_score: Number(row.lexical_score ?? 0),
      hybrid_score: Number(row.hybrid_score ?? 0),
      rerank_score: Number(rerank?.score ?? 0)
    };
  });
}

function StatCard({
  label,
  value,
  detail,
  icon: Icon
}: {
  label: string;
  value: string;
  detail: string;
  icon: typeof Activity;
}) {
  return (
    <section className="metric-card">
      <div className="metric-icon">
        <Icon size={18} />
      </div>
      <div>
        <p>{label}</p>
        <strong>{value}</strong>
        <span>{detail}</span>
      </div>
    </section>
  );
}

function SkeletonCard() {
  return (
    <section className="metric-card skeleton-card" aria-label="Loading status">
      <span className="skeleton skeleton-icon" />
      <div>
        <span className="skeleton skeleton-line short" />
        <span className="skeleton skeleton-line large" />
        <span className="skeleton skeleton-line" />
      </div>
    </section>
  );
}

function JsonPanel({ title, value }: { title: string; value: unknown }) {
  return (
    <section className="json-panel">
      <div className="panel-title">{title}</div>
      <pre>{JSON.stringify(value, null, 2)}</pre>
    </section>
  );
}

export default function App() {
  const queryClient = useQueryClient();
  const [traceDrawerOpen, setTraceDrawerOpen] = useState(false);
  const [guideVisible, setGuideVisible] = useState(() => localStorage.getItem("contextcheck:start-guide") !== "hidden");
  const activeSection = useActiveSection(navIds);

  function dismissGuide() {
    localStorage.setItem("contextcheck:start-guide", "hidden");
    setGuideVisible(false);
  }

  const health = useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 5000 });

  const ingestSample = useMutation({
    mutationFn: api.ingestSample,
    onSuccess: () => {
      dismissGuide();
      queryClient.invalidateQueries({ queryKey: ["health"] });
    }
  });
  const ingestInline = useMutation({
    mutationFn: api.ingestInline,
    onSuccess: () => {
      dismissGuide();
      queryClient.invalidateQueries({ queryKey: ["health"] });
    }
  });
  const ask = useMutation({ mutationFn: ({ question, topK }: { question: string; topK: number }) => api.query(question, topK) });
  const evalRun = useMutation({ mutationFn: api.runEval });

  const rows = retrievalRows(ask.data);
  const chunkCount = health.data?.chunks ?? 0;
  const firstLoad = health.isPending && !health.data && !ask.data && !evalRun.data;
  const hitCount = evalRun.data?.cases.filter((item) => item.context_hit).length ?? 0;
  const evalChart = evalRun.data
    ? [
        { name: "Context hits", value: hitCount },
        { name: "Misses", value: Math.max(evalRun.data.total_cases - hitCount, 0) }
      ]
    : [];

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div className="brand-mark">
          <div className="brand-icon">
            <Beaker size={22} />
          </div>
          <div>
            <p>ContextCheck</p>
            <h1>Lab</h1>
          </div>
        </div>
        <nav>
          {nav.map((item) => (
            <a href={`#${item.id}`} key={item.id} className={activeSection === item.id ? "active" : undefined}>
              <item.icon size={17} />
              {item.label}
            </a>
          ))}
        </nav>
        <div className="sidebar-card">
          <ShieldCheck size={18} />
          <span>Your RAG bot gave a wrong answer. This shows which chunk won, which score it won by, and where the pipeline went wrong.</span>
        </div>
      </aside>

      <section className="workspace">
        <header className="topbar">
          <div>
            <span className="eyebrow">Retrieval quality workbench</span>
            <h1>ContextCheck Lab</h1>
            <p>Your RAG bot gave a wrong answer. This shows which chunk won, why it won, and what to fix next.</p>
          </div>
          <div className="status-pill" data-testid="backend-status">
            <span className={health.data?.status === "ok" ? "dot ok" : "dot"} />
            {health.data?.store ?? "Connecting"}
          </div>
        </header>

        {guideVisible && chunkCount === 0 && (
          <section className="start-guide">
            <div>
              <span className="eyebrow">Start here</span>
              <h2>Debug one answer end to end</h2>
              <p>Ingest the sample docs, ask a question, then use the score table to see why the winning chunk beat the others.</p>
            </div>
            <button className="primary" onClick={() => ingestSample.mutate()} disabled={ingestSample.isPending}>
              {ingestSample.isPending ? <Loader2 className="spin" size={16} /> : <Database size={16} />}
              Ingest sample docs
            </button>
            <button className="icon-button" aria-label="Dismiss start guide" onClick={dismissGuide}>
              <X size={17} />
            </button>
          </section>
        )}

        <section className="metric-grid">
          {firstLoad ? (
            Array.from({ length: 4 }).map((_, index) => <SkeletonCard key={index} />)
          ) : (
            <>
              <StatCard
                icon={Database}
                label="Indexed chunks"
                value={chunkCount > 0 ? String(chunkCount) : "--"}
                detail={chunkCount > 0 ? `${chunkCount} chunks ready. Ask a question next.` : "Ingest documents to populate."}
              />
              <StatCard
                icon={SearchCheck}
                label="Retrieval rows"
                value={rows.length > 0 ? String(rows.length) : "--"}
                detail={rows.length > 0 ? "Score table explains the ranking." : "Ask a question to compare chunks."}
              />
              <StatCard
                icon={Gauge}
                label="Eval cases"
                value={evalRun.data ? String(evalRun.data.total_cases) : "--"}
                detail={evalRun.data ? "QA report written to disk." : "Run QA eval after retrieval works."}
              />
              <StatCard
                icon={Sparkles}
                label="Trace events"
                value={ask.data?.traces.length ? String(ask.data.traces.length) : "--"}
                detail={ask.data?.traces.length ? "Prompt, chunks, answer, Langfuse." : "Ask a question to record traces."}
              />
            </>
          )}
        </section>

        <section className="two-column" id="workbench">
          <section className="card panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">Workbench</span>
                <h2>Ingest evidence</h2>
              </div>
              <button className="primary" onClick={() => ingestSample.mutate()} disabled={ingestSample.isPending}>
                {ingestSample.isPending ? <Loader2 className="spin" size={16} /> : <Database size={16} />}
                Ingest sample docs
              </button>
            </div>
            <InlineIngest
              disabled={ingestInline.isPending}
              onSubmit={(text) => ingestInline.mutate(text)}
              result={ingestSample.data ?? ingestInline.data}
            />
          </section>

          <section className="card panel">
            <div className="section-heading">
              <div>
                <span className="eyebrow">Storage</span>
                <h2>Where your chunks live</h2>
              </div>
            </div>
            <p className="storage-copy">
              The lab starts in memory so a reviewer can demo it instantly. Flip the backend config to pgvector when you want the same hybrid search path backed by Postgres.
            </p>
            <div className="storage-grid">
              <span>Current store</span>
              <strong>{health.data?.store ?? "connecting"}</strong>
              <span>Service health</span>
              <strong>{health.data?.status ?? "unknown"}</strong>
              <span>Offline-safe demo</span>
              <strong>{health.data?.offline_default ? "enabled" : "disabled"}</strong>
              <span>Chunks indexed</span>
              <strong>{health.data?.chunks ?? 0}</strong>
            </div>
          </section>
        </section>

        <section className="card panel" id="ask">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Ask</span>
              <h2>Sourced answer console</h2>
            </div>
          </div>
          <AskForm disabled={ask.isPending} onAsk={(question, topK) => ask.mutate({ question, topK })} />
          {ask.isPending && <div className="loading-row"><Loader2 className="spin" size={18} /> Finding candidate chunks, reranking them, and building a sourced answer...</div>}
          {ask.error && <div className="alert error">{ask.error.message}</div>}
          {ask.data && <AnswerResult result={ask.data} />}
        </section>

        <section className="card panel" id="scores">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Why this chunk won</span>
              <h2>Retrieval score table</h2>
            </div>
          </div>
          {rows.length > 0 && <RetrievalStory rows={rows} />}
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Rank</th>
                  <th>Source</th>
                  <th>Vector</th>
                  <th>Lexical</th>
                  <th>Hybrid</th>
                  <th>Rerank</th>
                </tr>
              </thead>
              <tbody>
                {rows.length ? rows.map((row) => (
                  <tr key={row.chunk_id}>
                    <td>{row.rank}</td>
                    <td>{sourceFile(row.source)}</td>
                    <td className={scoreClass(row.vector_score)}>{formatNumber(row.vector_score)}</td>
                    <td className={scoreClass(row.lexical_score)}>{formatNumber(row.lexical_score)}</td>
                    <td className={scoreClass(row.hybrid_score)}>{formatNumber(row.hybrid_score)}</td>
                    <td className={scoreClass(row.rerank_score)}>{formatNumber(row.rerank_score)}</td>
                  </tr>
                )) : (
                  <tr>
                    <td colSpan={6}>
                      <div className="table-empty">Ask a question above. These columns will show every chunk the retrieval pipeline considered and exactly how it scored each one.</div>
                    </td>
                  </tr>
                )}
              </tbody>
            </table>
          </div>
        </section>

        <section className="card panel" id="eval">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Eval Center</span>
              <h2>50+ QA quality harness</h2>
            </div>
            <button className="primary" onClick={() => evalRun.mutate()} disabled={evalRun.isPending}>
              {evalRun.isPending ? <Loader2 className="spin" size={16} /> : <FlaskConical size={16} />}
              Run QA eval
            </button>
          </div>
          {evalRun.isPending && <div className="loading-row"><Loader2 className="spin" size={18} /> Running retrieval and answer checks...</div>}
          {evalRun.error && <div className="alert error">{evalRun.error.message}</div>}
          {evalRun.data && <EvalSummary run={evalRun.data} chartData={evalChart} />}
        </section>

        <section className="card panel" id="traces">
          <div className="section-heading">
            <div>
              <span className="eyebrow">Pipeline trace</span>
              <h2>What happened between question and answer</h2>
            </div>
            <button className="secondary" aria-label="Open trace drawer" onClick={() => setTraceDrawerOpen(true)}>
              <PanelRightOpen size={16} />
              Open trace drawer
            </button>
          </div>
          <div className="trace-grid" data-testid="trace-grid">
            {(ask.data?.traces ?? []).map((trace) => (
              <JsonPanel key={`${trace.name}-${trace.timestamp}`} title={trace.name} value={trace.payload} />
            ))}
            {!ask.data?.traces.length && <div className="empty-state">Ask a question first. This will show the prompt, retrieved chunks, reranker output, generated answer, and Langfuse status.</div>}
          </div>
        </section>
        <footer className="portfolio-footer">Part of an AI ops portfolio built around one idea: you can&apos;t trust what you can&apos;t see.</footer>
      </section>
      <TraceDrawer open={traceDrawerOpen} traces={ask.data?.traces ?? []} onClose={() => setTraceDrawerOpen(false)} />
    </main>
  );
}

function RetrievalStory({
  rows
}: {
  rows: ReturnType<typeof retrievalRows>;
}) {
  const top = rows[0];
  return (
    <section className="story-panel">
      <strong>{rows.length} chunks retrieved.</strong>
      <span>
        The top chunk came from {sourceFile(top.source)}, scoring {formatNumber(top.hybrid_score)} on hybrid search and {formatNumber(top.rerank_score)} after reranking. The colored cells show which score made it win.
      </span>
    </section>
  );
}

function TraceDrawer({
  open,
  traces,
  onClose
}: {
  open: boolean;
  traces: TraceEvent[];
  onClose: () => void;
}) {
  if (!open) return null;
  return (
    <div className="drawer-backdrop" role="presentation" onClick={onClose}>
      <aside
        className="inspector-drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Trace drawer"
        data-testid="trace-drawer"
        onClick={(event) => event.stopPropagation()}
      >
        <header>
          <div>
            <span className="eyebrow">Pipeline trace</span>
            <h2>Pipeline event payloads</h2>
          </div>
          <button className="icon-button" aria-label="Close trace drawer" onClick={onClose}>
            <X size={17} />
          </button>
        </header>
        <div className="drawer-body">
          {traces.map((trace) => (
            <JsonPanel key={`${trace.name}-${trace.timestamp}`} title={trace.name} value={trace.payload} />
          ))}
          {!traces.length && <div className="empty-state">Run a query first; the drawer will show retrieval, prompt, answer, and Langfuse events.</div>}
        </div>
      </aside>
    </div>
  );
}

function InlineIngest({
  disabled,
  onSubmit,
  result
}: {
  disabled: boolean;
  onSubmit: (text: string) => void;
  result?: IngestResponse;
}) {
  const defaultText = "Hybrid search combines dense vector similarity with lexical matching so weak document queries still retrieve precise context.";
  return (
    <form
      className="stack"
      onSubmit={(event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        onSubmit(String(data.get("inlineText") || defaultText));
      }}
    >
      <label htmlFor="inlineText">Inline document</label>
      <textarea id="inlineText" name="inlineText" defaultValue={defaultText} />
      <button className="secondary" type="submit" disabled={disabled}>
        <FileSearch size={16} />
        Add inline text
      </button>
      {result && (
        <div className="success-strip">
          <strong>{result.chunks} chunks indexed</strong>
          <span>{result.sources.length} source paths available for citation.</span>
        </div>
      )}
    </form>
  );
}

function AskForm({ disabled, onAsk }: { disabled: boolean; onAsk: (question: string, topK: number) => void }) {
  return (
    <form
      className="ask-form"
      onSubmit={(event) => {
        event.preventDefault();
        const data = new FormData(event.currentTarget);
        onAsk(String(data.get("question")), Number(data.get("topK")));
      }}
    >
      <div>
        <label htmlFor="question">Question</label>
        <input id="question" name="question" defaultValue="How does hybrid search help weak document queries?" />
      </div>
      <div>
        <label htmlFor="topK">Top K</label>
        <input id="topK" name="topK" type="number" min={1} max={20} defaultValue={3} />
      </div>
      <button className="primary" disabled={disabled}>
        {disabled ? <Loader2 className="spin" size={16} /> : <BrainCircuit size={16} />}
        Ask RAG
      </button>
    </form>
  );
}

function AnswerResult({ result }: { result: QueryResponse }) {
  return (
    <section className="answer-grid">
      <div className="answer-card" data-testid="sourced-answer">
        <span className="eyebrow">Sourced answer</span>
        <p>{result.answer}</p>
      </div>
      <div className="citation-list">
        <div className="panel-title">Citations</div>
        {result.citations.map((citation, index) => (
          <article className="citation-card" key={citation.chunk_id}>
            <div>
              <strong>{index + 1}. {sourceFile(citation.source)}</strong>
              <span>{formatNumber(citation.score)} score</span>
            </div>
            <p>{citation.text}</p>
          </article>
        ))}
      </div>
    </section>
  );
}

function EvalSummary({ run, chartData }: { run: EvalRun; chartData: Array<{ name: string; value: number }> }) {
  const contextHits = run.cases.filter((item) => item.context_hit).length;
  const precision = run.metrics.context_precision_proxy ?? (run.total_cases ? contextHits / run.total_cases : 0);
  const target = 0.7;
  const verdict = precision >= target ? "cleared" : "missed";

  return (
    <section className="eval-grid">
      <section className="story-panel eval-story">
        <strong>{contextHits} of {run.total_cases} questions found the expected source.</strong>
        <span>
          Context precision {verdict} the {formatNumber(target)} target at {formatNumber(precision)}. The misses are the cases to inspect before changing chunking, retrieval weights, or reranking.
        </span>
      </section>
      <div className="metric-row">
        {Object.entries(run.metrics).map(([name, value]) => (
          <div className="mini-metric" key={name}>
            <span>{name.replace(/_/g, " ")}</span>
            <strong>{formatNumber(value)}</strong>
          </div>
        ))}
      </div>
      <div className="chart-card">
        <div className="panel-title">Total cases: {run.total_cases}</div>
        <ResponsiveContainer width="100%" height={220}>
          <BarChart data={chartData}>
            <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,.2)" />
            <XAxis dataKey="name" stroke="#94a3b8" />
            <YAxis stroke="#94a3b8" />
            <Tooltip />
            <Bar dataKey="value" fill="#22c55e" radius={[6, 6, 0, 0]} />
          </BarChart>
        </ResponsiveContainer>
      </div>
      <JsonPanel title="Report paths" value={run.report_paths} />
    </section>
  );
}
