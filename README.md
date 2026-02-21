<h1 align="center">RAG Evaluation Platform</h1>

<p align="center">
  <em>Retrieval-Augmented Generation backend with hybrid BM25+pgvector search, token-overlap reranking, a 54-case eval harness, and Langfuse tracing — built to prove that RAG quality is measurable, not just vibes.</em>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white&style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/FastAPI-async%20API-009688?logo=fastapi&logoColor=white&style=flat-square" alt="FastAPI" />
  <img src="https://img.shields.io/badge/pgvector-hybrid%20search-336791?logo=postgresql&logoColor=white&style=flat-square" alt="pgvector" />
  <img src="https://img.shields.io/badge/Langfuse-tracing-E84142?style=flat-square" alt="Langfuse" />
  <img src="https://img.shields.io/badge/eval%20harness-54%20QA%20cases-brightgreen?style=flat-square" alt="54 QA cases" />
  <img src="https://img.shields.io/badge/offline--first-no%20API%20keys%20needed-brightgreen?style=flat-square" alt="Offline-first" />
  <img src="https://img.shields.io/github/license/harshpahurkar/rag-evaluation-platform?style=flat-square" alt="License" />
</p>

---

**RAG Evaluation Platform** is an offline-first FastAPI service that ingests documents, chunks them with boundary-aware splitting, stores embeddings in a hybrid in-memory store (or pgvector in production), retrieves context with hybrid BM25 + vector search, reranks results by token overlap, generates sourced answers, and evaluates retrieval and answer quality against a 54-case QA dataset. The whole stack runs **without any API keys** — swap in `OPENAI_API_KEY` and a Postgres connection string to run against production-grade backends.

The motivating question: *when your RAG bot gives a wrong answer, which chunk won the retrieval race and why?* This platform makes that visible — per-query score tables, Langfuse traces, and a QA eval harness that catches regressions before users do.

## Key Features

- **Hand-rolled BM25** — no library, fully inspectable lexical scorer with TF-IDF weighting
- **Hybrid retrieval** — `0.45 × lexical + 0.55 × vector` fusion with configurable weights
- **Token-overlap reranker** — `0.70 × hybrid_score + 0.30 × query_term_overlap` for final ranking
- **pgvector backends** — native SQL driver (HNSW cosine index + GIN tsvector) or LlamaIndex `PGVectorStore` adapter
- **54-case eval harness** — `context_precision_proxy` and `answer_accuracy_proxy` with optional Ragas LLM-judge metrics
- **Langfuse tracing** — every query emits `retrieval.hybrid`, `retrieval.reranked`, and `generation.completed` spans
- **Path traversal guard** — `_resolve_allowed_path()` raises `PermissionError` for any path outside the allowed root
- **React workbench** (ContextCheck Lab) — score tables, citation drawer, trace inspector, eval metric cards

## Quickstart

```bash
pip install -e ".[dev]"
python -m pytest                    # all tests pass offline — no keys needed
python -m rag_eval_platform         # → http://127.0.0.1:8001/docs
```

Ingest sample docs and run a query:

```bash
curl -s -X POST http://127.0.0.1:8001/documents/ingest-sample

curl -s -X POST http://127.0.0.1:8001/query \
  -H "Content-Type: application/json" \
  -d '{"question":"How does hybrid search help weak document queries?","top_k":3}' \
  | python -m json.tool
```

## UI — ContextCheck Lab

```bash
# Terminal 1 — backend
python -m rag_eval_platform

# Terminal 2 — frontend dev server
cd frontend && npm install && npm run dev
# → http://127.0.0.1:5173
```

**Demo flow:**
1. Click **Add docs** → **Ingest sample docs** and confirm the chunk counter updates
2. Ask `How does hybrid search help weak document queries?`
3. Inspect the answer, citations, and the score table (vector / lexical / hybrid / rerank per chunk)
4. Click **Run eval** to run the 54-case harness and see precision + accuracy cards
5. Open **Inspect traces** to see the Langfuse-style event timeline for the last query

Build the production UI (served by FastAPI at `/`):

```bash
cd frontend && npm run build
python -m rag_eval_platform         # → http://127.0.0.1:8001
```

## Architecture

```
Documents
    │
    ▼
Chunker  ─────────────────────────────────────────────────────────
│  700-char chunks, 120-char overlap, boundary-aware rfind split  │
│  SHA-1 stable chunk IDs (dedup on re-ingest)                    │
│  _resolve_allowed_path() → PermissionError on path traversal    │
└─────────────────────────────────────────────────────────────────
    │
    ▼
Embeddings  (deterministic local / OpenAI-compatible)
    │
    ▼
Hybrid Store ───────────────────────────────────────────────────
│  InMemoryHybridStore (default, offline)                       │
│  PgVectorSqlStore    (pgvector + SQL, Docker)                 │
│  LlamaIndexPgVectorStore (pgvector + LlamaIndex adapter)      │
└───────────────────────────────────────────────────────────────
    │
    ▼
Hybrid Search:  0.45 × BM25 lexical  +  0.55 × vector cosine
    │
    ▼
Token-Overlap Reranker:  0.70 × hybrid  +  0.30 × query term overlap
    │
    ▼
Answer Generator  →  LLM answer  +  citations  +  trace events
    │
    ▼
TraceRecorder  →  local events  +  optional Langfuse spans
```

## Eval Results

Running `POST /eval/runs` against `data/eval_sets/sample_qa.jsonl` (54 QA cases):

| Metric | Description | Backend |
|--------|-------------|---------|
| `context_precision_proxy` | Expected source appears in top-k citations | Deterministic (offline) |
| `answer_accuracy_proxy` | Token overlap between generated answer and reference | Deterministic (offline) |
| Full Ragas metrics | LLM-judge faithfulness, answer relevance, context recall | Optional (`RAGAS_LIVE=1`) |

The offline proxies use Ragas-compatible metric names so results are comparable when you enable the full LLM-judge path.

## API

| Method | Path | Purpose |
|--------|------|---------|
| `GET` | `/health` | Liveness + indexed chunk count |
| `POST` | `/documents/ingest` | Ingest local files, directories, or inline texts |
| `POST` | `/documents/ingest-sample` | Load the bundled 5-doc sample corpus |
| `POST` | `/query` | Return answer, citations, per-chunk scores, and trace events |
| `POST` | `/eval/runs` | Run the QA evaluation harness |
| `GET` | `/eval/runs/{run_id}` | Fetch run status and summary metrics |
| `GET` | `/eval/runs/{run_id}/report` | Fetch report file paths and full per-case results |

> **Note:** `/query` and `/eval/runs` return a `409` for empty stores. Ingest first via `/documents/ingest-sample` or `/documents/ingest`.

## Configuration

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `RAG_VECTOR_BACKEND` | No | `memory` | `memory` \| `pgvector` |
| `PGVECTOR_URL` | If pgvector | — | `postgresql://user:pass@host:port/db` |
| `RAG_PGVECTOR_DRIVER` | No | `sql` | `sql` \| `llamaindex` |
| `PGVECTOR_EMBED_DIM` | No | `96` (local) / `1536` (OpenAI) | Must match your embedding model |
| `OPENAI_API_KEY` | No | — | Enables OpenAI-compatible embeddings and answer generation |
| `LANGFUSE_PUBLIC_KEY` | No | — | Forwards trace events to Langfuse |
| `LANGFUSE_SECRET_KEY` | No | — | Required alongside `LANGFUSE_PUBLIC_KEY` |
| `RAGAS_LIVE` | No | — | Set `1` to enable LLM-judge Ragas scoring |

## pgvector Path

```bash
# 1. Start Postgres with pgvector
cp .env.example .env          # set POSTGRES_PASSWORD in .env
docker compose --env-file .env up -d postgres

# 2. Install pgvector extras
pip install -e ".[pgvector,dev]"

# 3. Run integration tests
PGVECTOR_URL=postgresql://rag:password@localhost:5433/rag_platform \
RAG_VECTOR_BACKEND=pgvector \
PGVECTOR_EMBED_DIM=96 \
python -m pytest tests/test_pgvector_integration.py
```

The pgvector SQL driver creates:

- `vector` extension (if missing)
- Chunk table with `vector(N)` embeddings
- **HNSW cosine index** for ANN vector search
- Generated English `tsvector` column + **GIN index** for full-text search
- Hybrid SQL rank combining vector similarity and full-text score

## Langfuse Tracing

Without credentials, tracing stays active locally and never fails requests. With credentials, every query emits a Langfuse trace:

```bash
export LANGFUSE_PUBLIC_KEY=pk-lf-...
export LANGFUSE_SECRET_KEY=sk-lf-...
export LANGFUSE_HOST=https://cloud.langfuse.com
pip install -e ".[observability]"
```

Or run self-hosted Langfuse from the workspace:

```bash
docker compose -f docker-compose.langfuse.yml up -d
export LANGFUSE_PUBLIC_KEY=pk-lf-portfolio-demo
export LANGFUSE_SECRET_KEY=sk-lf-portfolio-demo
export LANGFUSE_HOST=http://localhost:3000
```

Each query records `query.received` → `retrieval.hybrid` → `retrieval.reranked` → `generation.completed`, with chunk scores and token counts at every step.

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Backend | Python 3.11 · FastAPI · Uvicorn |
| Retrieval | Hand-rolled BM25 · pgvector (HNSW + GIN) · LlamaIndex `PGVectorStore` |
| Reranking | Token-overlap cross-encoder |
| Evaluation | Deterministic offline proxies · optional Ragas LLM-judge |
| Observability | Local `TraceRecorder` · Langfuse (optional) |
| Frontend | React 18 · Vite · TanStack Query · Recharts · Tailwind CSS |
| Testing | Pytest · Playwright E2E |
| Containers | Docker Compose (Postgres + pgvector · Langfuse) |

## Testing

```bash
# Offline unit + integration suite
python -m pytest

# pgvector integration (requires Docker Postgres)
PGVECTOR_URL=postgresql://rag:password@localhost:5433/rag_platform \
RAG_VECTOR_BACKEND=pgvector python -m pytest tests/test_pgvector_integration.py

# Frontend E2E
cd frontend && npm run build && npm run test:e2e
```

## License

MIT
