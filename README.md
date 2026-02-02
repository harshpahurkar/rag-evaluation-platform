# RAG Evaluation Platform

Offline-first RAG backend that ingests documents, chunks them, retrieves context with hybrid search, returns sourced answers, and evaluates retrieval and answer quality over a seeded QA suite.

The project is intentionally backend-first. It proves the resume claims through runnable APIs, deterministic tests, eval reports, and optional production integrations for pgvector, Ragas, Langfuse, and OpenAI.

## Architecture

```text
Documents -> Loader -> Chunker -> Embeddings -> Hybrid Store -> Reranker / Cross-Encoder -> Answer Generator
                                                          |                         |             |
                                                          v                         v             v
                                                  Retrieval Scores          Trace Events     Citations
                                                                                    |
                                                                                    v
                                                                            Eval Reports
```

Default mode uses deterministic local embeddings and an in-memory hybrid store. Docker mode switches to a real Postgres/pgvector backend while keeping deterministic embeddings, so the storage and retrieval path is verifiable without API keys. A LlamaIndex `PGVectorStore` adapter is also available with `RAG_PGVECTOR_DRIVER=llamaindex` for teams that want to run the same project inside a LlamaIndex stack.

## Quickstart

```powershell
cd C:\Users\Harsh\Desktop\Projects\rag-evaluation-platform
$env:TEMP="$PWD\.tmp"; $env:TMP=$env:TEMP; $env:PIP_CACHE_DIR="$PWD\.pip-cache"
New-Item -ItemType Directory -Force -Path $env:TEMP,$env:PIP_CACHE_DIR | Out-Null
python -m pip install -e ".[dev]"
python -m pytest
python -m rag_eval_platform
```

Open `http://127.0.0.1:8001/docs` for Swagger UI.

## UI Demo: ContextCheck Lab

ContextCheck Lab is the browser workbench for proving RAG retrieval quality before trusting an answer. It is a separate React app under `frontend/`, and the FastAPI server serves the production build from `/` when `frontend/dist` exists.

```powershell
cd C:\Users\Harsh\Desktop\Projects\rag-evaluation-platform\frontend
npm.cmd install
npm.cmd run dev
```

In another terminal:

```powershell
cd C:\Users\Harsh\Desktop\Projects\rag-evaluation-platform
python -m rag_eval_platform
```

Open `http://127.0.0.1:5173`.

Demo flow:

1. Click **Ingest sample docs** and confirm the indexed chunk count updates.
2. Ask `How does hybrid search help weak document queries?`.
3. Inspect the sourced answer, citations, vector/lexical/hybrid/rerank score table, and trace drawer.
4. Click **Run QA eval** to run the 50+ seeded QA harness and review metric cards/report paths.

Build the UI for the FastAPI static route:

```powershell
cd C:\Users\Harsh\Desktop\Projects\rag-evaluation-platform\frontend
npm.cmd run build
cd ..
python -m rag_eval_platform
```

Then open `http://127.0.0.1:8001` for the product UI or `http://127.0.0.1:8001/docs` for Swagger.

UI verification:

```powershell
cd C:\Users\Harsh\Desktop\Projects\rag-evaluation-platform\frontend
npm.cmd run build
npm.cmd run test:e2e
```

## API Examples

`/query` and `/eval/runs` require explicit ingestion first. The API no longer silently loads sample docs for empty stores, so demos start with `/documents/ingest-sample` or `/documents/ingest`.

Ingest sample docs:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8001/documents/ingest-sample
```

Ask a sourced question:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8001/query `
  -ContentType "application/json" `
  -Body '{"question":"How does hybrid search help weak document queries?","top_k":3}'
```

Run evaluation:

```powershell
Invoke-RestMethod -Method Post http://127.0.0.1:8001/eval/runs `
  -ContentType "application/json" `
  -Body '{"dataset_path":"data/eval_sets/sample_qa.jsonl","top_k":5}'
```

## Public Endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Service health and indexed chunk count |
| `POST` | `/documents/ingest` | Ingest local files/directories or inline texts |
| `POST` | `/documents/ingest-sample` | Load bundled sample docs |
| `POST` | `/query` | Return answer, citations, and trace events |
| `POST` | `/eval/runs` | Run the QA evaluation harness |
| `GET` | `/eval/runs/{run_id}` | Fetch run details |
| `GET` | `/eval/runs/{run_id}/report` | Fetch report paths and metrics |

## pgvector Path

Start Postgres with pgvector:

```powershell
Copy-Item .env.example .env
# Edit .env and set a local password before starting Postgres.
docker compose --env-file .env up -d postgres
```

Install the optional dependencies and run the deterministic pgvector test path:

```powershell
python -m pip install -e ".[pgvector,dev]"
$env:RAG_POSTGRES_DB="rag_platform"
$env:RAG_POSTGRES_USER="rag"
$env:RAG_POSTGRES_PASSWORD="<your-local-password>"
$env:PGVECTOR_URL="postgresql://$($env:RAG_POSTGRES_USER):$($env:RAG_POSTGRES_PASSWORD)@localhost:5433/$($env:RAG_POSTGRES_DB)"
$env:RAG_VECTOR_BACKEND="pgvector"
$env:RAG_PGVECTOR_DRIVER="sql"
$env:PGVECTOR_EMBED_DIM="96"
python -m pytest tests/test_pgvector_integration.py
```

The default pgvector driver creates:

- `vector` extension if missing
- chunk table with `vector(96)` embeddings
- HNSW cosine index for vector search
- generated English `tsvector` column plus GIN index for lexical search
- a hybrid SQL rank combining vector similarity and full-text score

To use the optional LlamaIndex adapter instead:

```powershell
$env:RAG_PGVECTOR_DRIVER="llamaindex"
$env:RAG_EMBEDDINGS="openai"
$env:PGVECTOR_EMBED_DIM="1536"
python -m pip install -e ".[pgvector,openai]"
```

That adapter configures LlamaIndex `PGVectorStore` with:

- `hybrid_search=True`
- English text search
- HNSW cosine index settings
- Postgres/pgvector storage behind Docker Compose

## Evaluation

`data/eval_sets/sample_qa.jsonl` contains 50+ cases. Each case has:

- `question`
- `expected_source`
- `expected_answer`

Offline scoring reports:

- `context_precision_proxy`: expected source appears in citations
- `answer_accuracy_proxy`: deterministic answer/reference token overlap

Optional Ragas dependencies can be enabled with `include_ragas=true`. The offline harness reports deterministic proxy metrics using Ragas-compatible names; full LLM-judge Ragas scoring should only be enabled once evaluator model credentials are configured.

Live Ragas with an OpenAI-compatible proxy:

```powershell
$env:OPENAI_BASE_URL="http://localhost:4141/v1"
$env:OPENAI_API_KEY="copilot-proxy"
$env:OPENAI_EVAL_MODEL="gpt-4.1"
$env:RAGAS_LIVE="1"
$env:RAGAS_MAX_CASES="3"
python -m pip install -e ".[eval,openai]"
```

The harness still runs the full 50+ QA dataset; `RAGAS_MAX_CASES` controls how many cases use the slower LLM-judge metrics.

## Observability

Every query records local trace events:

- `query.received`
- `retrieval.hybrid`
- `retrieval.reranked`
- `generation.completed`

Set Langfuse credentials to forward query observations and scoring events:

```powershell
$env:LANGFUSE_PUBLIC_KEY="pk-lf-..."
$env:LANGFUSE_SECRET_KEY="sk-lf-..."
$env:LANGFUSE_HOST="https://cloud.langfuse.com"
python -m pip install -e ".[observability]"
```

Without credentials, tracing remains active locally and does not fail requests.

Self-hosted Langfuse is available from the workspace root:

```powershell
cd C:\Users\Harsh\Desktop\Projects
docker compose -f docker-compose.langfuse.yml up -d
$env:LANGFUSE_PUBLIC_KEY="pk-lf-portfolio-demo"
$env:LANGFUSE_SECRET_KEY="sk-lf-portfolio-demo"
$env:LANGFUSE_BASE_URL="http://localhost:3000"
$env:LANGFUSE_HOST="http://localhost:3000"
```

The query path records prompt inputs, retrieved chunks/scores, generated answers, observations, and Langfuse scores.

## Testing

```powershell
python -m pytest
```

The default suite verifies chunking, metadata preservation, deterministic embeddings, retrieval ranking, reranking, sourced answer shape, eval report generation, API validation, and Langfuse no-op behavior.

With Docker running:

```powershell
$env:RAG_POSTGRES_DB="rag_platform"
$env:RAG_POSTGRES_USER="rag"
$env:RAG_POSTGRES_PASSWORD="<your-local-password>"
$env:PGVECTOR_URL="postgresql://$($env:RAG_POSTGRES_USER):$($env:RAG_POSTGRES_PASSWORD)@localhost:5433/$($env:RAG_POSTGRES_DB)"
python -m pytest tests/test_pgvector_integration.py
```

That integration test proves ingestion, persisted pgvector embeddings, hybrid SQL retrieval, FastAPI ingestion/query endpoints, citations, and trace events against the Docker Postgres instance.

Live transcript-aligned stack:

```powershell
$env:RUN_LIVE_STACK="1"
$env:OPENAI_BASE_URL="http://localhost:4141/v1"
$env:OPENAI_API_KEY="copilot-proxy"
$env:OPENAI_RAG_MODEL="gpt-4.1"
$env:OPENAI_EVAL_MODEL="gpt-4.1"
$env:OPENAI_EMBEDDING_MODEL="text-embedding-3-small"
$env:OPENAI_EMBEDDING_DIMENSIONS="1536"
$env:PGVECTOR_URL="postgresql://$($env:RAG_POSTGRES_USER):$($env:RAG_POSTGRES_PASSWORD)@localhost:5433/$($env:RAG_POSTGRES_DB)"
$env:LANGFUSE_PUBLIC_KEY="pk-lf-portfolio-demo"
$env:LANGFUSE_SECRET_KEY="sk-lf-portfolio-demo"
$env:LANGFUSE_BASE_URL="http://localhost:3000"
$env:LANGFUSE_HOST="http://localhost:3000"
python -m pytest tests/test_live_rag_stack.py
python -m pytest tests/test_live_cross_encoder_reranker.py
```

Set `RAG_RERANKER=openai_cross_encoder` to run the pairwise OpenAI-compatible cross-encoder reranker. The default remains the faster token-overlap reranker for offline tests.

## Troubleshooting

| Symptom | Fix |
| --- | --- |
| `PDF ingestion requires optional dependency 'pypdf'` | Install `python -m pip install -e ".[pdf]"` or convert the document to Markdown/text |
| Query returns weak context | Ingest relevant documents first and increase `top_k` |
| pgvector imports fail | Install `python -m pip install -e ".[pgvector]"` |
| Langfuse not receiving traces | Confirm `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, and host settings |
| Ragas unavailable | Install `python -m pip install -e ".[eval]"` and configure an evaluator model |

## Resume Claim Mapping

- Built a RAG backend: `src/rag_eval_platform/api.py`, `service.py`, `chunking.py`, `store.py`, plus the ContextCheck Lab workbench
- Added hybrid search and reranking: `InMemoryHybridStore`, `PgVectorSqlStore`, optional `LlamaIndexPgVectorStore`, rerankers, and the UI score inspector
- Wrote eval harness with 50+ QA pairs: `evaluation.py`, `data/eval_sets/sample_qa.jsonl`, and the UI Eval Center
- Logged prompts, chunks, outputs, and traces: `tracing.py`, `/query` trace response, and the UI Trace Drawer
