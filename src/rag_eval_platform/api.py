from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .evaluation import EvalRunner
from .models import EvalRunRequest, IngestRequest, QueryRequest
from .service import RagService


def create_app() -> FastAPI:
    service = RagService()
    eval_runner = EvalRunner(service)
    frontend_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
    app = FastAPI(
        title="RAG Evaluation Platform",
        version="0.1.0",
        description="Offline-first RAG service with hybrid retrieval, sourced answers, tracing, and eval reports.",
    )
    app.state.rag_service = service
    app.state.eval_runner = eval_runner

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "chunks": service.store.count(),
            "store": type(service.store).__name__,
            "offline_default": os.getenv("RAG_VECTOR_BACKEND", "memory").lower() == "memory",
        }

    @app.post("/documents/ingest")
    def ingest(request: IngestRequest):
        try:
            return service.ingest(paths=request.paths, texts=request.texts, metadata=request.metadata)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/documents/ingest-sample")
    def ingest_sample():
        return service.ingest_sample_docs()

    @app.post("/query")
    def query(request: QueryRequest):
        if service.store.count() == 0:
            raise HTTPException(
                status_code=409,
                detail="No documents have been ingested. Call /documents/ingest or /documents/ingest-sample first.",
            )
        return service.query(request.question, top_k=request.top_k, include_traces=request.include_traces)

    @app.post("/eval/runs")
    def run_eval(request: EvalRunRequest):
        if service.store.count() == 0:
            raise HTTPException(
                status_code=409,
                detail="No documents have been ingested. Call /documents/ingest or /documents/ingest-sample before running evals.",
            )
        try:
            return eval_runner.run(
                request.dataset_path,
                top_k=request.top_k,
                include_ragas=request.include_ragas,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/eval/runs/{run_id}")
    def get_eval_run(run_id: str):
        run = eval_runner.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Eval run not found")
        return run

    @app.get("/eval/runs/{run_id}/report")
    def get_eval_report(run_id: str):
        run = eval_runner.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="Eval run not found")
        return {"run_id": run_id, "reports": run.report_paths, "metrics": run.metrics}

    if (frontend_dist / "assets").exists():
        app.mount("/assets", StaticFiles(directory=frontend_dist / "assets"), name="frontend-assets")

    @app.get("/", include_in_schema=False)
    def frontend_index():
        index = frontend_dist / "index.html"
        if index.exists():
            return FileResponse(index)
        return JSONResponse(
            {
                "app": "ContextCheck Lab",
                "detail": "Frontend build not found. Run npm.cmd install and npm.cmd run build in frontend/.",
                "docs": "/docs",
            }
        )

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon():
        return Response(status_code=204)

    return app


app = create_app()
