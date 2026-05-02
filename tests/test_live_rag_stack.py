from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest

from rag_eval_platform.evaluation import EvalRunner
from rag_eval_platform.service import RagService
from rag_eval_platform.tracing import TraceRecorder


@pytest.mark.integration
def test_live_rag_pgvector_ragas_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.getenv("RUN_LIVE_STACK") != "1":
        pytest.skip("RUN_LIVE_STACK=1 is required for live RAG stack tests.")
    if not os.getenv("PGVECTOR_URL"):
        pytest.fail("PGVECTOR_URL is required for live RAG stack tests.")
    if not os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_KEY"):
        pytest.fail("OPENAI_BASE_URL or OPENAI_API_KEY is required for live RAG stack tests.")
    if not os.getenv("LANGFUSE_PUBLIC_KEY") or not os.getenv("LANGFUSE_SECRET_KEY"):
        pytest.fail("Langfuse credentials are required for live RAG stack tests.")

    monkeypatch.setenv("RAG_EMBEDDINGS", "openai")
    monkeypatch.setenv("RAG_GENERATOR", "openai")
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("RAG_PGVECTOR_DRIVER", "sql")
    monkeypatch.setenv("PGVECTOR_TABLE", f"rag_live_{uuid.uuid4().hex[:12]}")
    monkeypatch.setenv("PGVECTOR_EMBED_DIM", "1536")
    monkeypatch.setenv("OPENAI_RAG_MODEL", os.getenv("OPENAI_RAG_MODEL", "gpt-4.1"))
    monkeypatch.setenv("OPENAI_EVAL_MODEL", os.getenv("OPENAI_EVAL_MODEL", "gpt-4.1"))
    monkeypatch.setenv("RAGAS_LIVE", "1")
    monkeypatch.setenv("RAGAS_MAX_CASES", os.getenv("RAGAS_MAX_CASES", "3"))

    service = RagService()
    ingest = service.ingest_sample_docs()
    response = service.query("How does hybrid search help weak document queries?", top_k=3)

    assert ingest.chunks > 0
    assert service.store.count() == ingest.chunks
    assert response.citations
    assert "Sources:" in response.answer
    assert any(event["name"] == "generation.prompt" for event in response.traces)
    assert any(event["name"].startswith("langfuse.") for event in response.traces)

    runner = EvalRunner(service, report_dir=Path("reports") / f"live-{uuid.uuid4().hex}")
    run = runner.run("data/eval_sets/sample_qa.jsonl", top_k=3, include_ragas=True)

    assert run.total_cases >= 50
    assert run.metrics["context_precision_proxy"] > 0
    assert run.metrics["ragas_available"] == 1.0
    assert run.metrics["ragas_live_cases"] >= 1
    assert "ragas_answer_correctness" in run.metrics
    assert any(key.startswith("ragas_") for key in run.metrics)
    assert TraceRecorder.auth_check()
