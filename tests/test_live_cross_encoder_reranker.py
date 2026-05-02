from __future__ import annotations

import os
import uuid

import pytest

from rag_eval_platform.service import RagService


@pytest.mark.integration
def test_live_openai_cross_encoder_reranker(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.getenv("RUN_LIVE_STACK") != "1":
        pytest.skip("RUN_LIVE_STACK=1 is required for live cross-encoder reranker tests.")
    if not os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_KEY"):
        pytest.fail("OPENAI_BASE_URL or OPENAI_API_KEY is required for live cross-encoder reranker tests.")
    if not os.getenv("PGVECTOR_URL"):
        pytest.fail("PGVECTOR_URL is required for live cross-encoder reranker tests.")

    monkeypatch.setenv("RAG_EMBEDDINGS", "openai")
    monkeypatch.setenv("RAG_GENERATOR", "openai")
    monkeypatch.setenv("RAG_RERANKER", "openai_cross_encoder")
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("RAG_PGVECTOR_DRIVER", "sql")
    monkeypatch.setenv("PGVECTOR_TABLE", f"rag_cross_encoder_{uuid.uuid4().hex[:12]}")
    monkeypatch.setenv("PGVECTOR_EMBED_DIM", "1536")
    monkeypatch.setenv("OPENAI_RERANK_MODEL", os.getenv("OPENAI_RERANK_MODEL", "gpt-4.1"))

    service = RagService()
    service.ingest(
        paths=[],
        texts=[
            "Hybrid retrieval combines vector similarity with lexical ranking before reranking.",
            "Langfuse traces help debug hallucinations by showing prompts, chunks, outputs, and scores.",
            "Redis is used by the multi-agent system, not the RAG retriever.",
        ],
        metadata={"suite": "cross-encoder"},
    )
    response = service.query("How does hybrid search improve weak document queries?", top_k=2)

    assert response.citations
    assert "Hybrid retrieval" in response.citations[0].text
    assert any(event["name"] == "reranker.cross_encoder" for event in response.traces)
