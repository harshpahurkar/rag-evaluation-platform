from __future__ import annotations

import os
import uuid

import pytest
from fastapi.testclient import TestClient

from rag_eval_platform.api import create_app
from rag_eval_platform.service import RagService


@pytest.mark.integration
def test_pgvector_backend_ingests_and_queries_with_docker_postgres(monkeypatch: pytest.MonkeyPatch) -> None:
    pgvector_url = os.getenv("PGVECTOR_URL")
    if not pgvector_url:
        pytest.skip("PGVECTOR_URL is required for pgvector integration tests.")

    table_name = f"rag_test_{uuid.uuid4().hex[:12]}"
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("RAG_PGVECTOR_DRIVER", "sql")
    monkeypatch.setenv("PGVECTOR_TABLE", table_name)
    monkeypatch.setenv("PGVECTOR_EMBED_DIM", "96")

    service = RagService()
    ingest = service.ingest(
        paths=[],
        texts=[
            "Langfuse traces record prompts, retrieved chunks, model outputs, and retrieval scores.",
            "Hybrid search combines vector similarity with full text ranking before reranking.",
            "The evaluation harness contains more than fifty seeded QA pairs for retrieval checks.",
        ],
        metadata={"suite": "pgvector"},
    )

    response = service.query("How are hallucinations and retrieval failures debugged?", top_k=2)

    assert ingest.chunks == 3
    assert service.store.count() == 3
    assert response.citations
    assert response.citations[0].source.startswith("inline:")
    assert "retrieved chunks" in response.citations[0].text
    assert any(event["name"] == "retrieval.hybrid" for event in response.traces)


@pytest.mark.integration
def test_pgvector_backend_works_through_fastapi(monkeypatch: pytest.MonkeyPatch) -> None:
    pgvector_url = os.getenv("PGVECTOR_URL")
    if not pgvector_url:
        pytest.skip("PGVECTOR_URL is required for pgvector integration tests.")

    monkeypatch.setenv("RAG_VECTOR_BACKEND", "pgvector")
    monkeypatch.setenv("RAG_PGVECTOR_DRIVER", "sql")
    monkeypatch.setenv("PGVECTOR_TABLE", f"rag_api_test_{uuid.uuid4().hex[:12]}")
    monkeypatch.setenv("PGVECTOR_EMBED_DIM", "96")

    client = TestClient(create_app())
    ingest = client.post(
        "/documents/ingest",
        json={
            "texts": [
                "pgvector stores deterministic embeddings for each chunk.",
                "The API returns sourced answers with retrieval trace events.",
            ],
            "metadata": {"suite": "pgvector-api"},
        },
    )
    query = client.post("/query", json={"question": "What does pgvector store?", "top_k": 2})

    assert ingest.status_code == 200
    assert ingest.json()["chunks"] == 2
    assert query.status_code == 200
    body = query.json()
    assert body["citations"]
    assert "pgvector" in body["citations"][0]["text"]
