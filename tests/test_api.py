from __future__ import annotations

from fastapi.testclient import TestClient

from rag_eval_platform.api import create_app


def test_health_and_ingest_query_flow() -> None:
    client = TestClient(create_app())
    assert client.get("/health").json()["status"] == "ok"

    ingest = client.post("/documents/ingest-sample")
    assert ingest.status_code == 200
    assert ingest.json()["chunks"] > 0

    query = client.post("/query", json={"question": "How does hybrid search help weak document queries?", "top_k": 3})
    assert query.status_code == 200
    body = query.json()
    assert body["citations"]
    assert "Sources:" in body["answer"]
    assert any(event["name"] == "retrieval.hybrid" for event in body["traces"])


def test_eval_api_creates_and_returns_report() -> None:
    client = TestClient(create_app())
    assert client.post("/documents/ingest-sample").status_code == 200
    created = client.post("/eval/runs", json={"dataset_path": "data/eval_sets/sample_qa.jsonl", "top_k": 5})
    assert created.status_code == 200
    run = created.json()
    assert run["total_cases"] >= 50

    fetched = client.get(f"/eval/runs/{run['run_id']}")
    assert fetched.status_code == 200
    report = client.get(f"/eval/runs/{run['run_id']}/report")
    assert report.status_code == 200
    assert "json" in report.json()["reports"]


def test_query_validation_rejects_tiny_question() -> None:
    client = TestClient(create_app())
    response = client.post("/query", json={"question": "hi"})
    assert response.status_code == 422


def test_query_requires_explicit_ingestion() -> None:
    client = TestClient(create_app())
    response = client.post("/query", json={"question": "What docs are indexed?"})
    assert response.status_code == 409
    assert "No documents" in response.json()["detail"]
