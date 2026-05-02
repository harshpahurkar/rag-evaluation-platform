from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import pytest
from pytest import MonkeyPatch

from rag_eval_platform.chunking import chunk_text, load_and_chunk_paths
from rag_eval_platform.embeddings import DeterministicEmbeddingModel, cosine_similarity
from rag_eval_platform.evaluation import EvalRunner, _source_matches_expected
from rag_eval_platform.models import DocumentChunk, RetrievalResult
from rag_eval_platform.reranker import TokenOverlapReranker
from rag_eval_platform.service import RagService
from rag_eval_platform.store import PgVectorSqlStore
from rag_eval_platform.tracing import TraceRecorder


def test_chunking_preserves_source_and_metadata() -> None:
    chunks = chunk_text(
        "Alpha retrieval sentence. Beta evaluation sentence.",
        source="sample.md",
        metadata={"team": "platform"},
        chunk_size=40,
        overlap=5,
    )
    assert chunks
    assert chunks[0].source == "sample.md"
    assert chunks[0].metadata["team"] == "platform"


def test_deterministic_embeddings_are_stable() -> None:
    embedder = DeterministicEmbeddingModel(dimensions=16)
    assert embedder.embed("hybrid retrieval") == embedder.embed("hybrid retrieval")
    assert embedder.embed("hybrid retrieval") != embedder.embed("billing export")


def test_cosine_similarity_rejects_mismatched_dimensions() -> None:
    with pytest.raises(ValueError, match="equal vector dimensions"):
        cosine_similarity([1.0, 0.0], [1.0])


def test_pgvector_dimension_guard_fails_before_silent_search_errors() -> None:
    with pytest.raises(RuntimeError, match="PGVECTOR_EMBED_DIM"):
        PgVectorSqlStore._assert_dimension([0.1, 0.2], 3, "embedding")


def test_retrieval_score_preserves_zero_rerank_score() -> None:
    chunk = DocumentChunk(chunk_id="c1", document_id="d1", source="sample.md", text="alpha", index=0)
    result = RetrievalResult(chunk=chunk, vector_score=0.9, lexical_score=0.9, hybrid_score=0.9, rerank_score=0.0)
    assert result.score == 0.0


def test_token_overlap_reranker_clamps_scores() -> None:
    chunk = DocumentChunk(
        chunk_id="hybrid",
        document_id="d1",
        source="hybrid.md",
        text="hybrid search weak document queries",
        index=0,
    )
    result = RetrievalResult(chunk=chunk, vector_score=1.0, lexical_score=1.0, hybrid_score=1.0)
    [reranked] = TokenOverlapReranker().rerank("hybrid search weak document queries", [result])
    assert reranked.score == 1.0


def test_source_matching_is_exact_for_eval_hits() -> None:
    assert _source_matches_expected("C:/docs/test.md", "test.md")
    assert not _source_matches_expected("C:/docs/contest.md", "test")


def test_hybrid_retrieval_and_reranking_find_expected_doc() -> None:
    service = RagService()
    service.ingest(
        paths=[],
        texts=[
            "The evaluation harness contains fifty QA pairs for retrieval quality checks.",
            "Docker compose starts Postgres with the pgvector extension.",
        ],
    )
    response = service.query("What contains fifty QA pairs?", top_k=2)
    assert "QA pairs" in response.answer
    assert response.citations
    assert response.citations[0].score > 0


def test_eval_runner_writes_json_and_csv_reports() -> None:
    report_dir = Path("reports") / f"test-{uuid4().hex}"
    service = RagService()
    service.ingest_sample_docs()
    runner = EvalRunner(service, report_dir=report_dir)
    run = runner.run("data/eval_sets/sample_qa.jsonl", top_k=5)
    assert run.total_cases >= 50
    assert run.metrics["context_precision_proxy"] > 0.7
    assert Path(run.report_paths["json"]).exists()
    assert Path(run.report_paths["csv"]).exists()

    reloaded = EvalRunner(service, report_dir=report_dir)
    persisted = reloaded.get(run.run_id)
    assert persisted is not None
    assert persisted.run_id == run.run_id
    assert persisted.report_paths == run.report_paths


def test_inline_ingest_uses_unique_sources_across_calls() -> None:
    service = RagService()
    first = service.ingest(paths=[], texts=["Alpha document"])
    second = service.ingest(paths=[], texts=["Beta document"])
    assert first.sources == ["inline:0"]
    assert second.sources == ["inline:1"]


def test_sample_ingest_is_idempotent_for_stable_chunks() -> None:
    service = RagService()
    service.ingest_sample_docs()
    count = service.store.count()
    service.ingest_sample_docs()
    assert service.store.count() == count


def test_path_ingest_rejects_files_outside_allowed_roots(monkeypatch: MonkeyPatch) -> None:
    monkeypatch.setenv("RAG_ALLOWED_INGEST_ROOTS", str(Path.cwd()))
    with pytest.raises(PermissionError):
        load_and_chunk_paths([str(Path.home())])


def test_eval_runner_rejects_empty_dataset() -> None:
    dataset = Path("reports") / f"empty-{uuid4().hex}.jsonl"
    dataset.parent.mkdir(parents=True, exist_ok=True)
    dataset.write_text("", encoding="utf-8")
    service = RagService()
    runner = EvalRunner(service, report_dir=dataset.parent)
    try:
        runner.run(str(dataset))
    except ValueError as exc:
        assert "empty" in str(exc)
    else:
        raise AssertionError("empty eval datasets should be rejected")


def test_langfuse_score_is_noop_without_credentials(monkeypatch: MonkeyPatch) -> None:
    for key in (
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_BASE_URL",
        "LANGFUSE_HOST",
    ):
        monkeypatch.delenv(key, raising=False)

    trace = TraceRecorder()
    trace.flush_score("retrieval-quality", 0.9)
    events = trace.to_api()
    assert events[0]["name"] == "langfuse.noop_score"
    assert events[0]["payload"] == {"metric_name": "retrieval-quality", "value": 0.9}
