from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    document_id: str
    source: str
    text: str
    index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] = field(default_factory=list)


@dataclass(slots=True)
class RetrievalResult:
    chunk: DocumentChunk
    vector_score: float
    lexical_score: float
    hybrid_score: float
    rerank_score: float | None = None

    @property
    def score(self) -> float:
        return self.rerank_score if self.rerank_score is not None else self.hybrid_score


@dataclass(slots=True)
class TraceEvent:
    name: str
    payload: dict[str, Any]
    timestamp: datetime = field(default_factory=utc_now)


class IngestRequest(BaseModel):
    paths: list[str] = Field(default_factory=list, description="Local files or directories to ingest.")
    texts: list[str] = Field(default_factory=list, description="Inline documents for quick tests or demos.")
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    sources: list[str]


class QueryRequest(BaseModel):
    question: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
    include_traces: bool = True


class Citation(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    traces: list[dict[str, Any]] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    dataset_path: str = "data/eval_sets/sample_qa.jsonl"
    top_k: int = Field(default=5, ge=1, le=20)
    include_ragas: bool = False


class EvalCaseResult(BaseModel):
    question: str
    expected_source: str
    expected_answer: str
    answer: str
    retrieved_sources: list[str]
    retrieved_contexts: list[str] = Field(default_factory=list)
    context_hit: bool
    retrieval_score: float
    answer_overlap: float


class EvalRun(BaseModel):
    run_id: str
    status: Literal["completed", "failed"]
    created_at: datetime
    dataset_path: str
    total_cases: int
    metrics: dict[str, float]
    cases: list[EvalCaseResult]
    report_paths: dict[str, str] = Field(default_factory=dict)
    error: str | None = None
