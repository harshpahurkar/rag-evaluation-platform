from __future__ import annotations

import os
from pathlib import Path

from .chunking import chunk_text, load_and_chunk_paths
from .embeddings import DeterministicEmbeddingModel, OpenAIEmbeddingModel
from .generator import OpenAIChatAnswerGenerator, SourcedAnswerGenerator
from .models import Citation, IngestResponse, QueryResponse
from .reranker import OpenAICrossEncoderReranker, TokenOverlapReranker
from .store import InMemoryHybridStore, LlamaIndexPgVectorStore, PgVectorSqlStore, VectorStore
from .tracing import TraceRecorder


class RagService:
    def __init__(self, store: VectorStore | None = None) -> None:
        self.embedder = self._build_embedder()
        self.store = store or self._build_store()
        self.reranker = self._build_reranker()
        self.generator = self._build_generator()
        self._inline_counter = 0

    @staticmethod
    def _build_embedder():
        provider = os.getenv("RAG_EMBEDDINGS", "deterministic").lower()
        if provider == "openai":
            return OpenAIEmbeddingModel(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))
        return DeterministicEmbeddingModel()

    @staticmethod
    def _build_generator():
        provider = os.getenv("RAG_GENERATOR", "local").lower()
        if provider == "openai":
            return OpenAIChatAnswerGenerator(model=os.getenv("OPENAI_RAG_MODEL", "gpt-4.1"))
        return SourcedAnswerGenerator()

    @staticmethod
    def _build_reranker():
        provider = os.getenv("RAG_RERANKER", "token_overlap").lower()
        if provider in {"cross_encoder", "openai_cross_encoder"}:
            return OpenAICrossEncoderReranker(model=os.getenv("OPENAI_RERANK_MODEL", os.getenv("OPENAI_RAG_MODEL", "gpt-4.1")))
        return TokenOverlapReranker()

    def _build_store(self) -> VectorStore:
        backend = os.getenv("RAG_VECTOR_BACKEND", "memory").lower()
        if backend == "pgvector":
            connection_string = os.getenv("PGVECTOR_URL")
            if not connection_string:
                raise RuntimeError("PGVECTOR_URL is required when RAG_VECTOR_BACKEND=pgvector.")
            if os.getenv("RAG_PGVECTOR_DRIVER", "sql").lower() == "llamaindex":
                return LlamaIndexPgVectorStore(
                    connection_string=connection_string,
                    table_name=os.getenv("PGVECTOR_TABLE", "rag_chunks"),
                    embed_dim=int(os.getenv("PGVECTOR_EMBED_DIM", "1536")),
                )
            return PgVectorSqlStore(
                connection_string=connection_string,
                embedder=self.embedder,
                table_name=os.getenv("PGVECTOR_TABLE", "rag_chunks"),
                embed_dim=int(os.getenv("PGVECTOR_EMBED_DIM", str(getattr(self.embedder, "dimensions", 1536)))),
                pool_min_size=int(os.getenv("PGVECTOR_POOL_MIN_SIZE", "1")),
                pool_max_size=int(os.getenv("PGVECTOR_POOL_MAX_SIZE", "4")),
            )
        return InMemoryHybridStore(self.embedder)

    _MAX_INLINE_BYTES = int(os.getenv("RAG_MAX_INLINE_BYTES", str(1024 * 1024)))  # 1 MB default

    def ingest(self, *, paths: list[str], texts: list[str], metadata: dict | None = None) -> IngestResponse:
        chunks = load_and_chunk_paths(paths, metadata=metadata)
        for index, text in enumerate(texts):
            if len(text.encode()) > self._MAX_INLINE_BYTES:
                raise ValueError(
                    f"Inline text at index {index} exceeds the {self._MAX_INLINE_BYTES}-byte limit "
                    f"({len(text.encode())} bytes). Set RAG_MAX_INLINE_BYTES to raise the limit."
                )
            inline_id = self._inline_counter + index
            chunks.extend(
                chunk_text(
                    text,
                    source=f"inline:{inline_id}",
                    document_id=f"inline-{inline_id}",
                    metadata=metadata or {},
                )
            )
        self._inline_counter += len(texts)
        self.store.add_chunks(chunks)
        return IngestResponse(
            documents=len(paths) + len(texts),
            chunks=len(chunks),
            sources=list(dict.fromkeys(chunk.source for chunk in chunks)),
        )

    def ingest_sample_docs(self) -> IngestResponse:
        root = Path(__file__).resolve().parents[2]
        return self.ingest(paths=[str(root / "data" / "sample_docs")], texts=[], metadata={"dataset": "sample"})

    def query(self, question: str, *, top_k: int = 5, include_traces: bool = True) -> QueryResponse:
        trace = TraceRecorder()
        with trace.observation("rag.query", question=question, top_k=top_k) as observation:
            trace.add("query.received", question=question, top_k=top_k)
            raw_results = self.store.search(question, top_k=top_k * 2)
            trace.add(
                "retrieval.hybrid",
                results=[
                    {
                        "chunk_id": result.chunk.chunk_id,
                        "source": result.chunk.source,
                        "vector_score": result.vector_score,
                        "lexical_score": result.lexical_score,
                        "hybrid_score": result.hybrid_score,
                    }
                    for result in raw_results
                ],
            )
            reranked = self.reranker.rerank(question, raw_results)[:top_k]
            trace.add(
                "retrieval.reranked",
                results=[
                    {"chunk_id": result.chunk.chunk_id, "source": result.chunk.source, "score": result.score}
                    for result in reranked
                ],
            )
            cross_encoder_scores = getattr(self.reranker, "last_scores", [])
            if cross_encoder_scores:
                trace.add("reranker.cross_encoder", model=os.getenv("OPENAI_RERANK_MODEL", "local"), scores=cross_encoder_scores)
            prompt = getattr(self.generator, "last_prompt", "")
            answer = self.generator.generate(question, reranked)
            prompt = getattr(self.generator, "last_prompt", prompt)
            if prompt:
                trace.add("generation.prompt", prompt=prompt, model=os.getenv("OPENAI_RAG_MODEL", "local"))
            trace.add("generation.completed", answer=answer)
            if observation is not None:
                try:
                    observation.update(output={"answer": answer, "contexts": len(reranked)})
                except Exception as exc:
                    trace.add("langfuse.observation_update_failed", error=str(exc))
            trace.flush_score("retrieval_context_count", float(len(reranked)))
        trace.flush()
        citations = [
            Citation(
                chunk_id=result.chunk.chunk_id,
                source=result.chunk.source,
                text=result.chunk.text,
                score=result.score,
                metadata=result.chunk.metadata,
            )
            for result in reranked
        ]
        return QueryResponse(answer=answer, citations=citations, traces=trace.to_api() if include_traces else [])
