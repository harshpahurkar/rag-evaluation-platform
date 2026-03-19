from __future__ import annotations

import math
import re
from collections import Counter
from contextlib import contextmanager
from typing import Iterator
from typing import Protocol

from .embeddings import EmbeddingModel, cosine_similarity, tokenize
from .models import DocumentChunk, RetrievalResult


class VectorStore(Protocol):
    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        ...

    def search(self, question: str, *, top_k: int = 5) -> list[RetrievalResult]:
        ...

    def count(self) -> int:
        ...


class InMemoryHybridStore:
    def __init__(self, embedder: EmbeddingModel, lexical_weight: float = 0.45) -> None:
        self.embedder = embedder
        self.lexical_weight = lexical_weight
        self._chunks: list[DocumentChunk] = []
        self._chunk_ids: set[str] = set()
        self._doc_freq: Counter[str] = Counter()

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        for chunk in chunks:
            if chunk.chunk_id in self._chunk_ids:
                continue
            if not chunk.embedding:
                chunk.embedding = self.embedder.embed(chunk.text)
            self._chunks.append(chunk)
            self._chunk_ids.add(chunk.chunk_id)
        self._rebuild_doc_freq()

    def count(self) -> int:
        return len(self._chunks)

    def search(self, question: str, *, top_k: int = 5) -> list[RetrievalResult]:
        query_embedding = self.embedder.embed(question)
        query_terms = tokenize(question)
        results: list[RetrievalResult] = []
        for chunk in self._chunks:
            vector_score = max(0.0, cosine_similarity(query_embedding, chunk.embedding))
            lexical_score = self._bm25_like(query_terms, chunk.text)
            hybrid_score = (self.lexical_weight * lexical_score) + ((1 - self.lexical_weight) * vector_score)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    vector_score=round(vector_score, 6),
                    lexical_score=round(lexical_score, 6),
                    hybrid_score=round(hybrid_score, 6),
                )
            )
        return sorted(results, key=lambda item: item.hybrid_score, reverse=True)[:min(top_k, 20)]

    def _rebuild_doc_freq(self) -> None:
        self._doc_freq.clear()
        for chunk in self._chunks:
            self._doc_freq.update(set(tokenize(chunk.text)))

    def _bm25_like(self, query_terms: list[str], text: str) -> float:
        if not query_terms:
            return 0.0
        term_counts = Counter(tokenize(text))
        total_chunks = max(1, len(self._chunks))
        score = 0.0
        for term in query_terms:
            tf = term_counts.get(term, 0)
            if tf == 0:
                continue
            idf = math.log((total_chunks + 1) / (self._doc_freq.get(term, 0) + 1)) + 1
            score += (tf / (tf + 1.5)) * idf
        return min(1.0, score / max(1, len(set(query_terms))))


class PgVectorSqlStore:
    """Postgres/pgvector backend that stays fully offline-testable.

    The LlamaIndex adapter below is useful when the app is wired into a live
    LlamaIndex stack. This backend is intentionally smaller: it writes the same
    chunk and embedding data directly to pgvector, then performs vector plus
    Postgres full-text ranking in one query. That makes the Docker path
    verifiable without OpenAI keys or hosted services.
    """

    _TABLE_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")

    def __init__(
        self,
        connection_string: str,
        embedder: EmbeddingModel,
        table_name: str = "rag_chunks",
        embed_dim: int | None = None,
        lexical_weight: float = 0.45,
        pool_min_size: int = 1,
        pool_max_size: int = 4,
    ) -> None:
        if not self._TABLE_RE.fullmatch(table_name):
            raise ValueError("PGVector table name must be a simple SQL identifier.")
        try:
            from psycopg2 import sql  # type: ignore
            from psycopg2.extras import Json, RealDictCursor  # type: ignore
            from psycopg2.pool import ThreadedConnectionPool  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install the 'pgvector' extra to use the SQL pgvector backend.") from exc

        self.embedder = embedder
        self.embed_dim = embed_dim or int(getattr(embedder, "dimensions", 1536))
        self.lexical_weight = lexical_weight
        self.table_name = table_name
        self._sql = sql
        self._json = Json
        self._dict_cursor = RealDictCursor
        self._validate_embedder_dimensions()
        min_size = max(1, pool_min_size)
        max_size = max(min_size, pool_max_size)
        self._pool = ThreadedConnectionPool(minconn=min_size, maxconn=max_size, dsn=connection_string)
        self._ensure_schema()

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        if not chunks:
            return
        insert_query = self._sql.SQL(
            """
            INSERT INTO {table}
                (chunk_id, document_id, source, chunk_index, text, metadata, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s::vector)
            ON CONFLICT (chunk_id) DO NOTHING
            """
        ).format(table=self._table_identifier())
        with self._connection() as conn:
            with conn:
                with conn.cursor() as cursor:
                    for chunk in chunks:
                        if not chunk.embedding or len(chunk.embedding) != self.embed_dim:
                            chunk.embedding = self._embed(chunk.text)
                        cursor.execute(
                            insert_query,
                            (
                                chunk.chunk_id,
                                chunk.document_id,
                                chunk.source,
                                chunk.index,
                                chunk.text,
                                self._json(chunk.metadata),
                                self._vector_literal(chunk.embedding),
                            ),
                        )

    def search(self, question: str, *, top_k: int = 5) -> list[RetrievalResult]:
        query_embedding = self._embed(question)
        search_query = self._sql.SQL(
            """
            WITH query AS (
                SELECT %s::vector AS embedding, plainto_tsquery('english', %s) AS terms
            ),
            scored AS (
                SELECT
                    chunks.chunk_id,
                    chunks.document_id,
                    chunks.source,
                    chunks.chunk_index,
                    chunks.text,
                    chunks.metadata,
                    GREATEST(0, 1 - (chunks.embedding <=> query.embedding)) AS vector_score,
                    LEAST(1, COALESCE(ts_rank_cd(chunks.search_vector, query.terms), 0)) AS lexical_score
                FROM {table} AS chunks, query
            )
            SELECT
                chunk_id,
                document_id,
                source,
                chunk_index,
                text,
                metadata,
                vector_score,
                lexical_score,
                ((%s * lexical_score) + ((1 - %s) * vector_score)) AS hybrid_score
            FROM scored
            ORDER BY hybrid_score DESC
            LIMIT %s
            """
        ).format(table=self._table_identifier())
        with self._connection() as conn:
            with conn.cursor(cursor_factory=self._dict_cursor) as cursor:
                cursor.execute(
                    search_query,
                    (
                        self._vector_literal(query_embedding),
                        question,
                        self.lexical_weight,
                        self.lexical_weight,
                        top_k,
                    ),
                )
                rows = cursor.fetchall()

        results: list[RetrievalResult] = []
        for row in rows:
            chunk = DocumentChunk(
                chunk_id=str(row["chunk_id"]),
                document_id=str(row["document_id"]),
                source=str(row["source"]),
                text=str(row["text"]),
                index=int(row["chunk_index"]),
                metadata=dict(row["metadata"] or {}),
                embedding=[],
            )
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    vector_score=round(float(row["vector_score"] or 0.0), 6),
                    lexical_score=round(float(row["lexical_score"] or 0.0), 6),
                    hybrid_score=round(float(row["hybrid_score"] or 0.0), 6),
                )
            )
        return results

    def count(self) -> int:
        count_query = self._sql.SQL("SELECT COUNT(*) FROM {table}").format(table=self._table_identifier())
        with self._connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(count_query)
                return int(cursor.fetchone()[0])

    def _ensure_schema(self) -> None:
        table = self._table_identifier()
        dim = self._sql.SQL(str(self.embed_dim))
        vector_index = self._sql.Identifier(f"{self.table_name}_embedding_hnsw_idx")
        text_index = self._sql.Identifier(f"{self.table_name}_search_vector_idx")
        with self._connection() as conn:
            with conn:
                with conn.cursor() as cursor:
                    cursor.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    cursor.execute(
                        self._sql.SQL(
                            """
                            CREATE TABLE IF NOT EXISTS {table} (
                                chunk_id TEXT PRIMARY KEY,
                                document_id TEXT NOT NULL,
                                source TEXT NOT NULL,
                                chunk_index INTEGER NOT NULL,
                                text TEXT NOT NULL,
                                metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                                embedding vector({dim}) NOT NULL,
                                search_vector tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
                            )
                            """
                        ).format(table=table, dim=dim)
                    )
                    cursor.execute(
                        self._sql.SQL(
                            "CREATE INDEX IF NOT EXISTS {index} ON {table} USING hnsw (embedding vector_cosine_ops)"
                        ).format(index=vector_index, table=table)
                    )
                    cursor.execute(
                        self._sql.SQL("CREATE INDEX IF NOT EXISTS {index} ON {table} USING gin (search_vector)").format(
                            index=text_index,
                            table=table,
                        )
                    )
                    self._assert_existing_embedding_dimension(cursor)

    @contextmanager
    def _connection(self) -> Iterator[object]:
        conn = self._pool.getconn()
        try:
            yield conn
        finally:
            self._pool.putconn(conn)

    def close(self) -> None:
        self._pool.closeall()

    def _table_identifier(self):
        return self._sql.Identifier(self.table_name)

    def _validate_embedder_dimensions(self) -> None:
        self._assert_dimension(self._embed("pgvector dimension probe"), self.embed_dim, "embedder")

    def _embed(self, text: str) -> list[float]:
        values = self.embedder.embed(text)
        self._assert_dimension(values, self.embed_dim, "embedding")
        return values

    def _assert_existing_embedding_dimension(self, cursor) -> None:
        cursor.execute(
            """
            SELECT format_type(att.atttypid, att.atttypmod) AS embedding_type
            FROM pg_attribute AS att
            WHERE att.attrelid = to_regclass(%s)
              AND att.attname = 'embedding'
              AND NOT att.attisdropped
            """,
            (self.table_name,),
        )
        row = cursor.fetchone()
        embedding_type = str(row[0]) if row else ""
        match = re.fullmatch(r"vector\((\d+)\)", embedding_type)
        if match and int(match.group(1)) != self.embed_dim:
            raise RuntimeError(
                f"Existing pgvector table '{self.table_name}' uses embedding dimension {match.group(1)}, "
                f"but PGVECTOR_EMBED_DIM/embedder is configured for {self.embed_dim}. "
                "Use a matching PGVECTOR_EMBED_DIM or a new PGVECTOR_TABLE."
            )

    @staticmethod
    def _assert_dimension(values: list[float], expected: int, label: str) -> None:
        if len(values) != expected:
            raise RuntimeError(
                f"pgvector {label} dimension mismatch: got {len(values)} values, expected {expected}. "
                "Check PGVECTOR_EMBED_DIM against the active embedding provider."
            )

    @staticmethod
    def _vector_literal(values: list[float]) -> str:
        return "[" + ",".join(f"{value:.8f}" for value in values) + "]"


class LlamaIndexPgVectorStore:
    """Optional production adapter for LlamaIndex PGVectorStore hybrid search."""

    def __init__(self, connection_string: str, table_name: str = "rag_chunks", embed_dim: int = 1536) -> None:
        try:
            from llama_index.core import StorageContext, VectorStoreIndex  # type: ignore
            from llama_index.vector_stores.postgres import PGVectorStore  # type: ignore
            from sqlalchemy import make_url  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "Install the 'pgvector' extra to use LlamaIndex PGVectorStore: "
                "pip install -e .[pgvector]"
            ) from exc

        self._storage_context_cls = StorageContext
        self._index_cls = VectorStoreIndex
        self._chunks_by_id: dict[str, DocumentChunk] = {}
        self._index = None
        url = make_url(connection_string)
        self.vector_store = PGVectorStore.from_params(
            database=url.database,
            host=url.host,
            password=url.password,
            port=url.port,
            user=url.username,
            table_name=table_name,
            embed_dim=embed_dim,
            hybrid_search=True,
            text_search_config="english",
            hnsw_kwargs={
                "hnsw_m": 16,
                "hnsw_ef_construction": 64,
                "hnsw_ef_search": 40,
                "hnsw_dist_method": "vector_cosine_ops",
            },
        )

    def add_chunks(self, chunks: list[DocumentChunk]) -> None:
        try:
            from llama_index.core import Document  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Install llama-index to add chunks to the PGVector adapter.") from exc

        new_chunks = [chunk for chunk in chunks if chunk.chunk_id not in self._chunks_by_id]
        documents = [
            Document(
                text=chunk.text,
                id_=chunk.chunk_id,
                metadata={
                    "document_id": chunk.document_id,
                    "source": chunk.source,
                    "chunk_index": chunk.index,
                    **chunk.metadata,
                },
            )
            for chunk in new_chunks
        ]
        if not documents:
            return
        self._chunks_by_id.update({chunk.chunk_id: chunk for chunk in new_chunks})
        storage_context = self._storage_context_cls.from_defaults(vector_store=self.vector_store)
        self._index = self._index_cls.from_documents(documents, storage_context=storage_context)

    def search(self, question: str, *, top_k: int = 5) -> list[RetrievalResult]:
        if self._index is None:
            self._index = self._index_cls.from_vector_store(vector_store=self.vector_store)
        retriever = self._index.as_retriever(
            vector_store_query_mode="hybrid",
            similarity_top_k=top_k,
            sparse_top_k=top_k,
        )
        results: list[RetrievalResult] = []
        for node_with_score in retriever.retrieve(question):
            node = node_with_score.node
            metadata = dict(node.metadata or {})
            chunk_id = node.node_id
            chunk = self._chunks_by_id.get(
                chunk_id,
                DocumentChunk(
                    chunk_id=chunk_id,
                    document_id=str(metadata.get("document_id", chunk_id)),
                    source=str(metadata.get("source", "pgvector")),
                    text=node.get_content(),
                    index=int(metadata.get("chunk_index", 0)),
                    metadata=metadata,
                ),
            )
            score = float(node_with_score.score or 0.0)
            results.append(
                RetrievalResult(
                    chunk=chunk,
                    vector_score=score,
                    lexical_score=0.0,
                    hybrid_score=score,
                    rerank_score=score,
                )
            )
        return results[:top_k]

    def count(self) -> int:
        return len(self._chunks_by_id)
