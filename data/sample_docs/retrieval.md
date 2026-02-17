# Hybrid Retrieval And Reranking

Hybrid search combines vector similarity with lexical matching. Vector search helps when the question uses different wording from the document, while lexical scoring protects exact terms such as product names, acronyms, and dates.

The platform reranks retrieved chunks after the hybrid search step. Reranking improves retrieved context for weak document queries because the final ordering rewards direct token overlap, source hints, and the original hybrid score.

The pgvector integration is designed around LlamaIndex PGVectorStore with hybrid_search enabled, English text search configuration, and HNSW indexes for cosine distance.

For local development, the in-memory hybrid store mirrors the same retrieval shape without requiring Postgres.
