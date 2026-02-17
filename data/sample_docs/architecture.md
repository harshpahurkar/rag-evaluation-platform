# RAG Platform Architecture

The RAG evaluation platform is a FastAPI backend for document question answering. It exposes health, ingestion, query, and evaluation endpoints so engineers can test the whole pipeline through HTTP.

Documents are loaded from Markdown, text, or PDF-friendly inputs. The offline implementation chunks documents with source metadata, assigns stable chunk identifiers, and stores the chunks in a hybrid search index.

The default local mode uses deterministic embeddings so tests can run without API keys. Production mode can switch to OpenAI embeddings and a Postgres database with the pgvector extension.

Every answer includes citations. The answer generator only writes from retrieved chunks and lists the sources used in the final response.
