# Observability And Debugging

The service records trace events for the question, retrieved chunks, reranked context, generated answer, and evaluation scores.

These traces make hallucinations and retrieval failures easier to debug because each answer can be connected back to the source chunks that produced it.

Langfuse is optional. If Langfuse credentials are not configured, the tracing layer runs as a no-op recorder and still returns local trace events through the API.

The trace payload intentionally includes chunk identifiers, source paths, vector scores, lexical scores, hybrid scores, and rerank scores.
