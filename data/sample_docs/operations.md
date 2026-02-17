# Operations And Local Development

The baseline workflow is offline-first. Developers can install the package, ingest sample documents, run FastAPI locally, and execute pytest without Docker or cloud credentials.

Docker Compose starts a pgvector-enabled Postgres service for integration testing. The service uses port 5433 locally to avoid collisions with existing databases.

The README documents environment variables for OpenAI embeddings, Langfuse tracing, Ragas evaluation, and the Postgres connection string.

The project is intentionally API-first instead of dashboard-first because the resume claim is about backend retrieval, evaluation, and debugging systems.
