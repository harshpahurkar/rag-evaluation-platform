from __future__ import annotations

import uvicorn
import os


def main() -> None:
    uvicorn.run(
        "rag_eval_platform.api:app",
        host=os.getenv("RAG_HOST", "127.0.0.1"),
        port=int(os.getenv("RAG_PORT", "8001")),
        reload=False,
    )


if __name__ == "__main__":
    main()
