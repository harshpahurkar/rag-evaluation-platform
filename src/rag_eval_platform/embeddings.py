from __future__ import annotations

import hashlib
import math
import os
import re
from abc import ABC, abstractmethod


TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]*")


def tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_RE.finditer(text)]


class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, text: str) -> list[float]:
        raise NotImplementedError


class DeterministicEmbeddingModel(EmbeddingModel):
    """Small hashed embedding model for offline tests and demos."""

    def __init__(self, dimensions: int = 96) -> None:
        self.dimensions = dimensions

    def embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        for token in tokenize(text):
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[bucket] += sign
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [round(value / norm, 8) for value in vector]


class OpenAIEmbeddingModel(EmbeddingModel):
    """Optional live embedding provider. Imported lazily so offline tests stay light."""

    def __init__(self, model: str = "text-embedding-3-small") -> None:
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key and not base_url:
            raise RuntimeError("OPENAI_API_KEY is required for OpenAI embeddings.")
        from openai import OpenAI  # type: ignore

        self.client = OpenAI(api_key=api_key or "openai-compatible-local", base_url=base_url)
        self.model = model
        self.dimensions = int(os.getenv("OPENAI_EMBEDDING_DIMENSIONS", "1536"))

    def embed(self, text: str) -> list[float]:
        response = self.client.embeddings.create(model=self.model, input=[text])
        return list(response.data[0].embedding)


def cosine_similarity(left: list[float], right: list[float]) -> float:
    if not left or not right:
        return 0.0
    if len(left) != len(right):
        raise ValueError(f"Cosine similarity requires equal vector dimensions: {len(left)} != {len(right)}")
    dot = sum(left[i] * right[i] for i in range(len(left)))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)
