from __future__ import annotations

import json
import os

from .embeddings import tokenize
from .models import RetrievalResult


class TokenOverlapReranker:
    def rerank(self, question: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        if len(results) < 2:
            return results
        query_terms = set(tokenize(question))
        if not query_terms:
            return results
        for result in results:
            chunk_terms = set(tokenize(result.chunk.text))
            overlap = len(query_terms & chunk_terms) / len(query_terms)
            hybrid = min(1.0, max(0.0, result.hybrid_score))
            source_bonus = 0.05 if any(term in result.chunk.source.lower() for term in query_terms) else 0.0
            result.rerank_score = _clamp_score((0.7 * hybrid) + (0.3 * overlap) + source_bonus)
        return sorted(results, key=lambda item: item.rerank_score, reverse=True)


class OpenAICrossEncoderReranker:
    """Pairwise query-context reranker backed by an OpenAI-compatible chat model."""

    def __init__(self, model: str = "gpt-4.1") -> None:
        base_url = os.getenv("OPENAI_BASE_URL")
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key and not base_url:
            raise RuntimeError("OPENAI_API_KEY or OPENAI_BASE_URL is required for OpenAI cross-encoder reranking.")
        from openai import OpenAI  # type: ignore

        self.client = OpenAI(api_key=api_key or "openai-compatible-local", base_url=base_url)
        self.model = model
        self.fallback = TokenOverlapReranker()
        self.last_scores: list[dict] = []

    def rerank(self, question: str, results: list[RetrievalResult]) -> list[RetrievalResult]:
        if not results:
            return []
        candidates = [
            {
                "chunk_id": result.chunk.chunk_id,
                "source": result.chunk.source,
                "text": result.chunk.text[:1200],
                "hybrid_score": result.hybrid_score,
            }
            for result in results[:12]
        ]
        prompt = {
            "question": question,
            "instruction": (
                "Score each candidate from 0.0 to 1.0 for how directly it helps answer the question. "
                "This is a cross-encoder reranking step: judge the query and candidate together. "
                "Return JSON only as {\"scores\":[{\"chunk_id\":\"...\",\"score\":0.0,\"reason\":\"...\"}]}."
            ),
            "candidates": candidates,
        }
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a strict retrieval reranker. Return valid JSON only."},
                    {"role": "user", "content": json.dumps(prompt)},
                ],
                temperature=0,
                max_tokens=900,
            )
            payload = _extract_json(response.choices[0].message.content or "")
            score_rows = payload.get("scores", [])
            scores = {
                str(row.get("chunk_id")): max(0.0, min(1.0, float(row.get("score", 0.0))))
                for row in score_rows
                if row.get("chunk_id")
            }
            self.last_scores = [
                {
                    "chunk_id": str(row.get("chunk_id")),
                    "score": scores.get(str(row.get("chunk_id")), 0.0),
                    "reason": str(row.get("reason", ""))[:300],
                }
                for row in score_rows
                if row.get("chunk_id")
            ]
            for result in results:
                model_score = scores.get(result.chunk.chunk_id, 0.0)
                result.rerank_score = _clamp_score((0.8 * model_score) + (0.2 * result.hybrid_score))
            return sorted(results, key=lambda item: item.rerank_score, reverse=True)
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning("OpenAI cross-encoder reranker failed, using token-overlap fallback: %s", exc)
            self.last_scores = [{"error": "cross_encoder_failed_fallback_used", "detail": str(exc)}]
            return self.fallback.rerank(question, results)


def _extract_json(text: str) -> dict:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in reranker response.")
    return json.loads(text[start : end + 1])


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(1.0, value)), 6)
