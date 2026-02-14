from __future__ import annotations

import os
from contextlib import nullcontext
from typing import Any

from .models import TraceEvent


class TraceRecorder:
    def __init__(self) -> None:
        self.events: list[TraceEvent] = []
        self._langfuse = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse  # type: ignore

                self._langfuse = Langfuse()
            except Exception as exc:
                self.events.append(TraceEvent(name="langfuse.init_failed", payload={"error": str(exc)}))
                self._langfuse = None

    def add(self, name: str, **payload: Any) -> None:
        event = TraceEvent(name=name, payload=payload)
        self.events.append(event)

    def to_api(self) -> list[dict[str, Any]]:
        return [
            {"name": event.name, "timestamp": event.timestamp.isoformat(), "payload": event.payload}
            for event in self.events
        ]

    def observation(self, name: str, **payload: Any):
        if self._langfuse is None:
            self.add("langfuse.noop_observation", observation_name=name, **payload)
            return nullcontext(None)
        try:
            return self._langfuse.start_as_current_observation(name=name, input=payload or None)
        except Exception as exc:
            self.add("langfuse.observation_failed", error=str(exc), name=name)
            return nullcontext(None)

    def flush(self) -> None:
        if self._langfuse is None:
            self.add("langfuse.noop_flush")
            return
        try:
            self._langfuse.flush()
            self.add("langfuse.flushed")
        except Exception as exc:
            self.add("langfuse.flush_failed", error=str(exc))

    def flush_score(self, name: str, value: float) -> None:
        if self._langfuse is None:
            self.add("langfuse.noop_score", metric_name=name, value=value)
            return
        try:
            scorer = getattr(self._langfuse, "score_current_trace", None)
            if callable(scorer):
                scorer(name=name, value=value, data_type="NUMERIC")
            else:
                self._langfuse.create_score(name=name, value=value, data_type="NUMERIC")
        except Exception as exc:
            self.add("langfuse.score_failed", error=str(exc), metric_name=name, value=value)

    @staticmethod
    def auth_check() -> bool:
        try:
            from langfuse import Langfuse  # type: ignore

            client = Langfuse()
            checker = getattr(client, "auth_check", None)
            if callable(checker):
                return bool(checker())
            client.flush()
            return True
        except Exception:
            return False
