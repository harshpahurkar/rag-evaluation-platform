from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable

from .models import DocumentChunk


SUPPORTED_TEXT_EXTENSIONS = {".md", ".markdown", ".txt", ".rst"}
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def stable_id(*parts: str) -> str:
    raw = "::".join(parts).encode("utf-8")
    return hashlib.sha1(raw).hexdigest()[:16]


def iter_input_files(paths: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = _resolve_allowed_path(raw)
        if path.is_dir():
            files.extend(
                child
                for child in sorted(path.rglob("*"))
                if child.is_file() and child.suffix.lower() in SUPPORTED_TEXT_EXTENSIONS | {".pdf"}
            )
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Input path does not exist: {raw}")
    return files


def _allowed_roots() -> list[Path]:
    configured = os.getenv("RAG_ALLOWED_INGEST_ROOTS")
    if configured:
        return [Path(item).expanduser().resolve() for item in configured.split(os.pathsep) if item.strip()]
    return [PROJECT_ROOT.resolve()]


def _resolve_allowed_path(raw: str) -> Path:
    path = Path(raw).expanduser().resolve()
    allowed_roots = _allowed_roots()
    if not any(path == root or root in path.parents for root in allowed_roots):
        allowed = ", ".join(str(root) for root in allowed_roots)
        raise PermissionError(f"Input path is outside allowed ingest roots: {raw}. Allowed roots: {allowed}")
    return path


def read_document(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in SUPPORTED_TEXT_EXTENSIONS:
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        try:
            from pypdf import PdfReader  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "PDF ingestion requires optional dependency 'pypdf'. "
                "Install it or convert the file to Markdown/text first."
            ) from exc
        reader = PdfReader(str(path))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    raise ValueError(f"Unsupported document extension: {path.suffix}")


def chunk_text(
    text: str,
    *,
    source: str,
    document_id: str | None = None,
    chunk_size: int = 700,
    overlap: int = 120,
    metadata: dict | None = None,
) -> list[DocumentChunk]:
    cleaned = "\n".join(line.strip() for line in text.splitlines() if line.strip())
    if not cleaned:
        return []

    doc_id = document_id or stable_id(source, cleaned[:128])
    chunks: list[DocumentChunk] = []
    start = 0
    index = 0
    while start < len(cleaned):
        end = min(start + chunk_size, len(cleaned))
        if end < len(cleaned):
            boundary = max(cleaned.rfind(". ", start, end), cleaned.rfind("\n", start, end))
            if boundary > start + chunk_size // 2:
                end = boundary + 1
        chunk_text_value = cleaned[start:end].strip()
        if chunk_text_value:
            chunks.append(
                DocumentChunk(
                    chunk_id=stable_id(doc_id, str(index), chunk_text_value[:80]),
                    document_id=doc_id,
                    source=source,
                    text=chunk_text_value,
                    index=index,
                    metadata={**(metadata or {}), "start": start, "end": end},
                )
            )
            index += 1
        if end >= len(cleaned):
            break
        start = max(0, end - overlap)
    return chunks


def load_and_chunk_paths(paths: Iterable[str], metadata: dict | None = None) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    for path in iter_input_files(paths):
        text = read_document(path)
        chunks.extend(
            chunk_text(
                text,
                source=str(path),
                document_id=stable_id(str(path.resolve())),
                metadata={"file_name": path.name, **(metadata or {})},
            )
        )
    return chunks
