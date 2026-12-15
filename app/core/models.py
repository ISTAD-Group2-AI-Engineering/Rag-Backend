"""Immutable domain dataclasses shared across the RAG pipeline."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Page:
    source: str
    page: int
    text: str


@dataclass(frozen=True)
class Chunk:
    source: str
    page: int
    chunk_id: int
    text: str
    doc_id: int | None = None


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Answer:
    text: str
    hits: list[Hit]
    mode: str = "rag"  # "rag" | "general" | "not_found"
