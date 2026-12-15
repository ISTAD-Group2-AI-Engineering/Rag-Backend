"""Step 2: Split extracted PDF pages into overlapping chunks while keeping metadata."""
from __future__ import annotations

import re

from app.config import SETTINGS
from app.core.models import Chunk, Page


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Split text into overlapping pieces, preferring word boundaries."""
    text = re.sub(r"\s+", " ", text).strip()
    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + size * 0.6:
                end = boundary
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return pieces


def build_chunks(
    pages: list[Page],
    doc_id: int | None = None,
    chunk_size: int = SETTINGS.chunk_size,
    chunk_overlap: int = SETTINGS.chunk_overlap,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        pieces = split_text(page.text, chunk_size, chunk_overlap)
        for chunk_id, piece in enumerate(pieces):
            chunks.append(
                Chunk(
                    source=page.source,
                    page=page.page,
                    chunk_id=chunk_id,
                    text=piece,
                    doc_id=doc_id,
                )
            )
    return chunks
