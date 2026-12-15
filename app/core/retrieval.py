"""Step 3: Multilingual embeddings (with automatic E5 query/passage prefixes) + cosine vector index."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np

from app.core.models import Chunk, Hit


class Embedder:
    """Thin wrapper supporting multilingual-e5 (auto query:/passage: prefixes for Khmer + EN) and MiniLM."""

    def __init__(self, model_name: str, device: str | None = None):
        from sentence_transformers import SentenceTransformer

        try:
            import torch
        except ImportError:
            torch = None

        self.model_name = model_name
        self._is_e5 = "e5" in model_name.lower()
        if device is None:
            device = "cuda" if (torch is not None and torch.cuda.is_available()) else "cpu"
        self.device = device
        self._model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: list[str], batch_size: int = 64, kind: str = "raw") -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        if self._is_e5 and kind == "query":
            texts = [f"query: {t}" for t in texts]
        elif self._is_e5 and kind == "passage":
            texts = [f"passage: {t}" for t in texts]
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, kind="query")

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts, kind="passage")


class VectorIndex:
    """In-memory + disk-persisted cosine vector index for document chunks."""

    def __init__(self, chunks: list[Chunk] | None = None, vectors: np.ndarray | None = None):
        self.chunks: list[Chunk] = list(chunks or [])
        self.vectors: np.ndarray = (
            vectors if vectors is not None else np.empty((0, 0), dtype=np.float32)
        )

    @classmethod
    def build(cls, chunks: list[Chunk], embedder: Embedder) -> "VectorIndex":
        if not chunks:
            return cls([], np.empty((0, 0), dtype=np.float32))
        vectors = embedder.encode_passages([c.text for c in chunks])
        return cls(chunks, vectors)

    def add_chunks(self, new_chunks: list[Chunk], embedder: Embedder) -> None:
        if not new_chunks:
            return
        new_vectors = embedder.encode_passages([c.text for c in new_chunks])
        if not self.chunks or self.vectors.size == 0:
            self.chunks = list(new_chunks)
            self.vectors = new_vectors
        else:
            self.chunks.extend(new_chunks)
            self.vectors = np.vstack([self.vectors, new_vectors])

    def count(self) -> int:
        return len(self.chunks)

    def has_chunks(self) -> bool:
        return bool(self.chunks)

    def get_document_chunks(self, doc_id: int) -> list[Chunk]:
        items = [c for c in self.chunks if c.doc_id == doc_id]
        items.sort(key=lambda c: (c.page, c.chunk_id))
        return items

    def remove_document(self, doc_id: int) -> int:
        """Remove all chunks belonging to doc_id. Returns removed chunk count."""
        if not self.chunks:
            return 0
        keep_indices = [i for i, chunk in enumerate(self.chunks) if chunk.doc_id != doc_id]
        removed = len(self.chunks) - len(keep_indices)
        if removed == 0:
            return 0
        if not keep_indices:
            self.chunks = []
            self.vectors = np.empty((0, 0), dtype=np.float32)
        else:
            self.chunks = [self.chunks[i] for i in keep_indices]
            self.vectors = self.vectors[keep_indices]
        return removed

    def search(
        self,
        query: str,
        embedder: Embedder,
        top_k: int,
        min_score: float,
        doc_ids: set[int] | None = None,
    ) -> list[Hit]:
        if not self.chunks or self.vectors.size == 0 or top_k <= 0:
            return []
        candidate_indices = [
            i for i, chunk in enumerate(self.chunks)
            if doc_ids is None or chunk.doc_id in doc_ids
        ]
        if not candidate_indices:
            return []
        query_vector = embedder.encode_queries([query])[0]
        scores = self.vectors[candidate_indices] @ query_vector
        best = np.argsort(scores)[::-1][: min(top_k, len(candidate_indices))]
        return [
            Hit(self.chunks[candidate_indices[i]], float(scores[i]))
            for i in best
            if float(scores[i]) >= min_score
        ]

    def overview(self, max_chunks: int, doc_ids: set[int] | None = None) -> list[Hit]:
        """Return evenly spaced passages across uploaded documents for summary/overview requests."""
        chunks = [
            chunk for chunk in self.chunks
            if doc_ids is None or chunk.doc_id in doc_ids
        ]
        if max_chunks <= 0 or not chunks:
            return []
        if len(chunks) <= max_chunks:
            selected = range(len(chunks))
        else:
            selected = np.linspace(0, len(chunks) - 1, num=max_chunks, dtype=int)
        return [Hit(chunks[i], 1.0) for i in selected]

    def save(self, out_dir: str | Path) -> None:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.vectors)
        (out / "chunks.json").write_text(
            json.dumps([asdict(c) for c in self.chunks], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, in_dir: str | Path) -> "VectorIndex":
        src = Path(in_dir)
        vec_file = src / "vectors.npy"
        chunks_file = src / "chunks.json"
        if not vec_file.exists() or not chunks_file.exists():
            return cls()
        vectors = np.load(vec_file)
        raw_chunks = json.loads(chunks_file.read_text(encoding="utf-8"))
        chunks = [Chunk(**item) for item in raw_chunks]
        if len(chunks) == 0:
            return cls()
        return cls(chunks, vectors)
