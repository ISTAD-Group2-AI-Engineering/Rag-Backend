"""Qdrant vector database store with HNSW indexing, payload filtering, and batched upserts."""
from __future__ import annotations

from uuid import uuid4

import numpy as np

from app.core.models import Chunk, Hit
from app.core.retrieval import Embedder


class QdrantVectorStore:
    """Fast persistent Vector DB backed by Qdrant (Cosine HNSW + doc_id/folder_name payload indexes)."""

    def __init__(
        self,
        url: str,
        collection_name: str = "rag_chunks",
        api_key: str | None = None,
        timeout: float = 15.0,
    ):
        from qdrant_client import QdrantClient

        self.url = url.rstrip("/")
        self.collection_name = collection_name
        self.client = QdrantClient(
            url=self.url,
            api_key=api_key or None,
            timeout=timeout,
        )
        self._collection_ready = False

    def is_reachable(self) -> bool:
        try:
            self.client.get_collections()
            return True
        except Exception:
            return False

    def _ensure_collection(self, vector_size: int) -> None:
        if self._collection_ready:
            return
        from qdrant_client.models import (
            Distance,
            HnswConfigDiff,
            PayloadSchemaType,
            VectorParams,
        )

        existing = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in existing:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
                hnsw_config=HnswConfigDiff(m=16, ef_construct=100),
            )
            # Indexed payload fields make per-chat doc_id filtering & document deletes instant
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="doc_id",
                field_schema=PayloadSchemaType.INTEGER,
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="source",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        self._collection_ready = True

    def _collection_exists(self) -> bool:
        if self._collection_ready:
            return True
        try:
            existing = [c.name for c in self.client.get_collections().collections]
            exists = self.collection_name in existing
            if exists:
                self._collection_ready = True
            return exists
        except Exception:
            return False

    def count(self) -> int:
        if not self._collection_exists():
            return 0
        try:
            res = self.client.count(collection_name=self.collection_name, exact=True)
            return int(res.count or 0)
        except Exception:
            return 0

    def has_chunks(self) -> bool:
        return self.count() > 0

    def add_chunks(self, new_chunks: list[Chunk], embedder: Embedder) -> None:
        if not new_chunks:
            return
        from qdrant_client.models import PointStruct

        vectors = embedder.encode_passages([c.text for c in new_chunks])
        vector_size = int(vectors.shape[1])
        self._ensure_collection(vector_size)

        batch_size = 128
        for start in range(0, len(new_chunks), batch_size):
            batch_chunks = new_chunks[start : start + batch_size]
            batch_vecs = vectors[start : start + batch_size]
            points = [
                PointStruct(
                    id=str(uuid4()),
                    vector=vec.tolist(),
                    payload={
                        "source": chunk.source,
                        "page": int(chunk.page),
                        "chunk_id": int(chunk.chunk_id),
                        "text": chunk.text,
                        "doc_id": chunk.doc_id,
                    },
                )
                for chunk, vec in zip(batch_chunks, batch_vecs, strict=True)
            ]
            self.client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )

    def _doc_filter(self, doc_ids: set[int] | None):
        if not doc_ids:
            return None
        from qdrant_client.models import FieldCondition, Filter, MatchAny

        return Filter(
            must=[FieldCondition(key="doc_id", match=MatchAny(any=sorted(doc_ids)))]
        )

    def search(
        self,
        query: str,
        embedder: Embedder,
        top_k: int,
        min_score: float,
        doc_ids: set[int] | None = None,
    ) -> list[Hit]:
        if top_k <= 0 or not self._collection_exists():
            return []

        query_vector = embedder.encode_queries([query])[0].tolist()
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=self._doc_filter(doc_ids),
            limit=top_k,
            score_threshold=min_score,
            with_payload=True,
        )

        hits: list[Hit] = []
        for point in response.points:
            payload = point.payload or {}
            hits.append(
                Hit(
                    chunk=Chunk(
                        source=str(payload.get("source", "")),
                        page=int(payload.get("page", 1)),
                        chunk_id=int(payload.get("chunk_id", 0)),
                        text=str(payload.get("text", "")),
                        doc_id=payload.get("doc_id"),
                    ),
                    score=float(point.score),
                )
            )
        return hits

    def overview(self, max_chunks: int, doc_ids: set[int] | None = None) -> list[Hit]:
        if max_chunks <= 0 or not self._collection_exists():
            return []

        query_filter = self._doc_filter(doc_ids)
        collected: list[Chunk] = []
        offset = None

        # Scroll up to 500 matching chunks (sorted by doc_id, page, chunk_id) for evenly spaced summary
        while len(collected) < 500:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=min(200, 500 - len(collected)),
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                collected.append(
                    Chunk(
                        source=str(payload.get("source", "")),
                        page=int(payload.get("page", 1)),
                        chunk_id=int(payload.get("chunk_id", 0)),
                        text=str(payload.get("text", "")),
                        doc_id=payload.get("doc_id"),
                    )
                )
            if next_offset is None or not points:
                break
            offset = next_offset

        if not collected:
            return []

        collected.sort(key=lambda c: (c.doc_id or 0, c.page, c.chunk_id))
        if len(collected) <= max_chunks:
            selected = range(len(collected))
        else:
            selected = np.linspace(0, len(collected) - 1, num=max_chunks, dtype=int)
        return [Hit(collected[i], 1.0) for i in selected]

    def get_document_chunks(self, doc_id: int) -> list[Chunk]:
        if not self._collection_exists():
            return []
        query_filter = self._doc_filter({doc_id})
        collected: list[Chunk] = []
        offset = None
        while len(collected) < 2000:
            points, next_offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=query_filter,
                limit=200,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for p in points:
                payload = p.payload or {}
                collected.append(
                    Chunk(
                        source=str(payload.get("source", "")),
                        page=int(payload.get("page", 1)),
                        chunk_id=int(payload.get("chunk_id", 0)),
                        text=str(payload.get("text", "")),
                        doc_id=payload.get("doc_id"),
                    )
                )
            if next_offset is None or not points:
                break
            offset = next_offset
        collected.sort(key=lambda c: (c.page, c.chunk_id))
        return collected

    def remove_document(self, doc_id: int) -> int:
        if not self._collection_exists():
            return 0
        from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

        doc_filter = Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
        self.client.delete(
            collection_name=self.collection_name,
            points_selector=FilterSelector(filter=doc_filter),
            wait=True,
        )
        return 1

    def save(self, _out_dir=None) -> None:
        # Qdrant persists automatically to its own storage volume
        return None
