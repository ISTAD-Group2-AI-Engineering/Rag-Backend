"""SQLite persistence for conversations, messages, user feedback, and uploaded documents."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from app.core.models import Chunk, Hit


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class RAGDatabase:
    """Thread-safe SQLite store (WAL mode) for conversations, messages, and indexed documents."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA journal_mode = WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    title TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'auto',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id INTEGER NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    answer_mode TEXT DEFAULT '',
                    model_used TEXT DEFAULT '',
                    sources_json TEXT DEFAULT '[]',
                    top_score REAL DEFAULT 0.0,
                    latency_ms INTEGER DEFAULT 0,
                    feedback INTEGER DEFAULT 0,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id) REFERENCES conversations(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    filename TEXT NOT NULL,
                    folder_name TEXT NOT NULL DEFAULT '',
                    content_hash TEXT NOT NULL UNIQUE,
                    size_bytes INTEGER NOT NULL DEFAULT 0,
                    page_count INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL,
                    indexed_at TEXT NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_messages_conversation
                    ON messages(conversation_id, id);
                """
            )
            # Safe migration for existing databases created before folder_name existed
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(documents)").fetchall()
            }
            if "folder_name" not in cols:
                conn.execute(
                    "ALTER TABLE documents ADD COLUMN folder_name TEXT NOT NULL DEFAULT ''"
                )

    # ---------- Conversations ----------

    def create_conversation(self, title: str = "New Chat", mode: str = "auto") -> dict:
        now = _utc_now()
        clean_title = title.strip()[:80] or "New Chat"
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO conversations (title, mode, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (clean_title, mode, now, now),
            )
            conv_id = int(cur.lastrowid)
        return {
            "id": conv_id,
            "title": clean_title,
            "mode": mode,
            "created_at": now,
            "updated_at": now,
            "message_count": 0,
        }

    def get_conversation(self, conversation_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT c.id, c.title, c.mode, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                WHERE c.id = ?
                GROUP BY c.id
                """,
                (conversation_id,),
            ).fetchone()
            return dict(row) if row else None

    def list_conversations(self, limit: int = 50) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT c.id, c.title, c.mode, c.created_at, c.updated_at,
                       COUNT(m.id) AS message_count
                FROM conversations c
                LEFT JOIN messages m ON m.conversation_id = c.id
                GROUP BY c.id
                ORDER BY c.updated_at DESC, c.id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def rename_conversation(self, conversation_id: int, title: str) -> dict | None:
        clean = title.strip()[:80] or "New Chat"
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
                (clean, now, conversation_id),
            )
            if cur.rowcount == 0:
                return None
        return self.get_conversation(conversation_id)

    def delete_conversation(self, conversation_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            return cur.rowcount > 0

    # ---------- Messages & Feedback ----------

    @staticmethod
    def _serialize_hits(hits: list[Hit]) -> str:
        payload = [
            {
                "source": h.chunk.source,
                "page": h.chunk.page,
                "chunk_id": h.chunk.chunk_id,
                "text": h.chunk.text,
                "score": round(float(h.score), 4),
            }
            for h in hits
        ]
        return json.dumps(payload, ensure_ascii=False)

    @staticmethod
    def _deserialize_sources(raw: str) -> list[dict]:
        try:
            items = json.loads(raw or "[]")
            return items if isinstance(items, list) else []
        except json.JSONDecodeError:
            return []

    def add_message(
        self,
        conversation_id: int,
        role: str,
        content: str,
        answer_mode: str = "",
        model_used: str = "",
        hits: list[Hit] | None = None,
        latency_ms: int = 0,
    ) -> dict:
        hits = hits or []
        top_score = max((float(h.score) for h in hits), default=0.0)
        now = _utc_now()
        sources_json = self._serialize_hits(hits)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO messages
                    (conversation_id, role, content, answer_mode, model_used,
                     sources_json, top_score, latency_ms, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    conversation_id,
                    role,
                    content,
                    answer_mode,
                    model_used,
                    sources_json,
                    top_score,
                    int(latency_ms),
                    now,
                ),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
            msg_id = int(cur.lastrowid)

        return {
            "id": msg_id,
            "conversation_id": conversation_id,
            "role": role,
            "content": content,
            "answer_mode": answer_mode,
            "model_used": model_used,
            "sources": self._deserialize_sources(sources_json),
            "top_score": round(top_score, 4),
            "latency_ms": int(latency_ms),
            "feedback": 0,
            "created_at": now,
        }

    def get_messages(self, conversation_id: int) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE conversation_id = ? ORDER BY id ASC",
                (conversation_id,),
            ).fetchall()
            result: list[dict] = []
            for r in rows:
                d = dict(r)
                d["sources"] = self._deserialize_sources(d.pop("sources_json", "[]"))
                result.append(d)
            return result

    def set_feedback(self, message_id: int, value: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("UPDATE messages SET feedback = ? WHERE id = ?", (value, message_id))
            return cur.rowcount > 0

    # ---------- Documents ----------

    def get_document_by_hash(self, content_hash: str) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE content_hash = ?",
                (content_hash,),
            ).fetchone()
            return dict(row) if row else None

    def get_document(self, doc_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def create_document(
        self,
        filename: str,
        content_hash: str,
        size_bytes: int,
        page_count: int,
        chunk_count: int,
        folder_name: str = "",
    ) -> dict:
        now = _utc_now()
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO documents
                    (filename, folder_name, content_hash, size_bytes, page_count, chunk_count, indexed_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (filename, folder_name, content_hash, size_bytes, page_count, chunk_count, now),
            )
            doc_id = int(cur.lastrowid)
        return {
            "id": doc_id,
            "filename": filename,
            "folder_name": folder_name,
            "content_hash": content_hash,
            "size_bytes": size_bytes,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "indexed_at": now,
        }

    def list_documents(self, limit: int = 100) -> list[dict]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM documents ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def delete_document(self, doc_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            return cur.rowcount > 0
