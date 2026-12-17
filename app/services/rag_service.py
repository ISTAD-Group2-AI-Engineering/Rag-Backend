"""Service layer coordinating PDF ingestion, persistent vector index, SQLite history, and Ollama chat."""
from __future__ import annotations

import hashlib
import inspect
import json
import re
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from app.config import SETTINGS, Settings
from app.core.chunking import build_chunks
from app.core.claude_client import AnthropicClient
from app.core.code_loader import (
    CodeExtractionError,
    build_code_chunks,
    decode_code_bytes,
    sanitize_code_filename,
)
from app.core.llm import OllamaClient, OllamaError, validate_citations
from app.core.models import Hit
from app.core.pdf_loader import (
    PDFExtractionError,
    extract_pages,
    is_slide_pdf,
    render_page_png,
)
from app.core.qdrant_store import QdrantVectorStore
from app.core.rag import answer_question, stream_answer_question
from app.core.retrieval import Embedder, VectorIndex
from app.db import RAGDatabase
from app.services.code_review_service import CodeReviewService

SAFE_FILENAME_RE = re.compile(r"[^\w\-. \u1780-\u17FF]+", re.UNICODE)
VALID_MODEL_NAME_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._:/-]{0,119}$")


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "document.pdf").name
    cleaned = SAFE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned:
        cleaned = "document.pdf"
    if not cleaned.lower().endswith(".pdf"):
        cleaned = f"{cleaned}.pdf"
    return cleaned[:160]


def sanitize_folder_name(folder_name: str | None) -> str:
    if not folder_name:
        return ""
    # Keep nested display path safe (no traversal segments or unsafe chars)
    raw_parts = folder_name.replace("\\", "/").split("/")
    safe_parts: list[str] = []
    for part in raw_parts:
        part = part.strip()
        if not part or part in (".", ".."):
            continue
        cleaned = SAFE_FILENAME_RE.sub("_", part).strip(" .")
        if cleaned:
            safe_parts.append(cleaned[:60])
    return "/".join(safe_parts)[:120]


def _serialize_hits_list(hits: list[Hit]) -> list[dict]:
    return [
        {
            "source": h.chunk.source,
            "page": h.chunk.page,
            "chunk_id": h.chunk.chunk_id,
            "text": h.chunk.text,
            "score": round(float(h.score), 4),
        }
        for h in hits
    ]


def _model_is_installed(model_id: str, installed_models: list[str]) -> bool:
    installed_set = set(installed_models)
    if model_id in installed_set:
        return True
    if ":" not in model_id and f"{model_id}:latest" in installed_set:
        return True
    return False


class RAGService:
    """Thread-safe coordinator for documents, vector index, conversations, and Ollama RAG."""

    def __init__(
        self,
        settings: Settings = SETTINGS,
        db: RAGDatabase | None = None,
        ollama: OllamaClient | None = None,
        embedder: Embedder | None = None,
        anthropic: AnthropicClient | None = None,
    ):
        self.settings = settings
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.settings.index_dir.mkdir(parents=True, exist_ok=True)

        self.db = db or RAGDatabase(self.settings.db_path)
        self.ollama = ollama or OllamaClient(
            base_url=self.settings.ollama_base_url,
            timeout=self.settings.request_timeout,
        )
        self.anthropic = anthropic or AnthropicClient(
            api_key=self.settings.anthropic_api_key,
            base_url=self.settings.anthropic_base_url,
            anthropic_version=self.settings.anthropic_version,
            default_model=self.settings.claude_default_model,
            timeout=self.settings.request_timeout,
        )
        self._lock = threading.RLock()
        self._embedder_lock = threading.Lock()
        self._pull_lock = threading.Lock()
        self._pull_jobs: dict[str, dict] = {}
        self._pull_controls: dict[str, dict] = {}
        self._embedder: Embedder | None = embedder
        if self.settings.qdrant_url:
            self.vector_db_kind = "qdrant"
            self.index: VectorIndex | QdrantVectorStore = QdrantVectorStore(
                url=self.settings.qdrant_url,
                collection_name=self.settings.qdrant_collection,
                api_key=self.settings.qdrant_api_key or None,
            )
        else:
            self.vector_db_kind = "local"
            self.index = VectorIndex.load(self.settings.index_dir)

        self.code_reviewer = CodeReviewService(rag_service=self, anthropic=self.anthropic)

    def get_embedder(self) -> Embedder:
        if self._embedder is not None:
            return self._embedder
        with self._embedder_lock:
            if self._embedder is None:
                self._embedder = Embedder(self.settings.embedding_model)
            return self._embedder

    # ---------- Health & Models ----------

    def health(self) -> dict:
        reachable, installed = self.ollama.list_installed_models()
        docs = self.db.list_documents()
        qdrant_ok: bool | None = None
        if isinstance(self.index, QdrantVectorStore):
            qdrant_ok = self.index.is_reachable()
            chunk_count = self.index.count()
        else:
            with self._lock:
                chunk_count = self.index.count()
        return {
            "status": "ok",
            "ollama_reachable": reachable,
            "ollama_url": self.settings.ollama_base_url,
            "installed_models": installed,
            "default_model": self.settings.default_llm,
            "embedding_model": self.settings.embedding_model,
            "vector_db": self.vector_db_kind,
            "qdrant_reachable": qdrant_ok,
            "document_count": len(docs),
            "chunk_count": chunk_count,
        }

    def list_models(self) -> dict:
        reachable, installed = self.ollama.list_installed_models()
        items: list[dict] = []
        seen_ids: set[str] = set()
        show_only_installed = bool(installed)

        for opt in self.settings.model_options:
            is_ready = _model_is_installed(opt.model_id, installed)
            if show_only_installed and not is_ready:
                continue
            seen_ids.add(opt.model_id)
            seen_ids.add(f"{opt.model_id}:latest")
            items.append(
                {
                    "label": opt.label,
                    "model_id": opt.model_id,
                    "description_en": opt.description_en,
                    "description_km": opt.description_km,
                    "installed": is_ready,
                    "is_curated": True,
                }
            )

        for name in installed:
            if name in seen_ids:
                continue
            items.append(
                {
                    "label": name,
                    "model_id": name,
                    "description_en": "Installed in Ollama",
                    "description_km": "បានដំឡើងក្នុង Ollama",
                    "installed": True,
                    "is_curated": False,
                }
            )

        return {
            "ollama_reachable": reachable,
            "default_model": self.settings.default_llm,
            "models": items,
        }

    def _validate_model_name(self, model_name: str) -> str:
        cleaned = (model_name or "").strip()
        if not VALID_MODEL_NAME_RE.match(cleaned):
            raise ValueError(
                "Invalid Ollama model name. Use standard model tags such as 'gemma3:1b' or 'qwen2.5:1.5b'."
            )
        return cleaned

    def start_model_pull(self, model_name: str) -> dict:
        clean_name = self._validate_model_name(model_name)
        cancel_event = threading.Event()
        control: dict = {"cancel": cancel_event, "close": None}

        with self._pull_lock:
            existing = self._pull_jobs.get(clean_name)
            if existing and existing["state"] == "pulling":
                return dict(existing)

            job = {
                "model": clean_name,
                "state": "pulling",
                "status": "starting download...",
                "completed": 0,
                "total": 0,
                "percent": 0.0,
                "error": None,
            }
            self._pull_jobs[clean_name] = job
            self._pull_controls[clean_name] = control

        def _register_closer(closer: Callable[[], None]) -> None:
            should_close = False
            with self._pull_lock:
                if self._pull_controls.get(clean_name) is control:
                    control["close"] = closer
                    should_close = cancel_event.is_set()
            if should_close:
                try:
                    closer()
                except Exception:
                    pass

        def _iter_pull_events() -> Iterator[dict]:
            fn = self.ollama.stream_pull_model
            try:
                params = inspect.signature(fn).parameters
            except (TypeError, ValueError):
                params = {}
            kwargs: dict = {}
            if "cancel_event" in params:
                kwargs["cancel_event"] = cancel_event
            if "register_closer" in params:
                kwargs["register_closer"] = _register_closer
            return fn(clean_name, **kwargs)

        def _worker() -> None:
            try:
                for event in _iter_pull_events():
                    if cancel_event.is_set():
                        break
                    status_text = str(event.get("status", "pulling..."))
                    completed = int(event.get("completed") or 0)
                    total = int(event.get("total") or 0)
                    with self._pull_lock:
                        if self._pull_controls.get(clean_name) is not control:
                            return
                        if cancel_event.is_set():
                            break
                        cur = self._pull_jobs.get(clean_name)
                        if not cur:
                            continue
                        cur["status"] = status_text
                        if total > 0:
                            cur["completed"] = completed
                            cur["total"] = total
                            cur["percent"] = round(min(100.0, (completed / total) * 100.0), 1)
                with self._pull_lock:
                    if self._pull_controls.get(clean_name) is not control:
                        return
                    cur = self._pull_jobs.get(clean_name)
                    if cur:
                        if cancel_event.is_set():
                            cur["state"] = "cancelled"
                            cur["status"] = "cancelled"
                            cur["error"] = None
                        else:
                            cur["state"] = "done"
                            cur["status"] = "ready"
                            cur["percent"] = 100.0
                            cur["error"] = None
            except Exception as exc:
                with self._pull_lock:
                    if self._pull_controls.get(clean_name) is not control:
                        return
                    cur = self._pull_jobs.get(clean_name)
                    if cur:
                        if cancel_event.is_set():
                            cur["state"] = "cancelled"
                            cur["status"] = "cancelled"
                            cur["error"] = None
                        else:
                            cur["state"] = "error"
                            cur["status"] = "failed"
                            cur["error"] = str(exc)
            finally:
                with self._pull_lock:
                    if self._pull_controls.get(clean_name) is control:
                        self._pull_controls.pop(clean_name, None)

        thread = threading.Thread(target=_worker, name=f"ollama-pull-{clean_name}", daemon=True)
        thread.start()
        return dict(job)

    def cancel_model_pull(self, model_name: str) -> dict | None:
        clean_name = self._validate_model_name(model_name)
        closer: Callable[[], None] | None = None
        with self._pull_lock:
            job = self._pull_jobs.get(clean_name)
            if job is None:
                return None
            control = self._pull_controls.get(clean_name)
            if control is not None:
                control["cancel"].set()
                closer = control.get("close")
            if job["state"] == "pulling":
                job["state"] = "cancelled"
                job["status"] = "cancelled"
                job["error"] = None
            snapshot = dict(job)
        if closer is not None:
            try:
                closer()
            except Exception:
                pass
        return snapshot

    def get_pull_jobs(self) -> list[dict]:
        with self._pull_lock:
            return [dict(job) for job in self._pull_jobs.values()]

    def delete_model(self, model_name: str) -> None:
        clean_name = self._validate_model_name(model_name)
        self.cancel_model_pull(clean_name)
        self.ollama.delete_model(clean_name)
        with self._pull_lock:
            self._pull_jobs.pop(clean_name, None)

    # ---------- Documents ----------

    def ingest_pdf(self, filename: str, pdf_bytes: bytes, folder_name: str = "") -> dict:
        if len(pdf_bytes) == 0:
            raise PDFExtractionError("Uploaded file is empty.")
        if len(pdf_bytes) > self.settings.max_upload_bytes:
            raise PDFExtractionError(
                f"File exceeds maximum allowed size of {self.settings.max_upload_mb} MB."
            )

        safe_name = sanitize_filename(filename)
        safe_folder = sanitize_folder_name(folder_name)
        content_hash = hashlib.sha256(pdf_bytes).hexdigest()

        existing = self.db.get_document_by_hash(content_hash)
        if existing:
            return {**existing, "already_indexed": True}

        source_label = f"{safe_folder}/{safe_name}" if safe_folder else safe_name
        pages = extract_pages(source_label, pdf_bytes)
        if not pages:
            raise PDFExtractionError(
                "No selectable text was found in this PDF. Please upload a text-based PDF."
            )

        doc_record = self.db.create_document(
            filename=safe_name,
            folder_name=safe_folder,
            content_hash=content_hash,
            size_bytes=len(pdf_bytes),
            page_count=len(pages),
            chunk_count=0,  # updated after chunking
        )
        doc_id = doc_record["id"]
        chunks = build_chunks(
            pages,
            doc_id=doc_id,
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
        )

        if not chunks:
            self.db.delete_document(doc_id)
            raise PDFExtractionError("Could not build searchable chunks from this PDF.")

        try:
            embedder = self.get_embedder()
            with self._lock:
                self.index.add_chunks(chunks, embedder)
                self.index.save(self.settings.index_dir)
            # Persist original PDF on disk under uploads_dir
            stored_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
            stored_path.write_bytes(pdf_bytes)
            # Update chunk count accurately
            with self.db._connect() as conn:
                conn.execute(
                    "UPDATE documents SET chunk_count = ? WHERE id = ?",
                    (len(chunks), doc_id),
                )
        except Exception:
            stored_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            self.db.delete_document(doc_id)
            raise

        updated = self.db.get_document(doc_id) or doc_record
        return {**updated, "already_indexed": False}

    def ingest_code_file(self, filename: str, code_bytes: bytes, folder_name: str = "") -> dict:
        """Index a source code file into the shared RAG vector store for cross-file code reviews."""
        code_text = decode_code_bytes(code_bytes, max_bytes=self.settings.code_review_max_bytes)
        safe_name = sanitize_code_filename(filename)
        safe_folder = sanitize_folder_name(folder_name)
        content_hash = hashlib.sha256(code_bytes).hexdigest()

        existing = self.db.get_document_by_hash(content_hash)
        if existing:
            return {**existing, "already_indexed": True}

        source_label = f"{safe_folder}/{safe_name}" if safe_folder else safe_name
        line_count = len(code_text.splitlines())

        doc_record = self.db.create_document(
            filename=safe_name,
            folder_name=safe_folder,
            doc_type="code",
            content_hash=content_hash,
            size_bytes=len(code_bytes),
            page_count=line_count,
            chunk_count=0,
        )
        doc_id = doc_record["id"]
        chunks = build_code_chunks(
            source_label=source_label,
            code_text=code_text,
            doc_id=doc_id,
            max_lines=self.settings.code_chunk_lines,
            overlap_lines=self.settings.code_chunk_overlap_lines,
        )
        if not chunks:
            self.db.delete_document(doc_id)
            raise CodeExtractionError("Could not build searchable code chunks from this file.")

        try:
            embedder = self.get_embedder()
            with self._lock:
                self.index.add_chunks(chunks, embedder)
                self.index.save(self.settings.index_dir)
            stored_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
            stored_path.write_bytes(code_bytes)
            with self.db._connect() as conn:
                conn.execute(
                    "UPDATE documents SET chunk_count = ? WHERE id = ?",
                    (len(chunks), doc_id),
                )
        except Exception:
            stored_path = self.settings.uploads_dir / f"{doc_id}_{safe_name}"
            if stored_path.exists():
                stored_path.unlink(missing_ok=True)
            self.db.delete_document(doc_id)
            raise

        updated = self.db.get_document(doc_id) or doc_record
        return {**updated, "already_indexed": False}

    def list_documents(self, doc_type: str | None = None) -> list[dict]:
        return [{**d, "already_indexed": False} for d in self.db.list_documents(doc_type=doc_type)]

    def _resolve_stored_pdf(self, doc: dict) -> Path | None:
        uploads_root = self.settings.uploads_dir.resolve()
        candidate = (uploads_root / f"{doc['id']}_{doc['filename']}").resolve()
        if candidate.parent == uploads_root and candidate.exists() and candidate.is_file():
            return candidate
        return None

    def get_document_content(self, doc_id: int) -> dict | None:
        doc = self.db.get_document(doc_id)
        if not doc:
            return None

        pages_out: list[dict] = []
        slide_mode = False
        stored_file = self._resolve_stored_pdf(doc)
        is_code = (doc.get("doc_type") or "pdf") == "code"

        if is_code and stored_file is not None:
            try:
                text = decode_code_bytes(stored_file.read_bytes(), max_bytes=self.settings.code_review_max_bytes)
                pages_out = [{"page": 1, "text": text}]
            except CodeExtractionError:
                pages_out = []
        # Primary source for PDFs: original stored PDF on disk (exact full page/slide text)
        elif stored_file is not None:
            try:
                pdf_bytes = stored_file.read_bytes()
                slide_mode = is_slide_pdf(pdf_bytes)
                extracted = extract_pages(doc["filename"], pdf_bytes, enable_ocr=False)
                pages_out = [{"page": p.page, "text": p.text} for p in extracted]
            except PDFExtractionError:
                pages_out = []

        # Merge fallback chunks from Qdrant/VectorIndex for any OCR-only slides missing direct text
        if not is_code or not pages_out:
            chunks = self.index.get_document_chunks(doc_id)
            if chunks:
                by_page: dict[int, list[str]] = {}
                for chunk in chunks:
                    by_page.setdefault(chunk.page, []).append(chunk.text)
                existing_pages = {p["page"]: p["text"] for p in pages_out}
                for page_num, texts in sorted(by_page.items()):
                    if page_num not in existing_pages or not existing_pages[page_num].strip():
                        existing_pages[page_num] = "\n\n".join(texts)
                pages_out = [
                    {"page": page_num, "text": text}
                    for page_num, text in sorted(existing_pages.items())
                ]

        return {
            "id": doc["id"],
            "filename": doc["filename"],
            "folder_name": doc.get("folder_name", ""),
            "page_count": doc["page_count"],
            "chunk_count": doc["chunk_count"],
            "is_slide": slide_mode,
            "has_pdf_file": (stored_file is not None) and (not is_code),
            "pages": pages_out,
        }

    def get_document_page_image(self, doc_id: int, page_number: int) -> bytes | None:
        doc = self.db.get_document(doc_id)
        if not doc:
            return None
        stored_pdf = self._resolve_stored_pdf(doc)
        if stored_pdf is None:
            return None
        return render_page_png(stored_pdf.read_bytes(), page_number=page_number, dpi=150)

    def delete_document(self, doc_id: int) -> bool:
        doc = self.db.get_document(doc_id)
        if not doc:
            return False
        with self._lock:
            self.index.remove_document(doc_id)
            self.index.save(self.settings.index_dir)
        stored_path = self.settings.uploads_dir / f"{doc_id}_{doc['filename']}"
        stored_path.unlink(missing_ok=True)
        return self.db.delete_document(doc_id)

    # ---------- Chat Helpers ----------

    def _prepare_conversation_and_history(
        self,
        conversation_id: int | None,
        user_text: str,
        mode: str,
    ) -> tuple[dict, str | None, list[dict], dict]:
        if conversation_id is not None:
            conv = self.db.get_conversation(conversation_id)
            if conv is None:
                raise KeyError(f"Conversation {conversation_id} not found.")
        else:
            title = user_text.strip().replace("\n", " ")[:52] or "New Chat"
            conv = self.db.create_conversation(title=title, mode=mode)

        prior_messages = self.db.get_messages(conv["id"])
        previous_question = next(
            (m["content"] for m in reversed(prior_messages) if m["role"] == "user"),
            None,
        )
        history = [{"role": m["role"], "content": m["content"]} for m in prior_messages[-8:]]

        # Auto-title if conversation still has default title and this is the first message
        if len(prior_messages) == 0 and conv["title"] in ("New Chat", "ការជជែកថ្មី"):
            auto_title = user_text.strip().replace("\n", " ")[:52] or conv["title"]
            renamed = self.db.rename_conversation(conv["id"], auto_title)
            if renamed:
                conv = renamed

        user_msg = self.db.add_message(
            conversation_id=conv["id"],
            role="user",
            content=user_text,
        )
        return conv, previous_question, history, user_msg

    # ---------- Sync & Streaming Chat ----------

    def chat(
        self,
        message: str,
        conversation_id: int | None = None,
        model: str | None = None,
        mode: str = "auto",
        top_k: int = 4,
        min_score: float = 0.76,
        language: str = "en",
        doc_ids: list[int] | None = None,
    ) -> dict:
        selected_model = (model or self.settings.default_llm).strip()
        scoped_doc_ids = set(doc_ids) if doc_ids else None
        conv, previous_question, history, user_msg = self._prepare_conversation_and_history(
            conversation_id=conversation_id,
            user_text=message,
            mode=mode,
        )

        embedder = self.get_embedder() if (mode != "general" and self.index.has_chunks()) else None
        started = time.perf_counter()
        answer = answer_question(
            question=message,
            previous_question=previous_question,
            index=self.index,
            embedder=embedder,
            ollama=self.ollama,
            model_name=selected_model,
            top_k=top_k,
            min_score=min_score,
            mode=mode,
            history=history,
            ui_language=language,
            doc_ids=scoped_doc_ids,
        )
        latency_ms = int((time.perf_counter() - started) * 1000)

        assistant_msg = self.db.add_message(
            conversation_id=conv["id"],
            role="assistant",
            content=answer.text,
            answer_mode=answer.mode,
            model_used=selected_model,
            hits=answer.hits,
            latency_ms=latency_ms,
        )

        return {
            "conversation_id": conv["id"],
            "conversation_title": conv["title"],
            "user_message": user_msg,
            "assistant_message": assistant_msg,
        }

    def chat_stream(
        self,
        message: str,
        conversation_id: int | None = None,
        model: str | None = None,
        mode: str = "auto",
        top_k: int = 4,
        min_score: float = 0.76,
        language: str = "en",
        doc_ids: list[int] | None = None,
    ) -> Iterator[str]:
        """Yield Server-Sent Events (SSE) for real-time token streaming."""
        selected_model = (model or self.settings.default_llm).strip()
        scoped_doc_ids = set(doc_ids) if doc_ids else None
        conv, previous_question, history, user_msg = self._prepare_conversation_and_history(
            conversation_id=conversation_id,
            user_text=message,
            mode=mode,
        )

        embedder = self.get_embedder() if (mode != "general" and self.index.has_chunks()) else None
        started = time.perf_counter()

        try:
            hits, resolved_mode, token_iter = stream_answer_question(
                question=message,
                previous_question=previous_question,
                index=self.index,
                embedder=embedder,
                ollama=self.ollama,
                model_name=selected_model,
                top_k=top_k,
                min_score=min_score,
                mode=mode,
                history=history,
                ui_language=language,
                doc_ids=scoped_doc_ids,
            )

            meta_payload = {
                "conversation_id": conv["id"],
                "conversation_title": conv["title"],
                "user_message": user_msg,
                "answer_mode": resolved_mode,
                "model_used": selected_model,
                "sources": _serialize_hits_list(hits),
            }
            yield f"event: meta\ndata: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

            parts: list[str] = []
            for token in token_iter:
                parts.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"

            full_text = "".join(parts).strip()
            if not full_text:
                raise OllamaError("Ollama returned an empty response. Try again.", status_code=502)
            if hits:
                full_text = validate_citations(full_text, hits, strict=False)
            latency_ms = int((time.perf_counter() - started) * 1000)

            assistant_msg = self.db.add_message(
                conversation_id=conv["id"],
                role="assistant",
                content=full_text,
                answer_mode=resolved_mode,
                model_used=selected_model,
                hits=hits,
                latency_ms=latency_ms,
            )
            yield f"event: done\ndata: {json.dumps({'assistant_message': assistant_msg}, ensure_ascii=False)}\n\n"

        except OllamaError as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception:
            yield f"event: error\ndata: {json.dumps({'detail': 'Unexpected server error while generating response.'})}\n\n"
