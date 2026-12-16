"""FastAPI entrypoint for the Ollama RAG backend."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.config import SETTINGS
from app.core.llm import OllamaError
from app.core.pdf_loader import PDFExtractionError
from app.schemas import (
    BatchUploadResponse,
    ChatRequest,
    ChatResponse,
    ConversationCreateRequest,
    ConversationRenameRequest,
    ConversationResponse,
    DocumentContentResponse,
    DocumentResponse,
    FeedbackRequest,
    HealthResponse,
    MessageResponse,
    ModelPullJobResponse,
    ModelsResponse,
    PullModelRequest,
    UploadFileError,
)
from app.services.rag_service import RAGService

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("rag_backend")

_service: RAGService | None = None


def get_service() -> RAGService:
    global _service
    if _service is None:
        _service = RAGService(settings=SETTINGS)
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    svc = get_service()
    logger.info(
        "RAG Backend started | Ollama=%s | VectorDB=%s | Embedding=%s | IndexedChunks=%d",
        svc.settings.ollama_base_url,
        svc.vector_db_kind,
        svc.settings.embedding_model,
        svc.index.count(),
    )
    yield


def create_app(service: RAGService | None = None) -> FastAPI:
    app = FastAPI(
        title="Studio Reviewer API",
        description="Bilingual (Khmer & English) Ollama RAG backend powered by FastAPI.",
        version="1.0.0",
        lifespan=lifespan,
    )

    if service is not None:
        app.dependency_overrides[get_service] = lambda: service

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(SETTINGS.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(OllamaError)
    async def ollama_error_handler(_request: Request, exc: OllamaError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(PDFExtractionError)
    async def pdf_error_handler(_request: Request, exc: PDFExtractionError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    # ---------- Health & Models ----------

    @app.get("/api/health", response_model=HealthResponse, tags=["System"])
    def health(svc: RAGService = Depends(get_service)):
        return svc.health()

    @app.get("/api/models", response_model=ModelsResponse, tags=["Models"])
    def list_models(svc: RAGService = Depends(get_service)):
        return svc.list_models()

    @app.post(
        "/api/models/pull",
        response_model=ModelPullJobResponse,
        status_code=status.HTTP_202_ACCEPTED,
        tags=["Models"],
    )
    def pull_model(payload: PullModelRequest, svc: RAGService = Depends(get_service)):
        try:
            return svc.start_model_pull(payload.model)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @app.get(
        "/api/models/pull/status",
        response_model=list[ModelPullJobResponse],
        tags=["Models"],
    )
    def pull_model_status(svc: RAGService = Depends(get_service)):
        return svc.get_pull_jobs()

    @app.delete(
        "/api/models/{model_name:path}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Models"],
    )
    def delete_model(model_name: str, svc: RAGService = Depends(get_service)):
        try:
            svc.delete_model(model_name)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    # ---------- Documents ----------

    @app.get("/api/documents", response_model=list[DocumentResponse], tags=["Documents"])
    def list_documents(svc: RAGService = Depends(get_service)):
        return svc.list_documents()

    @app.post(
        "/api/documents/upload",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_document(
        file: UploadFile = File(...),
        folder_name: str = Form(default=""),
        svc: RAGService = Depends(get_service),
    ):
        filename = file.filename or ""
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Only PDF files (.pdf) are supported.",
            )
        if file.content_type and file.content_type not in (
            "application/pdf",
            "application/octet-stream",
            "binary/octet-stream",
        ):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Invalid content type. Please upload a PDF file.",
            )

        pdf_bytes = await file.read()
        return await asyncio.to_thread(
            svc.ingest_pdf,
            filename=filename,
            pdf_bytes=pdf_bytes,
            folder_name=folder_name,
        )

    @app.post(
        "/api/documents/upload-batch",
        response_model=BatchUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Documents"],
    )
    async def upload_documents_batch(
        files: list[UploadFile] = File(...),
        folder_names: list[str] | None = Form(default=None),
        svc: RAGService = Depends(get_service),
    ):
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please provide at least one PDF file.",
            )
        if len(files) > 25:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You can upload up to 25 PDF files at a time.",
            )

        uploaded: list[dict] = []
        errors: list[UploadFileError] = []

        for idx, file in enumerate(files):
            filename = file.filename or "document.pdf"
            folder = (
                folder_names[idx]
                if folder_names and idx < len(folder_names)
                else ""
            )
            if not filename.lower().endswith(".pdf"):
                errors.append(
                    UploadFileError(filename=filename, detail="Only PDF files (.pdf) are supported.")
                )
                continue
            if file.content_type and file.content_type not in (
                "application/pdf",
                "application/octet-stream",
                "binary/octet-stream",
            ):
                errors.append(
                    UploadFileError(filename=filename, detail="Invalid content type; expected PDF.")
                )
                continue
            try:
                pdf_bytes = await file.read()
                doc = await asyncio.to_thread(
                    svc.ingest_pdf,
                    filename=filename,
                    pdf_bytes=pdf_bytes,
                    folder_name=folder,
                )
                uploaded.append(doc)
            except PDFExtractionError as exc:
                errors.append(UploadFileError(filename=filename, detail=str(exc)))
            except Exception:
                errors.append(
                    UploadFileError(filename=filename, detail="Unexpected error while indexing PDF.")
                )

        return BatchUploadResponse(uploaded=uploaded, errors=errors)

    @app.get(
        "/api/documents/{doc_id}/content",
        response_model=DocumentContentResponse,
        tags=["Documents"],
    )
    async def get_document_content(doc_id: int, svc: RAGService = Depends(get_service)):
        content = await asyncio.to_thread(svc.get_document_content, doc_id)
        if content is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")
        return content

    @app.get(
        "/api/documents/{doc_id}/pages/{page_number}/image",
        tags=["Documents"],
    )
    async def get_document_page_image(
        doc_id: int,
        page_number: int,
        svc: RAGService = Depends(get_service),
    ):
        if page_number < 1:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Page number must be >= 1.",
            )
        try:
            png_bytes = await asyncio.to_thread(svc.get_document_page_image, doc_id, page_number)
        except IndexError as exc:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Slide/page number out of range.",
            ) from exc
        if png_bytes is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="PDF file not found for visual slide preview.",
            )
        return Response(
            content=png_bytes,
            media_type="image/png",
            headers={"Cache-Control": "public, max-age=3600"},
        )

    @app.delete("/api/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["Documents"])
    def delete_document(doc_id: int, svc: RAGService = Depends(get_service)):
        deleted = svc.delete_document(doc_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Document not found.")

    # ---------- Conversations ----------

    @app.get("/api/conversations", response_model=list[ConversationResponse], tags=["Conversations"])
    def list_conversations(svc: RAGService = Depends(get_service)):
        return svc.db.list_conversations()

    @app.post(
        "/api/conversations",
        response_model=ConversationResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Conversations"],
    )
    def create_conversation(
        payload: ConversationCreateRequest,
        svc: RAGService = Depends(get_service),
    ):
        return svc.db.create_conversation(title=payload.title, mode=payload.mode)

    @app.get(
        "/api/conversations/{conversation_id}/messages",
        response_model=list[MessageResponse],
        tags=["Conversations"],
    )
    def get_conversation_messages(conversation_id: int, svc: RAGService = Depends(get_service)):
        if svc.db.get_conversation(conversation_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return svc.db.get_messages(conversation_id)

    @app.patch(
        "/api/conversations/{conversation_id}",
        response_model=ConversationResponse,
        tags=["Conversations"],
    )
    def rename_conversation(
        conversation_id: int,
        payload: ConversationRenameRequest,
        svc: RAGService = Depends(get_service),
    ):
        updated = svc.db.rename_conversation(conversation_id, payload.title)
        if updated is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        return updated

    @app.delete(
        "/api/conversations/{conversation_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Conversations"],
    )
    def delete_conversation(conversation_id: int, svc: RAGService = Depends(get_service)):
        deleted = svc.db.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

    # ---------- Chat & Feedback ----------

    @app.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    def chat(payload: ChatRequest, svc: RAGService = Depends(get_service)):
        try:
            return svc.chat(
                message=payload.message,
                conversation_id=payload.conversation_id,
                model=payload.model,
                mode=payload.mode,
                top_k=payload.top_k,
                min_score=payload.min_score,
                language=payload.language,
                doc_ids=payload.doc_ids,
            )
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/chat/stream", tags=["Chat"])
    def chat_stream(payload: ChatRequest, svc: RAGService = Depends(get_service)):
        if payload.conversation_id is not None and svc.db.get_conversation(payload.conversation_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")

        generator = svc.chat_stream(
            message=payload.message,
            conversation_id=payload.conversation_id,
            model=payload.model,
            mode=payload.mode,
            top_k=payload.top_k,
            min_score=payload.min_score,
            language=payload.language,
            doc_ids=payload.doc_ids,
        )
        return StreamingResponse(
            generator,
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.post("/api/messages/{message_id}/feedback", status_code=status.HTTP_204_NO_CONTENT, tags=["Chat"])
    def set_feedback(
        message_id: int,
        payload: FeedbackRequest,
        svc: RAGService = Depends(get_service),
    ):
        updated = svc.db.set_feedback(message_id, payload.value)
        if not updated:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Message not found.")

    return app


app = create_app()
