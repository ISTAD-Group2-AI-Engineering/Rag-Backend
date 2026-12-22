"""FastAPI entrypoint for the Ollama RAG backend."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from app.config import SETTINGS
from app.core.claude_client import AnthropicError
from app.core.code_loader import CodeExtractionError, decode_code_bytes, is_supported_code_filename
from app.core.code_reviewer_agent import CodeFileInput
from app.core.github_loader import GitHubFetchError, fetch_github_code
from app.core.langgraph_reviewer import get_langgraph_topology
from app.core.llm import OllamaError
from app.core.pdf_loader import PDFExtractionError
from app.core.report_pdf import build_code_review_pdf
from app.core.review_tools import list_static_tool_specs
from app.schemas import (
    AgentCapabilitiesResponse,
    AgentGraphResponse,
    BatchUploadResponse,
    ChatRequest,
    ChatResponse,
    CodeReviewRequest,
    CodeReviewResponse,
    ConversationCreateRequest,
    ConversationRenameRequest,
    ConversationResponse,
    DocumentContentResponse,
    DocumentResponse,
    FeedbackRequest,
    GitHubFetchRequest,
    GitHubFetchResponse,
    HealthResponse,
    MessageResponse,
    ModelPullJobResponse,
    ModelsResponse,
    PullModelRequest,
    ToolSchemaResponse,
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

    @app.exception_handler(AnthropicError)
    async def anthropic_error_handler(_request: Request, exc: AnthropicError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(PDFExtractionError)
    async def pdf_error_handler(_request: Request, exc: PDFExtractionError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(CodeExtractionError)
    async def code_error_handler(_request: Request, exc: CodeExtractionError) -> JSONResponse:
        return JSONResponse(status_code=status.HTTP_400_BAD_REQUEST, content={"detail": str(exc)})

    @app.exception_handler(GitHubFetchError)
    async def github_error_handler(_request: Request, exc: GitHubFetchError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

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

    @app.post(
        "/api/models/pull/cancel",
        response_model=ModelPullJobResponse,
        tags=["Models"],
    )
    def cancel_pull_model(payload: PullModelRequest, svc: RAGService = Depends(get_service)):
        try:
            job = svc.cancel_model_pull(payload.model)
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        if job is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"No active download found for model '{payload.model}'.",
            )
        return job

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
    def list_documents(doc_type: str | None = None, svc: RAGService = Depends(get_service)):
        return svc.list_documents(doc_type=doc_type)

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

    # ---------- Codebase RAG Ingestion ----------

    @app.post(
        "/api/codebase/upload",
        response_model=DocumentResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Codebase RAG"],
    )
    async def upload_code_file(
        file: UploadFile = File(...),
        folder_name: str = Form(default=""),
        svc: RAGService = Depends(get_service),
    ):
        filename = file.filename or ""
        if not is_supported_code_filename(filename):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Unsupported source code file extension.",
            )
        code_bytes = await file.read()
        return await asyncio.to_thread(
            svc.ingest_code_file,
            filename=filename,
            code_bytes=code_bytes,
            folder_name=folder_name,
        )

    @app.post(
        "/api/codebase/upload-batch",
        response_model=BatchUploadResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Codebase RAG"],
    )
    async def upload_code_files_batch(
        files: list[UploadFile] = File(...),
        folder_names: list[str] | None = Form(default=None),
        svc: RAGService = Depends(get_service),
    ):
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please provide at least one source code file.",
            )
        if len(files) > 50:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You can upload up to 50 source code files at a time.",
            )

        uploaded: list[dict] = []
        errors: list[UploadFileError] = []
        for idx, file in enumerate(files):
            filename = file.filename or "file.txt"
            folder = (
                folder_names[idx]
                if folder_names and idx < len(folder_names)
                else ""
            )
            if not is_supported_code_filename(filename):
                errors.append(
                    UploadFileError(filename=filename, detail="Unsupported source code file extension.")
                )
                continue
            try:
                code_bytes = await file.read()
                doc = await asyncio.to_thread(
                    svc.ingest_code_file,
                    filename=filename,
                    code_bytes=code_bytes,
                    folder_name=folder,
                )
                uploaded.append(doc)
            except CodeExtractionError as exc:
                errors.append(UploadFileError(filename=filename, detail=str(exc)))
            except Exception:
                errors.append(
                    UploadFileError(filename=filename, detail="Unexpected error while indexing code file.")
                )

        return BatchUploadResponse(uploaded=uploaded, errors=errors)

    # ---------- Claude-Style RAG Code Reviewer Agent ----------

    @app.get(
        "/api/agent/capabilities",
        response_model=AgentCapabilitiesResponse,
        tags=["Code Reviewer Agent"],
    )
    def agent_capabilities(svc: RAGService = Depends(get_service)):
        return svc.code_reviewer.capabilities()

    @app.get(
        "/api/agent/tools",
        response_model=list[ToolSchemaResponse],
        tags=["Code Reviewer Agent"],
    )
    def agent_tools():
        """List all Pydantic-validated code-review tools and their Anthropic/Ollama JSON schemas."""
        return list_static_tool_specs()

    @app.get(
        "/api/agent/graph",
        response_model=AgentGraphResponse,
        tags=["Code Reviewer Agent"],
    )
    def agent_graph():
        """Inspect the compiled LangGraph StateGraph nodes, conditional edges, and Mermaid diagram."""
        return get_langgraph_topology()

    @app.post(
        "/api/agent/review",
        response_model=CodeReviewResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Code Reviewer Agent"],
    )
    def review_code(payload: CodeReviewRequest, svc: RAGService = Depends(get_service)):
        file_inputs = (
            [
                CodeFileInput(
                    filename=f.filename,
                    content=f.content,
                    language=f.language or "",
                )
                for f in payload.files
            ]
            if payload.files
            else None
        )
        try:
            return svc.code_reviewer.review(
                code=payload.code,
                filename=payload.filename,
                code_language=payload.code_language,
                files=file_inputs,
                diff=payload.diff,
                title=payload.title,
                focus=payload.focus,
                strictness=payload.strictness,
                instructions=payload.instructions,
                language=payload.language,
                provider=payload.provider,
                model=payload.model,
                include_rag=payload.include_rag,
                include_static_analysis=payload.include_static_analysis,
                use_tool_calling=payload.use_tool_calling,
                max_iterations=payload.max_iterations,
                max_tool_calls=payload.max_tool_calls,
                max_verify_rounds=payload.max_verify_rounds,
                top_k=payload.top_k,
                min_score=payload.min_score,
                doc_ids=payload.doc_ids,
                conversation_id=payload.conversation_id,
                save_to_conversation=payload.save_to_conversation,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except KeyError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @app.post("/api/agent/review/stream", tags=["Code Reviewer Agent"])
    def review_code_stream(payload: CodeReviewRequest, svc: RAGService = Depends(get_service)):
        if payload.conversation_id is not None and svc.db.get_conversation(payload.conversation_id) is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Conversation not found.")
        if not (payload.code or payload.files or payload.diff):
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please provide `code`, `files`, or `diff` to review.",
            )

        file_inputs = (
            [
                CodeFileInput(
                    filename=f.filename,
                    content=f.content,
                    language=f.language or "",
                )
                for f in payload.files
            ]
            if payload.files
            else None
        )
        generator = svc.code_reviewer.stream_review(
            code=payload.code,
            filename=payload.filename,
            code_language=payload.code_language,
            files=file_inputs,
            diff=payload.diff,
            title=payload.title,
            focus=payload.focus,
            strictness=payload.strictness,
            instructions=payload.instructions,
            language=payload.language,
            provider=payload.provider,
            model=payload.model,
            include_rag=payload.include_rag,
            include_static_analysis=payload.include_static_analysis,
            use_tool_calling=payload.use_tool_calling,
            max_iterations=payload.max_iterations,
            max_tool_calls=payload.max_tool_calls,
            max_verify_rounds=payload.max_verify_rounds,
            top_k=payload.top_k,
            min_score=payload.min_score,
            doc_ids=payload.doc_ids,
            conversation_id=payload.conversation_id,
            save_to_conversation=payload.save_to_conversation,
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

    @app.post(
        "/api/agent/review/upload",
        response_model=CodeReviewResponse,
        status_code=status.HTTP_201_CREATED,
        tags=["Code Reviewer Agent"],
    )
    async def review_uploaded_files(
        files: list[UploadFile] = File(...),
        instructions: str = Form(default=""),
        strictness: str = Form(default="balanced"),
        language: str = Form(default="en"),
        provider: str = Form(default="auto"),
        model: str | None = Form(default=None),
        include_rag: bool = Form(default=True),
        svc: RAGService = Depends(get_service),
    ):
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Please upload at least one source code or diff file.",
            )
        if len(files) > 15:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="You can review up to 15 uploaded files at once.",
            )

        diff_text: str | None = None
        code_inputs: list[CodeFileInput] = []
        for file in files:
            fname = file.filename or "file.txt"
            if not is_supported_code_filename(fname):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unsupported file type for code review: {fname}",
                )
            raw = await file.read()
            decoded = decode_code_bytes(raw, max_bytes=svc.settings.code_review_max_bytes)
            if fname.lower().endswith((".diff", ".patch")) and len(files) == 1:
                diff_text = decoded
            else:
                code_inputs.append(CodeFileInput(filename=fname, content=decoded))

        return await asyncio.to_thread(
            svc.code_reviewer.review,
            files=code_inputs or None,
            diff=diff_text,
            instructions=instructions,
            strictness=strictness if strictness in ("lenient", "balanced", "strict") else "balanced",
            language="km" if language == "km" else "en",
            provider=provider if provider in ("auto", "ollama", "anthropic") else "auto",
            model=model,
            include_rag=include_rag,
        )

    @app.get(
        "/api/agent/reviews",
        response_model=list[CodeReviewResponse],
        tags=["Code Reviewer Agent"],
    )
    def list_code_reviews(limit: int = 50, svc: RAGService = Depends(get_service)):
        return svc.code_reviewer.list_reviews(limit=max(1, min(limit, 200)))

    @app.get(
        "/api/agent/reviews/{review_id}",
        response_model=CodeReviewResponse,
        tags=["Code Reviewer Agent"],
    )
    def get_code_review(review_id: int, svc: RAGService = Depends(get_service)):
        review = svc.code_reviewer.get_review(review_id)
        if review is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Code review not found.")
        return review

    @app.delete(
        "/api/agent/reviews/{review_id}",
        status_code=status.HTTP_204_NO_CONTENT,
        tags=["Code Reviewer Agent"],
    )
    def delete_code_review(review_id: int, svc: RAGService = Depends(get_service)):
        deleted = svc.code_reviewer.delete_review(review_id)
        if not deleted:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Code review not found.")

    @app.post(
        "/api/agent/github/fetch",
        response_model=GitHubFetchResponse,
        tags=["Code Reviewer Agent"],
    )
    async def fetch_github_repository(
        payload: GitHubFetchRequest,
        svc: RAGService = Depends(get_service),
    ):
        return await asyncio.to_thread(
            fetch_github_code,
            payload.url,
            branch_override=payload.branch,
            subpath_override=payload.subpath,
            max_files=payload.max_files,
            token=svc.settings.github_token,
        )

    @app.get(
        "/api/agent/reviews/{review_id}/report.pdf",
        tags=["Code Reviewer Agent"],
    )
    async def download_code_review_pdf(
        review_id: int,
        svc: RAGService = Depends(get_service),
    ):
        review = svc.code_reviewer.get_review(review_id)
        if review is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Code review not found.")
        pdf_bytes = await asyncio.to_thread(build_code_review_pdf, review)
        safe_slug = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in str(review.get("title") or f"review_{review_id}")
        ).strip("_")[:60] or f"review_{review_id}"
        return Response(
            content=pdf_bytes,
            media_type="application/pdf",
            headers={
                "Content-Disposition": f'attachment; filename="code-review-{review_id}-{safe_slug}.pdf"',
                "Cache-Control": "no-store",
            },
        )

    return app


app = create_app()
