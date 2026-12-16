"""Pydantic v2 request and response schemas for the FastAPI RAG API."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    source: str
    page: int
    chunk_id: int = 0
    text: str
    score: float


class MessageResponse(BaseModel):
    id: int
    conversation_id: int
    role: Literal["user", "assistant"]
    content: str
    answer_mode: str = ""
    model_used: str = ""
    sources: list[SourceItem] = Field(default_factory=list)
    top_score: float = 0.0
    latency_ms: int = 0
    feedback: int = 0
    created_at: str


class ConversationResponse(BaseModel):
    id: int
    title: str
    mode: str
    created_at: str
    updated_at: str
    message_count: int = 0


class ConversationCreateRequest(BaseModel):
    title: str = Field(default="New Chat", min_length=1, max_length=80)
    mode: Literal["auto", "rag", "general"] = "auto"


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class DocumentResponse(BaseModel):
    id: int
    filename: str
    folder_name: str = ""
    content_hash: str
    size_bytes: int
    page_count: int
    chunk_count: int
    indexed_at: str
    already_indexed: bool = False


class UploadFileError(BaseModel):
    filename: str
    detail: str


class BatchUploadResponse(BaseModel):
    uploaded: list[DocumentResponse] = Field(default_factory=list)
    errors: list[UploadFileError] = Field(default_factory=list)


class DocumentPageItem(BaseModel):
    page: int
    text: str


class DocumentContentResponse(BaseModel):
    id: int
    filename: str
    folder_name: str = ""
    page_count: int
    chunk_count: int
    is_slide: bool = False
    has_pdf_file: bool = False
    pages: list[DocumentPageItem] = Field(default_factory=list)


class ChatRequest(BaseModel):
    conversation_id: int | None = None
    message: str = Field(..., min_length=1, max_length=8000)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    mode: Literal["auto", "rag", "general"] = "auto"
    top_k: int = Field(default=4, ge=1, le=10)
    min_score: float = Field(default=0.76, ge=0.0, le=1.0)
    language: Literal["en", "km"] = "en"
    doc_ids: list[int] | None = None


class ChatResponse(BaseModel):
    conversation_id: int
    conversation_title: str
    user_message: MessageResponse
    assistant_message: MessageResponse


class FeedbackRequest(BaseModel):
    value: Literal[-1, 0, 1]


class ModelItem(BaseModel):
    label: str
    model_id: str
    description_en: str
    description_km: str
    installed: bool
    is_curated: bool = True


class ModelsResponse(BaseModel):
    ollama_reachable: bool
    default_model: str
    models: list[ModelItem]


class PullModelRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=120)


class ModelPullJobResponse(BaseModel):
    model: str
    state: Literal["pulling", "done", "error"]
    status: str = ""
    completed: int = 0
    total: int = 0
    percent: float = 0.0
    error: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok"]
    ollama_reachable: bool
    ollama_url: str
    installed_models: list[str]
    default_model: str
    embedding_model: str
    vector_db: Literal["qdrant", "local"] = "local"
    qdrant_reachable: bool | None = None
    document_count: int
    chunk_count: int
