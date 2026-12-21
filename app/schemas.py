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
    mode: Literal["auto", "rag", "general", "code_review"] = "auto"


class ConversationRenameRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class DocumentResponse(BaseModel):
    id: int
    filename: str
    folder_name: str = ""
    doc_type: str = "pdf"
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
    message: str = Field(..., min_length=1, max_length=16000)
    model: str | None = Field(default=None, min_length=1, max_length=120)
    mode: Literal["auto", "rag", "general", "code_review"] = "auto"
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
    state: Literal["pulling", "done", "error", "cancelled"]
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


# ---------- Code Reviewer Agent Schemas ----------


class CodeFileItem(BaseModel):
    filename: str = Field(..., min_length=1, max_length=200)
    content: str = Field(..., min_length=1, max_length=200_000)
    language: str | None = Field(default=None, max_length=40)


class CodeReviewRequest(BaseModel):
    code: str | None = Field(default=None, max_length=200_000)
    filename: str | None = Field(default=None, max_length=200)
    code_language: str | None = Field(default=None, max_length=40)
    files: list[CodeFileItem] | None = Field(default=None, max_length=15)
    diff: str | None = Field(default=None, max_length=250_000)
    title: str | None = Field(default=None, max_length=120)
    focus: list[str] = Field(
        default_factory=lambda: ["bugs", "security", "performance", "guidelines"]
    )
    strictness: Literal["lenient", "balanced", "strict"] = "balanced"
    instructions: str = Field(default="", max_length=2000)
    language: Literal["en", "km"] = "en"
    provider: Literal["auto", "ollama", "anthropic"] = "auto"
    model: str | None = Field(default=None, min_length=1, max_length=120)
    include_rag: bool = True
    include_static_analysis: bool = True
    use_tool_calling: bool = True
    max_iterations: int = Field(default=5, ge=1, le=10)
    max_tool_calls: int = Field(default=8, ge=1, le=20)
    max_verify_rounds: int = Field(default=2, ge=0, le=3)
    top_k: int = Field(default=5, ge=1, le=15)
    min_score: float = Field(default=0.55, ge=0.0, le=1.0)
    doc_ids: list[int] | None = None
    conversation_id: int | None = None
    save_to_conversation: bool = True


class ReviewFindingItem(BaseModel):
    file: str
    line: int | None = None
    severity: Literal["critical", "high", "medium", "low", "info"] = "medium"
    category: str = "bug"
    title: str
    description: str
    suggestion: str = ""
    source_citation: str = ""


class AgentStepItem(BaseModel):
    step: str
    status: str
    summary: str
    duration_ms: int = 0


class ReviewPlanItem(BaseModel):
    goal: str
    filenames: list[str] = Field(default_factory=list)
    code_language: str = "text"
    focus_areas: list[str] = Field(default_factory=list)
    planned_steps: list[str] = Field(default_factory=list)
    available_tools: list[str] = Field(default_factory=list)
    max_iterations: int = 5
    max_tool_calls: int = 8


class ToolCallAuditItem(BaseModel):
    iteration: int
    tool_call_id: str = ""
    tool_name: str
    arguments: dict = Field(default_factory=dict)
    ok: bool
    output: dict = Field(default_factory=dict)
    error: str = ""
    duration_ms: int = 0


class ToolSchemaResponse(BaseModel):
    name: str
    description: str
    input_schema: dict
    output_schema: dict
    anthropic_schema: dict
    ollama_schema: dict


class AgentGraphEdgeItem(BaseModel):
    source: str
    target: str
    conditional: bool = False


class AgentGraphResponse(BaseModel):
    framework: str
    pattern: str
    nodes: list[str]
    edges: list[AgentGraphEdgeItem]
    mermaid: str


class CodeReviewResponse(BaseModel):
    id: int
    conversation_id: int | None = None
    title: str
    input_type: str
    code_language: str
    filenames: list[str] = Field(default_factory=list)
    provider: str
    model_used: str
    verdict: str
    overall_score: int
    summary: str
    review_markdown: str
    patched_code: str = ""
    findings: list[ReviewFindingItem] = Field(default_factory=list)
    sources: list[SourceItem] = Field(default_factory=list)
    trace: list[AgentStepItem] = Field(default_factory=list)
    plan: ReviewPlanItem | None = None
    tool_calls: list[ToolCallAuditItem] = Field(default_factory=list)
    latency_ms: int = 0
    created_at: str


class AgentCapabilitiesResponse(BaseModel):
    agent: str
    default_provider: str
    default_model: str
    providers: dict
    rag: dict
    tools: list[str] = Field(default_factory=list)
    agent_loop: dict = Field(default_factory=dict)
    supported_focus: list[str]
    supported_strictness: list[str]
    supported_inputs: list[str]


class GitHubFetchRequest(BaseModel):
    url: str = Field(..., min_length=5, max_length=500)
    branch: str | None = Field(default=None, max_length=120)
    subpath: str | None = Field(default=None, max_length=300)
    max_files: int = Field(default=15, ge=1, le=25)


class GitHubFetchedFileItem(BaseModel):
    filename: str
    content: str
    language: str
    line_count: int
    size_bytes: int


class GitHubFetchResponse(BaseModel):
    repo: str
    branch: str
    subpath: str = ""
    total_matched: int
    skipped_count: int = 0
    files: list[GitHubFetchedFileItem] = Field(default_factory=list)
