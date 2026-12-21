"""Environment-driven settings for the FastAPI RAG backend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelOption:
    label: str
    model_id: str
    description_en: str
    description_km: str


CURATED_MODEL_OPTIONS: tuple[ModelOption, ...] = (
    ModelOption(
        label="Gemma 3 1B",
        model_id="gemma3:1b",
        description_en="Fast & lightweight — best Khmer & English for cloud",
        description_km="ស្រាល និងលឿន — ល្អបំផុតសម្រាប់ភាសាខ្មែរ និងអង់គ្លេស",
    ),
    ModelOption(
        label="Qwen 2.5 1.5B",
        model_id="qwen2.5:1.5b",
        description_en="Strong lightweight reasoning & RAG citations",
        description_km="ការវិភាគល្អ និងប្រភពយោងច្បាស់ សម្រាប់ម៉ូដែលស្រាល",
    ),
    ModelOption(
        label="Qwen 2.5 0.5B",
        model_id="qwen2.5:0.5b",
        description_en="Ultra-fast minimal model for quick answers",
        description_km="លឿនបំផុត សម្រាប់ចម្លើយរហ័ស",
    ),
    ModelOption(
        label="Qwen 2.5 7B",
        model_id="qwen2.5:7b",
        description_en="Default local model from Rag Model — strongest reasoning",
        description_km="ម៉ូដែលលំនាំដើមពី Rag Model — ការវិភាគខ្លាំងបំផុត",
    ),
    ModelOption(
        label="Gemma 3 4B",
        model_id="gemma3:4b",
        description_en="Balanced quality & speed — strong Khmer & English",
        description_km="គុណភាព និងល្បឿនល្អ — ពូកែភាសាខ្មែរ និងអង់គ្លេស",
    ),
    ModelOption(
        label="Qwen 2.5 3B",
        model_id="qwen2.5:3b",
        description_en="Fast lightweight local model",
        description_km="ម៉ូដែលស្រាល និងលឿន",
    ),
)


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_origins(name: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if not raw:
        return default
    origins = tuple(item.strip().rstrip("/") for item in raw.split(",") if item.strip())
    return origins or default


@dataclass(frozen=True)
class Settings:
    # Ollama server (default model aligned with Rag Model: qwen2.5:7b)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    default_llm: str = os.getenv("DEFAULT_LLM", "qwen2.5:7b")
    model_options: tuple[ModelOption, ...] = CURATED_MODEL_OPTIONS
    num_ctx: int = _env_int("OLLAMA_NUM_CTX", 8192)
    keep_alive: str = os.getenv("OLLAMA_KEEP_ALIVE", "30m")
    chat_num_predict: int = _env_int("OLLAMA_CHAT_NUM_PREDICT", 768)
    temperature: float = _env_float("OLLAMA_TEMPERATURE", 0.2)
    request_timeout: int = _env_int("OLLAMA_TIMEOUT", 180)

    # Optional Anthropic Claude API (for Claude-powered Code Reviewer Agent)
    anthropic_api_key: str = os.getenv("ANTHROPIC_API_KEY", "").strip()
    anthropic_base_url: str = os.getenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    anthropic_version: str = os.getenv("ANTHROPIC_VERSION", "2023-06-01")
    claude_default_model: str = os.getenv("CLAUDE_MODEL", "claude-sonnet-4-20250514")
    code_review_max_bytes: int = _env_int("CODE_REVIEW_MAX_BYTES", 512_000)
    code_chunk_lines: int = _env_int("CODE_CHUNK_LINES", 45)
    code_chunk_overlap_lines: int = _env_int("CODE_CHUNK_OVERLAP_LINES", 8)
    code_review_max_iterations: int = _env_int("CODE_REVIEW_MAX_ITERATIONS", 5)
    code_review_max_tool_calls: int = _env_int("CODE_REVIEW_MAX_TOOL_CALLS", 8)
    code_review_max_verify_rounds: int = _env_int("CODE_REVIEW_MAX_VERIFY_ROUNDS", 2)
    github_token: str = os.getenv("GITHUB_TOKEN", "").strip()

    # Embeddings (multilingual-e5-small supports Khmer + English natively)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    # Vector Database (Qdrant in Docker or Qdrant Cloud; empty falls back to local file-backed VectorIndex)
    qdrant_url: str = os.getenv("QDRANT_URL", "").strip()
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "").strip()
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "rag_chunks")

    # Chunking
    chunk_size: int = _env_int("CHUNK_SIZE", 700)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 120)

    # Retrieval & Modes
    default_top_k: int = _env_int("DEFAULT_TOP_K", 4)
    default_min_score: float = _env_float("DEFAULT_MIN_SCORE", 0.76)
    short_question_words: int = _env_int("SHORT_QUESTION_WORDS", 8)
    overview_max_chunks: int = _env_int("OVERVIEW_MAX_CHUNKS", 10)
    default_mode: str = os.getenv("DEFAULT_MODE", "auto")

    # Persistence & upload constraints
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data")).resolve()
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 25)
    cors_origins: tuple[str, ...] = _env_origins(
        "CORS_ORIGINS",
        (
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "https://studioreviewer.vercel.app",
        ),
    )

    @property
    def db_path(self) -> Path:
        return self.data_dir / "rag_history.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_dir / "uploads"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "vector_index"

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def recommended_min_score(embedding_model: str) -> float:
    """E5 cosine scores live in ~0.70-0.92; MiniLM cosine scores live in ~0.15-0.75."""
    return 0.76 if "e5" in embedding_model.lower() else 0.25


SETTINGS = Settings()
