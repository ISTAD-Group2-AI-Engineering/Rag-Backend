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
        label="Qwen 2.5 7B · Default (Rag Model)",
        model_id="qwen2.5:7b",
        description_en="Default model from Rag Model — strongest reasoning & bilingual answers",
        description_km="ម៉ូដែលលំនាំដើមពី Rag Model — ការវិភាគខ្លាំង និងឆ្លើយពីរភាសាល្អបំផុត",
    ),
    ModelOption(
        label="Qwen 2.5 3B · Fast",
        model_id="qwen2.5:3b",
        description_en="Fast lightweight multilingual model",
        description_km="ម៉ូដែលស្រាល និងលឿន សម្រាប់ច្រើនភាសា",
    ),
    ModelOption(
        label="SeaLLM v2.5 7B · Best Khmer",
        model_id="seallm-7b-v2.5",
        description_en="Specialized for Khmer & Southeast Asian languages",
        description_km="ជំនាញភាសាខ្មែរ និងភាសាអាស៊ីអាគ្នេយ៍",
    ),
    ModelOption(
        label="Gemma 3 4B",
        model_id="gemma3:4b",
        description_en="Balanced quality & speed from Google",
        description_km="គុណភាព និងល្បឿនមានតុល្យភាព",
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
    origins = tuple(item.strip() for item in raw.split(",") if item.strip())
    return origins or default


@dataclass(frozen=True)
class Settings:
    # Ollama server (default model aligned with Rag Model: qwen2.5:7b)
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    default_llm: str = os.getenv("DEFAULT_LLM", "qwen2.5:7b")
    model_options: tuple[ModelOption, ...] = CURATED_MODEL_OPTIONS
    num_ctx: int = _env_int("OLLAMA_NUM_CTX", 8192)
    temperature: float = _env_float("OLLAMA_TEMPERATURE", 0.2)
    request_timeout: int = _env_int("OLLAMA_TIMEOUT", 180)

    # Embeddings (multilingual-e5-small supports Khmer + English natively)
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")

    # Vector Database (Qdrant in Docker; empty falls back to local file-backed VectorIndex)
    qdrant_url: str = os.getenv("QDRANT_URL", "").strip()
    qdrant_collection: str = os.getenv("QDRANT_COLLECTION", "rag_chunks")

    # Chunking
    chunk_size: int = _env_int("CHUNK_SIZE", 700)
    chunk_overlap: int = _env_int("CHUNK_OVERLAP", 120)

    # Retrieval & Modes
    default_top_k: int = _env_int("DEFAULT_TOP_K", 4)
    default_min_score: float = _env_float("DEFAULT_MIN_SCORE", 0.76)
    short_question_words: int = _env_int("SHORT_QUESTION_WORDS", 8)
    overview_max_chunks: int = _env_int("OVERVIEW_MAX_CHUNKS", 20)
    default_mode: str = os.getenv("DEFAULT_MODE", "auto")

    # Persistence & upload constraints
    data_dir: Path = Path(os.getenv("DATA_DIR", "./data")).resolve()
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 25)
    cors_origins: tuple[str, ...] = _env_origins(
        "CORS_ORIGINS",
        ("http://localhost:3000", "http://127.0.0.1:3000"),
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
