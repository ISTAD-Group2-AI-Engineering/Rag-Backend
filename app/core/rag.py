"""RAG query planning and execution supporting Auto, Strict RAG, and General Chat modes."""
from __future__ import annotations

from collections.abc import Iterator
import re

from app.config import SETTINGS
from app.core.llm import OllamaClient, build_general_prompt, build_prompt
from app.core.models import Answer, Hit
from app.core.retrieval import Embedder, VectorIndex

NOT_FOUND_EN = "I couldn't find the answer to that in the uploaded documents."
NOT_FOUND_KM = "ខ្ញុំមិនអាចរកឃើញចម្លើយសម្រាប់សំណួរនេះនៅក្នុងឯកសារដែលបានផ្ទុកឡើងទេ។"

OVERVIEW_PATTERNS = (
    re.compile(r"\b(?:summari[sz]e|summary|recap|overview|tl;dr)\b", re.IGNORECASE),
    re.compile(r"\b(?:main points|key points|key takeaways|main idea)\b", re.IGNORECASE),
    re.compile(
        r"\bwhat(?:'s| is) (?:this|the document|the file|the pdf)"
        r"(?: document| file| pdf)?(?: about)?[?.!]*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:explain|describe|tell me about) "
        r"(?:this|the document|the file|the pdf)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:សង្ខេប|ចំណុចសំខាន់|ខ្លឹមសារសំខាន់|ទិដ្ឋភាពទូទៅ)"),
)


def is_overview_question(question: str) -> bool:
    normalized = " ".join(question.split())
    return any(pattern.search(normalized) for pattern in OVERVIEW_PATTERNS)


def _is_khmer_text(text: str) -> bool:
    return any("\u1780" <= ch <= "\u17FF" for ch in text)


def not_found_message(question: str, ui_language: str = "en") -> str:
    if _is_khmer_text(question) or ui_language == "km":
        return NOT_FOUND_KM
    return NOT_FOUND_EN


def build_search_query(question: str, previous_question: str | None) -> str:
    """Short follow-ups borrow context from the previous user question."""
    if (
        previous_question
        and len(question.split()) < SETTINGS.short_question_words
        and not is_overview_question(question)
    ):
        return f"{previous_question} {question}"
    return question


def prepare_generation(
    question: str,
    previous_question: str | None,
    index: VectorIndex | None,
    embedder: Embedder | None,
    top_k: int = SETTINGS.default_top_k,
    min_score: float = SETTINGS.default_min_score,
    mode: str = SETTINGS.default_mode,
    history: list[dict] | None = None,
    ui_language: str = "en",
    doc_ids: set[int] | None = None,
) -> tuple[str | None, list[Hit], str, str | None]:
    """
    Decide retrieval and prompt.
    Returns (prompt_or_none, hits, resolved_mode, static_answer_or_none).
    """
    if mode == "general":
        return build_general_prompt(question, history), [], "general", None

    hits: list[Hit] = []
    overview = False
    has_docs = index is not None and index.has_chunks()
    if has_docs and index is not None:
        if is_overview_question(question):
            hits = index.overview(SETTINGS.overview_max_chunks, doc_ids=doc_ids)
            overview = bool(hits)
        elif embedder is not None:
            query = build_search_query(question, previous_question)
            hits = index.search(query, embedder, top_k, min_score, doc_ids=doc_ids)

    if hits:
        return build_prompt(question, hits, overview=overview), hits, "rag", None

    if mode == "auto":
        return build_general_prompt(question, history), [], "general", None

    return None, [], "not_found", not_found_message(question, ui_language)


def answer_question(
    question: str,
    previous_question: str | None,
    index: VectorIndex | None,
    embedder: Embedder | None,
    ollama: OllamaClient,
    model_name: str,
    top_k: int = SETTINGS.default_top_k,
    min_score: float = SETTINGS.default_min_score,
    mode: str = SETTINGS.default_mode,
    history: list[dict] | None = None,
    ui_language: str = "en",
    doc_ids: set[int] | None = None,
) -> Answer:
    prompt, hits, resolved_mode, static_answer = prepare_generation(
        question=question,
        previous_question=previous_question,
        index=index,
        embedder=embedder,
        top_k=top_k,
        min_score=min_score,
        mode=mode,
        history=history,
        ui_language=ui_language,
        doc_ids=doc_ids,
    )
    if static_answer is not None or prompt is None:
        return Answer(text=static_answer or NOT_FOUND_EN, hits=[], mode=resolved_mode)
    text = ollama.generate(prompt, model_name)
    return Answer(text=text, hits=hits, mode=resolved_mode)


def stream_answer_question(
    question: str,
    previous_question: str | None,
    index: VectorIndex | None,
    embedder: Embedder | None,
    ollama: OllamaClient,
    model_name: str,
    top_k: int = SETTINGS.default_top_k,
    min_score: float = SETTINGS.default_min_score,
    mode: str = SETTINGS.default_mode,
    history: list[dict] | None = None,
    ui_language: str = "en",
    doc_ids: set[int] | None = None,
) -> tuple[list[Hit], str, Iterator[str]]:
    prompt, hits, resolved_mode, static_answer = prepare_generation(
        question=question,
        previous_question=previous_question,
        index=index,
        embedder=embedder,
        top_k=top_k,
        min_score=min_score,
        mode=mode,
        history=history,
        ui_language=ui_language,
        doc_ids=doc_ids,
    )
    if static_answer is not None or prompt is None:
        def _static_stream() -> Iterator[str]:
            yield static_answer or NOT_FOUND_EN

        return [], resolved_mode, _static_stream()
    return hits, resolved_mode, ollama.stream_generate(prompt, model_name)
