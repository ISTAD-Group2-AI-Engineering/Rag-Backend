"""RAG query planning and execution aligned with Rag Model/Rag-app (Auto, Strict RAG, General + Overview)."""
from __future__ import annotations

import re
from collections.abc import Iterator

from app.config import SETTINGS
from app.core.llm import OllamaClient, build_general_prompt, build_prompt, validate_citations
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
    """Short follow-ups borrow context from the previous user question (except overview requests)."""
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
    Follows Rag Model/Rag-app flow:
      - 'general': direct assistant prompt without retrieval.
      - 'auto': overview sampling or cosine search (with Rag-app unified prompt even when hits=[]).
      - 'rag': strict document-only RAG; returns localized NOT_FOUND if no hits meet min_score.
    """
    if mode == "general":
        return build_general_prompt(question, history), [], "general", None

    if mode == "code_review":
        from app.core.code_reviewer_agent import (
            CLAUDE_REVIEW_SYSTEM_PROMPT,
            CLAUDE_REVIEW_SYSTEM_PROMPT_KM,
            CodeFileInput,
            _format_rag_context,
            _format_static_signals,
            run_static_analysis,
        )
        from app.core.code_loader import detect_language

        hits = []
        if index is not None and embedder is not None and index.has_chunks():
            query = build_search_query(question, previous_question)
            hits = index.search(query, embedder, top_k, min(min_score, 0.55), doc_ids=doc_ids)

        is_km = ui_language == "km" or _is_khmer_text(question)
        effective_lang = "km" if is_km else "en"

        # Extract fenced code blocks (with optional "**File: name**" header) so AST & regex static
        # checks run cleanly on attached/pasted code snippets inside chat messages.
        block_pattern = re.compile(
            r"(?:\*\*File:\s*([^\n*]+)\*\*\s*\n)?```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```"
        )
        extracted_files: list[CodeFileInput] = []
        for idx, match in enumerate(block_pattern.finditer(question), start=1):
            fname = (match.group(1) or "").strip() or f"chat_snippet_{idx}"
            fence_lang = (match.group(2) or "").strip().lower()
            snippet = match.group(3)
            if not snippet.strip():
                continue
            detected = fence_lang or detect_language(fname if "." in fname else None, snippet)
            extracted_files.append(CodeFileInput(filename=fname, content=snippet, language=detected))

        if not extracted_files:
            lang = detect_language(None, question)
            extracted_files = [CodeFileInput(filename="chat_snippet", content=question, language=lang)]

        signals = run_static_analysis(extracted_files, ui_language=effective_lang)
        history_lines = "\n".join(
            f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}"
            for m in (history or [])[-6:]
        )
        history_block = f"\nCONVERSATION HISTORY:\n{history_lines}\n" if history_lines else ""

        if is_km:
            prompt = (
                f"{CLAUDE_REVIEW_SYSTEM_PROMPT_KM}\n\n"
                "ច្បាប់សម្រាប់សំណួរបន្ត៖ ប្រសិនបើអ្នកប្រើសួរសំណួរពន្យល់បន្តដោយមិនបានផ្ញើកូដថ្មីទេ "
                "សូមឆ្លើយពន្យល់យ៉ាងច្បាស់ជាភាសាខ្មែរដោយមិនចាំបាច់បង្ខំដាក់ block ```json ទេ។\n\n---\n\n"
                f"ភាសាចម្លើយ៖ ភាសាខ្មែរ ១០០% (កូដតែប៉ុណ្ណោះជាភាសាអង់គ្លេស)\n"
                f"ប្រភព RAG៖\n{_format_rag_context(hits, set(), ui_language='km')}\n\n"
                f"សញ្ញាវិភាគស្វ័យប្រវត្តិ៖\n{_format_static_signals(signals, ui_language='km')}\n"
                f"{history_block}\n"
                f"សំណើ / កូដរបស់អ្នកប្រើ៖\n{question}\n\n"
                "សូមចាប់ផ្តើមឆ្លើយជាភាសាខ្មែរឥឡូវនេះ (រាល់ការពន្យល់ និងមតិយោបល់ជាភាសាខ្មែរ កូដជាភាសាអង់គ្លេស)៖\n"
            )
        else:
            prompt = (
                f"{CLAUDE_REVIEW_SYSTEM_PROMPT}\n\n"
                "CHAT FOLLOW-UP RULE: If the user is asking a conceptual or follow-up question without "
                "submitting new code to review, answer clearly and concisely in Markdown without forcing "
                "a trailing ```json block.\n\n---\n\n"
                f"OUTPUT LANGUAGE: English\n"
                f"RAG CONTEXT:\n{_format_rag_context(hits, set())}\n\n"
                f"STATIC SIGNALS:\n{_format_static_signals(signals)}\n"
                f"{history_block}\n"
                f"USER REQUEST / CODE:\n{question}\n"
            )
        return prompt, hits, "code_review", None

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
        return build_prompt(question, hits, overview=overview, history=history), hits, "rag", None

    if mode == "auto":
        # Follow Rag Model/Rag-app unified prompt so model cleanly separates general vs missing document evidence
        return build_prompt(question, [], overview=False, history=history), [], "general", None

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
    if hits:
        text = validate_citations(text, hits, strict=False)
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
