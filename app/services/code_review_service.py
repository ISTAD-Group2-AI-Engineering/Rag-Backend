"""Service layer for the Claude-style RAG Code Reviewer Agent (sync, SSE streaming, persistence, chat linkage)."""
from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict
from typing import TYPE_CHECKING

from app.core.claude_client import AnthropicClient, AnthropicError
from app.core.code_loader import CodeExtractionError
from app.core.code_reviewer_agent import (
    AgentStep,
    CodeFileInput,
    CodeReviewerAgent,
    parse_review_output,
)
from app.core.llm import OllamaError
from app.core.models import Hit

if TYPE_CHECKING:
    from app.services.rag_service import RAGService


def _serialize_hits(hits: list[Hit]) -> list[dict]:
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


class CodeReviewService:
    """Coordinates RAG-grounded code review, SSE streaming traces, DB history, and follow-up conversations."""

    def __init__(
        self,
        rag_service: RAGService,
        anthropic: AnthropicClient | None = None,
    ):
        self.rag = rag_service
        self.anthropic = anthropic or AnthropicClient(
            api_key=rag_service.settings.anthropic_api_key,
            base_url=rag_service.settings.anthropic_base_url,
            anthropic_version=rag_service.settings.anthropic_version,
            default_model=rag_service.settings.claude_default_model,
            timeout=rag_service.settings.request_timeout,
        )
        self.agent = CodeReviewerAgent(
            ollama=rag_service.ollama,
            anthropic=self.anthropic,
            default_ollama_model=rag_service.settings.default_llm,
            default_claude_model=rag_service.settings.claude_default_model,
        )

    def _split_doc_ids(self) -> tuple[set[int], set[int]]:
        docs = self.rag.db.list_documents(limit=500)
        pdf_ids = {int(d["id"]) for d in docs if (d.get("doc_type") or "pdf") == "pdf"}
        code_ids = {int(d["id"]) for d in docs if d.get("doc_type") == "code"}
        return pdf_ids, code_ids

    def capabilities(self) -> dict:
        ollama_ok, installed = self.rag.ollama.list_installed_models()
        pdf_ids, code_ids = self._split_doc_ids()
        default_provider, default_model = self.agent.resolve_provider("auto", None)
        return {
            "agent": "Studio Code Reviewer Agent",
            "default_provider": default_provider,
            "default_model": default_model,
            "providers": {
                "ollama": {
                    "available": ollama_ok,
                    "default_model": self.rag.settings.default_llm,
                    "installed_models": installed,
                },
                "anthropic": {
                    "configured": self.anthropic.is_configured(),
                    "default_model": self.rag.settings.claude_default_model,
                },
            },
            "rag": {
                "indexed_pdf_docs": len(pdf_ids),
                "indexed_code_files": len(code_ids),
                "total_chunks": self.rag.index.count(),
                "vector_db": self.rag.vector_db_kind,
            },
            "supported_focus": [
                "bugs",
                "security",
                "performance",
                "architecture",
                "guidelines",
                "style",
                "maintainability",
            ],
            "supported_strictness": ["lenient", "balanced", "strict"],
            "supported_inputs": ["snippet", "files", "diff", "upload"],
        }

    def _link_conversation(
        self,
        *,
        conversation_id: int | None,
        save_to_conversation: bool,
        title: str,
        user_summary: str,
        review_markdown: str,
        model_used: str,
        hits: list[Hit],
        latency_ms: int,
    ) -> int | None:
        if not save_to_conversation and conversation_id is None:
            return None

        if conversation_id is not None:
            conv = self.rag.db.get_conversation(conversation_id)
            if conv is None:
                raise KeyError(f"Conversation {conversation_id} not found.")
            conv_id = conv["id"]
        else:
            conv = self.rag.db.create_conversation(title=title[:80], mode="code_review")
            conv_id = conv["id"]

        self.rag.db.add_message(
            conversation_id=conv_id,
            role="user",
            content=user_summary,
        )
        self.rag.db.add_message(
            conversation_id=conv_id,
            role="assistant",
            content=review_markdown,
            answer_mode="code_review",
            model_used=model_used,
            hits=hits,
            latency_ms=latency_ms,
        )
        return conv_id

    @staticmethod
    def _build_title(filenames: list[str], input_type: str, custom_title: str | None) -> str:
        if custom_title and custom_title.strip():
            return custom_title.strip()[:120]
        if not filenames:
            return "Code Review"
        if len(filenames) == 1:
            prefix = "Diff Review" if input_type == "diff" else "Review"
            return f"{prefix}: {filenames[0]}"[:120]
        return f"Review: {filenames[0]} (+{len(filenames) - 1} files)"[:120]

    @staticmethod
    def _build_user_chat_record(
        files: list[CodeFileInput],
        diff: str | None,
        instructions: str,
    ) -> str:
        header = instructions.strip() or "Please review this code."
        if diff and diff.strip():
            snippet = diff.strip()[:3000]
            return f"{header}\n\n```diff\n{snippet}\n```"
        parts = [header]
        for f in files[:3]:
            parts.append(f"**{f.filename}**\n```{f.language}\n{f.content[:2000]}\n```")
        return "\n\n".join(parts)

    def review(
        self,
        *,
        code: str | None = None,
        filename: str | None = None,
        code_language: str | None = None,
        files: list[CodeFileInput] | None = None,
        diff: str | None = None,
        title: str | None = None,
        focus: list[str] | None = None,
        strictness: str = "balanced",
        instructions: str = "",
        language: str = "en",
        provider: str = "auto",
        model: str | None = None,
        include_rag: bool = True,
        include_static_analysis: bool = True,
        top_k: int = 5,
        min_score: float = 0.55,
        doc_ids: list[int] | None = None,
        conversation_id: int | None = None,
        save_to_conversation: bool = True,
    ) -> dict:
        if conversation_id is not None and self.rag.db.get_conversation(conversation_id) is None:
            raise KeyError(f"Conversation {conversation_id} not found.")

        started = time.perf_counter()
        pdf_ids, code_ids = self._split_doc_ids()
        scoped_doc_ids = set(doc_ids) if doc_ids else None
        embedder = (
            self.rag.get_embedder()
            if (include_rag and self.rag.index.has_chunks())
            else None
        )

        prepared = self.agent.prepare(
            code=code,
            filename=filename,
            code_language=code_language,
            files=files,
            diff=diff,
            focus=focus,
            strictness=strictness,
            instructions=instructions,
            ui_language=language,
            include_rag=include_rag,
            include_static_analysis=include_static_analysis,
            index=self.rag.index,
            embedder=embedder,
            top_k=top_k,
            min_score=min_score,
            doc_ids=scoped_doc_ids,
            pdf_doc_ids=pdf_ids,
            code_doc_ids=code_ids,
        )

        result = self.agent.run_review(prepared, provider=provider, model=model)
        latency_ms = int((time.perf_counter() - started) * 1000)

        review_title = self._build_title(result.filenames, result.input_type, title)
        linked_conv_id = self._link_conversation(
            conversation_id=conversation_id,
            save_to_conversation=save_to_conversation,
            title=review_title,
            user_summary=self._build_user_chat_record(prepared.files, diff, instructions),
            review_markdown=result.review_markdown,
            model_used=f"{result.provider}:{result.model_used}",
            hits=result.hits,
            latency_ms=latency_ms,
        )

        saved = self.rag.db.create_code_review(
            conversation_id=linked_conv_id,
            title=review_title,
            input_type=result.input_type,
            code_language=result.code_language,
            filenames=result.filenames,
            provider=result.provider,
            model_used=result.model_used,
            verdict=result.verdict,
            overall_score=result.overall_score,
            summary=result.summary,
            review_markdown=result.review_markdown,
            patched_code=result.patched_code,
            findings=result.findings,
            sources=_serialize_hits(result.hits),
            trace=result.trace,
            latency_ms=latency_ms,
        )
        return saved

    def stream_review(
        self,
        *,
        code: str | None = None,
        filename: str | None = None,
        code_language: str | None = None,
        files: list[CodeFileInput] | None = None,
        diff: str | None = None,
        title: str | None = None,
        focus: list[str] | None = None,
        strictness: str = "balanced",
        instructions: str = "",
        language: str = "en",
        provider: str = "auto",
        model: str | None = None,
        include_rag: bool = True,
        include_static_analysis: bool = True,
        top_k: int = 5,
        min_score: float = 0.55,
        doc_ids: list[int] | None = None,
        conversation_id: int | None = None,
        save_to_conversation: bool = True,
    ) -> Iterator[str]:
        """Stream SSE events: `step` (agent trace), `meta` (RAG/static info), `token`, `done`, `error`."""
        started = time.perf_counter()
        try:
            if conversation_id is not None and self.rag.db.get_conversation(conversation_id) is None:
                raise KeyError(f"Conversation {conversation_id} not found.")

            pdf_ids, code_ids = self._split_doc_ids()
            scoped_doc_ids = set(doc_ids) if doc_ids else None
            embedder = (
                self.rag.get_embedder()
                if (include_rag and self.rag.index.has_chunks())
                else None
            )

            prepared = self.agent.prepare(
                code=code,
                filename=filename,
                code_language=code_language,
                files=files,
                diff=diff,
                focus=focus,
                strictness=strictness,
                instructions=instructions,
                ui_language=language,
                include_rag=include_rag,
                include_static_analysis=include_static_analysis,
                index=self.rag.index,
                embedder=embedder,
                top_k=top_k,
                min_score=min_score,
                doc_ids=scoped_doc_ids,
                pdf_doc_ids=pdf_ids,
                code_doc_ids=code_ids,
            )

            for step in prepared.trace:
                yield f"event: step\ndata: {json.dumps(asdict(step), ensure_ascii=False)}\n\n"

            resolved_provider, resolved_model, token_iter = self.agent.stream_tokens(
                prepared, provider=provider, model=model
            )

            meta_payload = {
                "provider": resolved_provider,
                "model_used": resolved_model,
                "input_type": prepared.input_type,
                "code_language": prepared.code_language,
                "filenames": prepared.filenames,
                "static_signal_count": len(prepared.static_signals),
                "guideline_hit_count": prepared.guideline_hit_count,
                "codebase_hit_count": prepared.codebase_hit_count,
                "sources": _serialize_hits(prepared.hits),
            }
            yield f"event: meta\ndata: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

            t_llm = time.perf_counter()
            parts: list[str] = []
            for token in token_iter:
                parts.append(token)
                yield f"event: token\ndata: {json.dumps({'token': token}, ensure_ascii=False)}\n\n"

            raw_output = "".join(parts).strip()
            if not raw_output:
                raise OllamaError("Model returned an empty code review response.", status_code=502)

            llm_step = AgentStep(
                step="llm_review",
                status="completed",
                summary=f"Streamed code review using {resolved_provider}:{resolved_model}.",
                duration_ms=int((time.perf_counter() - t_llm) * 1000),
            )
            yield f"event: step\ndata: {json.dumps(asdict(llm_step), ensure_ascii=False)}\n\n"

            t_parse = time.perf_counter()
            default_file = prepared.filenames[0] if prepared.filenames else "snippet.txt"
            verdict, score, summary, markdown_body, patched_code, findings = parse_review_output(
                raw_output,
                hits=prepared.hits,
                static_signals=prepared.static_signals,
                default_file=default_file,
            )
            if not patched_code and findings:
                patched_code = self.agent.generate_fixed_code_fallback(
                    prepared,
                    findings,
                    provider=resolved_provider,
                    model_name=resolved_model,
                )
            synth_step = AgentStep(
                step="synthesis",
                status="completed",
                summary=f"Synthesized verdict={verdict}, score={score}/100, {len(findings)} finding(s).",
                duration_ms=int((time.perf_counter() - t_parse) * 1000),
            )
            yield f"event: step\ndata: {json.dumps(asdict(synth_step), ensure_ascii=False)}\n\n"

            full_trace = [asdict(s) for s in [*prepared.trace, llm_step, synth_step]]
            latency_ms = int((time.perf_counter() - started) * 1000)
            review_title = self._build_title(prepared.filenames, prepared.input_type, title)

            linked_conv_id = self._link_conversation(
                conversation_id=conversation_id,
                save_to_conversation=save_to_conversation,
                title=review_title,
                user_summary=self._build_user_chat_record(prepared.files, diff, instructions),
                review_markdown=markdown_body,
                model_used=f"{resolved_provider}:{resolved_model}",
                hits=prepared.hits,
                latency_ms=latency_ms,
            )

            saved = self.rag.db.create_code_review(
                conversation_id=linked_conv_id,
                title=review_title,
                input_type=prepared.input_type,
                code_language=prepared.code_language,
                filenames=prepared.filenames,
                provider=resolved_provider,
                model_used=resolved_model,
                verdict=verdict,
                overall_score=score,
                summary=summary,
                review_markdown=markdown_body,
                patched_code=patched_code,
                findings=findings,
                sources=_serialize_hits(prepared.hits),
                trace=full_trace,
                latency_ms=latency_ms,
            )
            yield f"event: done\ndata: {json.dumps({'review': saved}, ensure_ascii=False)}\n\n"

        except (OllamaError, AnthropicError, CodeExtractionError, ValueError, KeyError) as exc:
            yield f"event: error\ndata: {json.dumps({'detail': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception:
            yield f"event: error\ndata: {json.dumps({'detail': 'Unexpected server error during code review.'})}\n\n"

    def list_reviews(self, limit: int = 50) -> list[dict]:
        return self.rag.db.list_code_reviews(limit=limit)

    def get_review(self, review_id: int) -> dict | None:
        return self.rag.db.get_code_review(review_id)

    def delete_review(self, review_id: int) -> bool:
        return self.rag.db.delete_code_review(review_id)
