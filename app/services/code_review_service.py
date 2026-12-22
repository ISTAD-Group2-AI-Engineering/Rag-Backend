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
    ToolCallingUnsupportedError,
    inspect_submission,
    parse_review_output,
)
from app.core.langgraph_reviewer import LangGraphCodeReviewer
from app.core.llm import OllamaError
from app.core.models import Hit
from app.core.review_tools import list_static_tool_specs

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
        self.langgraph = LangGraphCodeReviewer(self.agent)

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
            "tools": [spec["name"] for spec in list_static_tool_specs()],
            "agent_loop": {
                "framework": "langgraph",
                "pattern": "plan-thought-act-observe",
                "function_calling": True,
                "graph_nodes": [
                    "plan",
                    "agent_act",
                    "tool_observe",
                    "finalize_stop",
                    "verify_findings",
                    "self_verify",
                    "self_refine",
                ],
                "max_iterations": self.rag.settings.code_review_max_iterations,
                "max_tool_calls": self.rag.settings.code_review_max_tool_calls,
                "max_verify_rounds": self.rag.settings.code_review_max_verify_rounds,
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
        use_tool_calling: bool = True,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        max_verify_rounds: int | None = None,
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
        effective_iterations = (
            self.rag.settings.code_review_max_iterations
            if max_iterations is None
            else max_iterations
        )
        effective_tool_calls = (
            self.rag.settings.code_review_max_tool_calls
            if max_tool_calls is None
            else max_tool_calls
        )
        effective_verify_rounds = (
            self.rag.settings.code_review_max_verify_rounds
            if max_verify_rounds is None
            else max_verify_rounds
        )

        resolved_provider, resolved_model = self.agent.resolve_provider(provider=provider, model=model)
        result = None
        record_files: list[CodeFileInput] = []

        if use_tool_calling and self.agent.supports_tool_calling(resolved_provider):
            try:
                t_inspect = time.perf_counter()
                input_type, detected_lang, normalized_files = inspect_submission(
                    code=code,
                    filename=filename,
                    language=code_language,
                    files=files,
                    diff=diff,
                )
                inspect_step = AgentStep(
                    step="inspect",
                    status="completed",
                    summary=(
                        f"Parsed {len(normalized_files)} file(s) "
                        f"({sum(len(f.content.splitlines()) for f in normalized_files)} lines, "
                        f"language={detected_lang}, input={input_type})."
                    ),
                    duration_ms=int((time.perf_counter() - t_inspect) * 1000),
                )
                result, _registry = self.langgraph.run(
                    inspect_step=inspect_step,
                    input_type=input_type,
                    code_language=detected_lang,
                    files=normalized_files,
                    raw_diff=diff if input_type == "diff" else None,
                    focus=[f.strip() for f in (focus or []) if f.strip()],
                    strictness=strictness,
                    instructions=instructions,
                    ui_language=language,
                    provider=resolved_provider,
                    model_name=resolved_model,
                    include_rag=include_rag,
                    include_static_analysis=include_static_analysis,
                    index=self.rag.index,
                    embedder=embedder,
                    min_score=min_score,
                    doc_ids=scoped_doc_ids,
                    pdf_doc_ids=pdf_ids,
                    code_doc_ids=code_ids,
                    max_iterations=effective_iterations,
                    max_tool_calls=effective_tool_calls,
                    max_verify_rounds=effective_verify_rounds,
                )
                record_files = normalized_files
            except ToolCallingUnsupportedError:
                result = None

        if result is None:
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
            result = self.agent.run_review(
                prepared,
                provider=provider,
                model=model,
                max_verify_rounds=effective_verify_rounds,
                include_static_analysis=include_static_analysis,
            )
            record_files = prepared.files

        latency_ms = int((time.perf_counter() - started) * 1000)

        review_title = self._build_title(result.filenames, result.input_type, title)
        linked_conv_id = self._link_conversation(
            conversation_id=conversation_id,
            save_to_conversation=save_to_conversation,
            title=review_title,
            user_summary=self._build_user_chat_record(record_files, diff, instructions),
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
            plan=result.plan,
            tool_calls=result.tool_calls,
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
        use_tool_calling: bool = True,
        max_iterations: int | None = None,
        max_tool_calls: int | None = None,
        max_verify_rounds: int | None = None,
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
            effective_iterations = (
                self.rag.settings.code_review_max_iterations
                if max_iterations is None
                else max_iterations
            )
            effective_tool_calls = (
                self.rag.settings.code_review_max_tool_calls
                if max_tool_calls is None
                else max_tool_calls
            )
            effective_verify_rounds = (
                self.rag.settings.code_review_max_verify_rounds
                if max_verify_rounds is None
                else max_verify_rounds
            )

            resolved_provider, resolved_model = self.agent.resolve_provider(provider=provider, model=model)

            # Prefer Plan-Act-Observe LLM function calling when supported by active provider/model
            if use_tool_calling and self.agent.supports_tool_calling(resolved_provider):
                try:
                    t_inspect = time.perf_counter()
                    input_type, detected_lang, normalized_files = inspect_submission(
                        code=code,
                        filename=filename,
                        language=code_language,
                        files=files,
                        diff=diff,
                    )
                    inspect_step = AgentStep(
                        step="inspect",
                        status="completed",
                        summary=(
                            f"Parsed {len(normalized_files)} file(s) "
                            f"({sum(len(f.content.splitlines()) for f in normalized_files)} lines, "
                            f"language={detected_lang}, input={input_type})."
                        ),
                        duration_ms=int((time.perf_counter() - t_inspect) * 1000),
                    )
                    # Stream live LangGraph StateGraph node updates as SSE `event: step`
                    result = None
                    registry = None
                    buffered_pre_act: list[AgentStep] = []
                    act_started = False
                    for kind, payload in self.langgraph.stream_events(
                        inspect_step=inspect_step,
                        input_type=input_type,
                        code_language=detected_lang,
                        files=normalized_files,
                        raw_diff=diff if input_type == "diff" else None,
                        focus=[f.strip() for f in (focus or []) if f.strip()],
                        strictness=strictness,
                        instructions=instructions,
                        ui_language=language,
                        provider=resolved_provider,
                        model_name=resolved_model,
                        include_rag=include_rag,
                        include_static_analysis=include_static_analysis,
                        index=self.rag.index,
                        embedder=embedder,
                        min_score=min_score,
                        doc_ids=scoped_doc_ids,
                        pdf_doc_ids=pdf_ids,
                        code_doc_ids=code_ids,
                        max_iterations=effective_iterations,
                        max_tool_calls=effective_tool_calls,
                        max_verify_rounds=effective_verify_rounds,
                    ):
                        if kind == "step":
                            if not act_started and payload.step in ("inspect", "plan"):
                                buffered_pre_act.append(payload)
                                continue
                            if not act_started:
                                act_started = True
                                for pre in buffered_pre_act:
                                    yield f"event: step\ndata: {json.dumps(asdict(pre), ensure_ascii=False)}\n\n"
                                buffered_pre_act.clear()
                            yield f"event: step\ndata: {json.dumps(asdict(payload), ensure_ascii=False)}\n\n"
                        elif kind == "result":
                            result, registry = payload

                    if result is None or registry is None:
                        raise ToolCallingUnsupportedError("LangGraph did not produce a review result.")

                    codebase_count = sum(1 for h in result.hits if h.chunk.doc_id in code_ids)
                    guideline_count = len(result.hits) - codebase_count
                    meta_payload = {
                        "provider": result.provider,
                        "model_used": result.model_used,
                        "input_type": result.input_type,
                        "code_language": result.code_language,
                        "filenames": result.filenames,
                        "static_signal_count": len(registry.observed_static_signals),
                        "guideline_hit_count": guideline_count,
                        "codebase_hit_count": codebase_count,
                        "sources": _serialize_hits(result.hits),
                        "plan": result.plan,
                        "tool_calls": result.tool_calls,
                    }
                    yield f"event: meta\ndata: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"

                    # Stream review markdown cleanly in chunks so UI renders smoothly
                    chunk_size = 120
                    md = result.review_markdown
                    for offset in range(0, len(md), chunk_size):
                        piece = md[offset : offset + chunk_size]
                        if piece:
                            yield f"event: token\ndata: {json.dumps({'token': piece}, ensure_ascii=False)}\n\n"

                    latency_ms = int((time.perf_counter() - started) * 1000)
                    review_title = self._build_title(result.filenames, result.input_type, title)
                    linked_conv_id = self._link_conversation(
                        conversation_id=conversation_id,
                        save_to_conversation=save_to_conversation,
                        title=review_title,
                        user_summary=self._build_user_chat_record(normalized_files, diff, instructions),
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
                        plan=result.plan,
                        tool_calls=result.tool_calls,
                        latency_ms=latency_ms,
                    )
                    yield f"event: done\ndata: {json.dumps({'review': saved}, ensure_ascii=False)}\n\n"
                    return
                except ToolCallingUnsupportedError:
                    # Graceful fallback to direct SSE streaming for small models without native tools
                    pass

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

            effective_verify_rounds = (
                self.rag.settings.code_review_max_verify_rounds
                if max_verify_rounds is None
                else max_verify_rounds
            )
            patched_code, verify_steps = self.agent.verify_and_refine_patch(
                prepared,
                patched_code,
                provider=resolved_provider,
                model_name=resolved_model,
                max_rounds=effective_verify_rounds,
                include_static_analysis=include_static_analysis,
            )
            for v_step in verify_steps:
                yield f"event: step\ndata: {json.dumps(asdict(v_step), ensure_ascii=False)}\n\n"

            full_trace = [asdict(s) for s in [*prepared.trace, llm_step, synth_step, *verify_steps]]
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
