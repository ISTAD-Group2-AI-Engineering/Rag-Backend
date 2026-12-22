"""LangGraph StateGraph orchestrator for the Plan-Thought-Act-Observe & Self-Verify Code Reviewer Agent."""
from __future__ import annotations

import json
import time
from collections.abc import Iterator
from dataclasses import asdict
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from app.core.code_reviewer_agent import (
    CLAUDE_REVIEW_SYSTEM_PROMPT,
    CLAUDE_REVIEW_SYSTEM_PROMPT_KM,
    VERIFY_BLOCKING_SEVERITIES,
    AgentStep,
    CodeFileInput,
    CodeReviewerAgent,
    CodeReviewResult,
    PreparedReview,
    ToolCallingUnsupportedError,
    _build_tool_agent_prompts,
    _extract_code_block,
    _format_thought_summary,
    _is_placeholder_patch,
    _split_leading_thought,
    build_review_plan,
    parse_review_output,
    run_static_analysis,
)
from app.core.models import Hit
from app.core.qdrant_store import QdrantVectorStore
from app.core.retrieval import Embedder, VectorIndex
from app.core.review_tools import (
    CodeReviewToolRegistry,
    ReviewPlan,
    ToolCallSpec,
    ToolExecutionRecord,
    format_observation_json,
)


class CodeReviewGraphState(TypedDict, total=False):
    """Typed LangGraph state flowing across Plan -> Act -> Observe -> Verify -> Refine nodes."""

    # Inputs & configuration
    input_type: str
    code_language: str
    files: list[CodeFileInput]
    raw_diff: str | None
    focus: list[str]
    strictness: str
    instructions: str
    ui_language: str
    provider: str
    model_name: str
    include_rag: bool
    include_static_analysis: bool
    max_iterations: int
    max_tool_calls: int
    max_verify_rounds: int

    # Plan & LLM conversation state
    plan: ReviewPlan | None
    system_prompt: str
    user_prompt: str
    tools_payload: list[dict[str, Any]]
    messages: list[dict[str, Any]]

    # Controlled ReAct loop state
    iteration: int
    pending_tool_calls: list[ToolCallSpec]
    tool_records: list[ToolExecutionRecord]
    seen_signatures: list[tuple[str, str]]
    consecutive_dup_turns: int
    stopping_reason: str
    raw_output: str

    # Verification & Self-Refinement loop state
    verdict: str
    overall_score: int
    summary: str
    review_markdown: str
    patched_code: str
    findings: list[dict[str, Any]]
    effective_hits: list[Hit]
    effective_signals: list[Any]
    refine_round: int
    pending_blocking_signals: list[Any]
    verify_done: bool

    # Execution audit trace
    trace: list[AgentStep]
    new_steps: list[AgentStep]


def build_code_review_graph(
    *,
    agent: CodeReviewerAgent,
    registry: CodeReviewToolRegistry,
    has_rag_chunks: bool = False,
):
    """
    Build and compile a LangGraph StateGraph implementing:
      START -> plan -> agent_act <-> tool_observe -> (finalize_stop) -> verify_findings -> self_verify <-> self_refine -> END
    """

    def plan_node(state: CodeReviewGraphState) -> dict[str, Any]:
        t0 = time.perf_counter()
        files = state["files"]
        plan = build_review_plan(
            files=files,
            code_language=state["code_language"],
            focus=state["focus"],
            available_tools=registry.tool_names(),
            include_static_analysis=state["include_static_analysis"],
            include_rag=state["include_rag"],
            has_rag_chunks=has_rag_chunks,
            max_iterations=state["max_iterations"],
            max_tool_calls=state["max_tool_calls"],
        )
        system_prompt, user_prompt = _build_tool_agent_prompts(
            plan=plan,
            files=files,
            raw_diff=state.get("raw_diff"),
            strictness=state["strictness"],
            instructions=state["instructions"],
            ui_language=state["ui_language"],
        )

        if state["provider"] == "anthropic":
            tools_payload = registry.anthropic_schemas()
            messages: list[dict[str, Any]] = [{"role": "user", "content": user_prompt}]
        else:
            tools_payload = registry.ollama_schemas()
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        step = AgentStep(
            step="plan",
            status="completed",
            summary=(
                f"LangGraph Plan: {len(plan.planned_steps)}-step review for {len(files)} file(s) "
                f"with {len(plan.available_tools)} tools "
                f"(budget: {state['max_iterations']} iters / {state['max_tool_calls']} calls)."
            ),
            duration_ms=int((time.perf_counter() - t0) * 1000),
        )
        return {
            "plan": plan,
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "tools_payload": tools_payload,
            "messages": messages,
            "iteration": 0,
            "pending_tool_calls": [],
            "tool_records": [],
            "seen_signatures": [],
            "consecutive_dup_turns": 0,
            "stopping_reason": "max_iterations_reached",
            "raw_output": "",
            "refine_round": 0,
            "pending_blocking_signals": [],
            "verify_done": False,
            "trace": [*state.get("trace", []), step],
            "new_steps": [step],
        }

    def agent_act_node(state: CodeReviewGraphState) -> dict[str, Any]:
        iteration = int(state.get("iteration", 0)) + 1
        messages = list(state["messages"])
        t_act = time.perf_counter()

        turn = agent._chat_with_tools(
            provider=state["provider"],
            model_name=state["model_name"],
            messages=messages,
            tools=state["tools_payload"],
            system_prompt=state["system_prompt"],
        )
        act_ms = int((time.perf_counter() - t_act) * 1000)

        if turn.assistant_message:
            messages.append(turn.assistant_message)
        else:
            messages.append({"role": "assistant", "content": turn.text})

        emitted: list[AgentStep] = []

        if not turn.tool_calls:
            extracted_thought, cleaned_final = _split_leading_thought(turn.text)
            if extracted_thought:
                emitted.append(
                    AgentStep(
                        step=f"thought_{iteration}",
                        status="completed",
                        summary=extracted_thought,
                        duration_ms=0,
                    )
                )
            emitted.append(
                AgentStep(
                    step=f"act_{iteration}",
                    status="completed",
                    summary=(
                        f"Iteration {iteration}: {state['provider']}:{state['model_name']} finished reasoning "
                        f"with final review (stop_reason={turn.stop_reason})."
                    ),
                    duration_ms=act_ms,
                )
            )
            return {
                "iteration": iteration,
                "messages": messages,
                "pending_tool_calls": [],
                "raw_output": cleaned_final,
                "stopping_reason": "completed_final_answer",
                "trace": [*state.get("trace", []), *emitted],
                "new_steps": emitted,
            }

        called_names = ", ".join(tc.name for tc in turn.tool_calls)
        emitted.append(
            AgentStep(
                step=f"thought_{iteration}",
                status="completed",
                summary=_format_thought_summary(turn.text, called_names, iteration),
                duration_ms=0,
            )
        )
        emitted.append(
            AgentStep(
                step=f"act_{iteration}",
                status="completed",
                summary=f"Iteration {iteration}: LLM requested {len(turn.tool_calls)} tool call(s) ({called_names}).",
                duration_ms=act_ms,
            )
        )
        return {
            "iteration": iteration,
            "messages": messages,
            "pending_tool_calls": list(turn.tool_calls),
            "trace": [*state.get("trace", []), *emitted],
            "new_steps": emitted,
        }

    def tool_observe_node(state: CodeReviewGraphState) -> dict[str, Any]:
        t_obs = time.perf_counter()
        iteration = int(state["iteration"])
        provider = state["provider"]
        max_tool_calls = int(state["max_tool_calls"])
        messages = list(state["messages"])
        tool_records = list(state.get("tool_records", []))
        seen_list = list(state.get("seen_signatures", []))
        seen_set = set(seen_list)
        consecutive_dup_turns = int(state.get("consecutive_dup_turns", 0))

        anthropic_results: list[dict[str, Any]] = []
        turn_obs_summaries: list[str] = []
        turn_all_duplicates = True
        budget_hit = False

        for call in state.get("pending_tool_calls", []):
            if len(tool_records) >= max_tool_calls:
                budget_hit = True
                obs_json = json.dumps(
                    {
                        "ok": False,
                        "tool": call.name,
                        "error": (
                            f"Tool call budget ({max_tool_calls}) reached. "
                            "Stop calling tools and produce the final code review report now."
                        ),
                    }
                )
                turn_obs_summaries.append(f"{call.name}=budget_reached")
            else:
                sig = (call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False))
                if sig in seen_set:
                    obs_json = json.dumps(
                        {
                            "ok": False,
                            "tool": call.name,
                            "error": (
                                "Duplicate tool call with identical arguments already executed. "
                                "Use prior observations or finish your final review."
                            ),
                        }
                    )
                    turn_obs_summaries.append(f"{call.name}=duplicate_skipped")
                else:
                    turn_all_duplicates = False
                    seen_set.add(sig)
                    seen_list.append(sig)
                    record = registry.execute(iteration=iteration, tool_call=call)
                    tool_records.append(record)
                    obs_json = format_observation_json(record)
                    turn_obs_summaries.append(f"{call.name}={'ok' if record.ok else 'error'}")

            if provider == "anthropic":
                anthropic_results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": obs_json,
                    }
                )
            else:
                messages.append(
                    {
                        "role": "tool",
                        "name": call.name,
                        "content": obs_json,
                    }
                )

        if provider == "anthropic":
            messages.append({"role": "user", "content": anthropic_results})

        stopping_reason = state.get("stopping_reason", "max_iterations_reached")
        if budget_hit:
            stopping_reason = "max_tool_calls_reached"
        elif turn_all_duplicates:
            consecutive_dup_turns += 1
            if consecutive_dup_turns >= 2:
                stopping_reason = "duplicate_loop_guard"
        else:
            consecutive_dup_turns = 0

        if stopping_reason not in ("max_tool_calls_reached", "duplicate_loop_guard"):
            if iteration >= int(state["max_iterations"]):
                stopping_reason = "max_iterations_reached"

        obs_step = AgentStep(
            step=f"observe_{iteration}",
            status="completed",
            summary=f"Iteration {iteration}: Observed [{', '.join(turn_obs_summaries)}].",
            duration_ms=int((time.perf_counter() - t_obs) * 1000),
        )
        return {
            "messages": messages,
            "pending_tool_calls": [],
            "tool_records": tool_records,
            "seen_signatures": seen_list,
            "consecutive_dup_turns": consecutive_dup_turns,
            "stopping_reason": stopping_reason,
            "trace": [*state.get("trace", []), obs_step],
            "new_steps": [obs_step],
        }

    def finalize_stop_node(state: CodeReviewGraphState) -> dict[str, Any]:
        """Tool-free synthesis turn invoked when a stopping guard ends the tool loop early."""
        t_final = time.perf_counter()
        stopping_reason = state.get("stopping_reason", "max_iterations_reached")
        tool_records = state.get("tool_records", [])
        obs_digest = "\n".join(
            f"- [{r.tool_name}] ({'ok' if r.ok else 'error'}): "
            f"{json.dumps(r.output if r.ok else {'error': r.error}, ensure_ascii=False)[:1200]}"
            for r in tool_records
        )
        synth_user = (
            f"{state['user_prompt']}\n\n"
            f"COLLECTED TOOL OBSERVATIONS (stopping_reason={stopping_reason}):\n"
            f"{obs_digest or 'No tool observations recorded.'}\n\n"
            f"Now write the complete final Markdown code review + trailing ```json block. Do NOT call any tools."
        )
        ui_language = state["ui_language"]
        final_text = agent._call_llm(
            provider=state["provider"],
            model_name=state["model_name"],
            system_prompt=CLAUDE_REVIEW_SYSTEM_PROMPT_KM if ui_language == "km" else CLAUDE_REVIEW_SYSTEM_PROMPT,
            user_prompt=synth_user,
        )
        step = AgentStep(
            step="finalize_after_stop",
            status="completed",
            summary=(
                f"Stopping condition `{stopping_reason}` triggered after {len(tool_records)} tool call(s); "
                f"synthesized final review."
            ),
            duration_ms=int((time.perf_counter() - t_final) * 1000),
        )
        return {
            "raw_output": final_text,
            "trace": [*state.get("trace", []), step],
            "new_steps": [step],
        }

    def verify_findings_node(state: CodeReviewGraphState) -> dict[str, Any]:
        t_verify = time.perf_counter()
        files = state["files"]
        ui_language = state["ui_language"]
        effective_hits = list(registry.collected_hits)
        if state["include_static_analysis"]:
            effective_signals = (
                list(registry.observed_static_signals)
                if registry.observed_static_signals
                else run_static_analysis(files, ui_language=ui_language)
            )
        else:
            effective_signals = []

        default_file = files[0].filename if files else "snippet.txt"
        verdict, score, summary, markdown_body, patched_code, findings = parse_review_output(
            state.get("raw_output", ""),
            hits=effective_hits,
            static_signals=effective_signals,
            default_file=default_file,
        )

        if not patched_code and findings:
            dummy_prepared = PreparedReview(
                input_type=state["input_type"],
                code_language=state["code_language"],
                filenames=[f.filename for f in files],
                files=files,
                static_signals=effective_signals,
                hits=effective_hits,
                guideline_hit_count=sum(1 for h in effective_hits if h.chunk.doc_id not in registry.code_doc_ids),
                codebase_hit_count=sum(1 for h in effective_hits if h.chunk.doc_id in registry.code_doc_ids),
                system_prompt="",
                user_prompt="",
                trace=[],
            )
            patched_code = agent.generate_fixed_code_fallback(
                dummy_prepared,
                findings,
                provider=state["provider"],
                model_name=state["model_name"],
            )

        stopping_reason = state.get("stopping_reason", "completed_final_answer")
        step = AgentStep(
            step="verify_findings",
            status="completed",
            summary=(
                f"Verified {len(findings)} finding(s), validated citations against {len(effective_hits)} "
                f"RAG source(s), verdict={verdict}, score={score}/100 (stop={stopping_reason})."
            ),
            duration_ms=int((time.perf_counter() - t_verify) * 1000),
        )
        return {
            "verdict": verdict,
            "overall_score": score,
            "summary": summary,
            "review_markdown": markdown_body,
            "patched_code": patched_code,
            "findings": findings,
            "effective_hits": effective_hits,
            "effective_signals": effective_signals,
            "trace": [*state.get("trace", []), step],
            "new_steps": [step],
        }

    def self_verify_node(state: CodeReviewGraphState) -> dict[str, Any]:
        """Verify generated `patched_code` via AST & static security scan; decide whether to refine."""
        patched_code = (state.get("patched_code") or "").strip()
        files = state["files"]
        max_rounds = int(state.get("max_verify_rounds", 2))
        refine_round = int(state.get("refine_round", 0))

        if not state["include_static_analysis"]:
            step = AgentStep(
                step="self_verify",
                status="skipped",
                summary="Self-verification skipped because static analysis is disabled.",
                duration_ms=0,
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        if max_rounds <= 0:
            step = AgentStep(
                step="self_verify",
                status="skipped",
                summary="Self-verification loop disabled (max_verify_rounds=0).",
                duration_ms=0,
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        if not patched_code or not files:
            step = AgentStep(
                step="self_verify",
                status="skipped",
                summary="No patched code generated to verify.",
                duration_ms=0,
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        # Reuse clean verification result already produced by `verify_patched_code` tool during Loop 1
        if refine_round == 0:
            cached = registry.verified_patches.get(patched_code)
            if cached is not None and cached.passed:
                step = AgentStep(
                    step="self_verify",
                    status="completed",
                    summary="Patched code already verified clean during agent tool loop (0 blocking issues).",
                    duration_ms=0,
                )
                return {
                    "verify_done": True,
                    "pending_blocking_signals": [],
                    "trace": [*state.get("trace", []), step],
                    "new_steps": [step],
                }

        t_check = time.perf_counter()
        primary = files[0]
        signals = run_static_analysis(
            [CodeFileInput(filename=primary.filename, content=patched_code, language=primary.language)],
            ui_language="en",
        )
        blocking = [s for s in signals if s.severity in VERIFY_BLOCKING_SEVERITIES]

        if not blocking:
            step = AgentStep(
                step="self_verify",
                status="completed",
                summary=(
                    f"Verified fixed code via static & AST checks "
                    f"(0 blocking issues after {refine_round} refinement round(s))."
                ),
                duration_ms=int((time.perf_counter() - t_check) * 1000),
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        if refine_round >= max_rounds:
            rules = ", ".join(dict.fromkeys(s.rule_id for s in blocking))
            step = AgentStep(
                step="self_verify",
                status="completed",
                summary=(
                    f"Completed {refine_round} refinement round(s) (max reached); "
                    f"{len(blocking)} issue(s) remain ({rules})."
                ),
                duration_ms=int((time.perf_counter() - t_check) * 1000),
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        # Route to self_refine node
        return {
            "verify_done": False,
            "pending_blocking_signals": blocking,
            "new_steps": [],
        }

    def self_refine_node(state: CodeReviewGraphState) -> dict[str, Any]:
        """Ask the LLM to self-correct blocking AST/security errors found in `patched_code`."""
        t_refine = time.perf_counter()
        primary = state["files"][0]
        current_code = (state.get("patched_code") or "").strip()
        blocking = state.get("pending_blocking_signals", [])
        next_round = int(state.get("refine_round", 0)) + 1
        max_rounds = int(state.get("max_verify_rounds", 2))

        rule_summary = ", ".join(dict.fromkeys(s.rule_id for s in blocking))
        diagnostics = "\n".join(
            f"- [{s.severity.upper()} | {s.rule_id}] Line {s.line}: {s.message} (Fix hint: {s.suggestion})"
            for s in blocking[:10]
        )
        sys_prompt = (
            "You are an automated code-repair agent in a self-verification loop. "
            "Your previous fixed code failed static/AST security verification. "
            "Return ONLY ONE fenced code block containing the complete, corrected, runnable code "
            "that resolves EVERY reported verification error without introducing new issues. "
            "Do not add prose or explanations."
        )
        user_prompt = (
            f"FILE: {primary.filename} ({primary.language})\n"
            f"VERIFICATION ROUND: {next_round} of {max_rounds}\n"
            f"STATIC/AST ERRORS FOUND IN YOUR PREVIOUS PATCH:\n{diagnostics}\n\n"
            f"CURRENT PATCHED CODE TO FIX:\n```{primary.language}\n{current_code[:12000]}\n```\n\n"
            f"Return ONLY the corrected code inside ```{primary.language} ... ```:"
        )

        try:
            reply = agent._call_llm(
                provider=state["provider"],
                model_name=state["model_name"],
                system_prompt=sys_prompt,
                user_prompt=user_prompt,
                num_predict=1024,
            )
        except Exception:
            step = AgentStep(
                step="self_verify",
                status="completed",
                summary=(
                    f"Static verification found {len(blocking)} remaining issue(s) ({rule_summary}); "
                    f"refinement round {next_round} could not complete."
                ),
                duration_ms=int((time.perf_counter() - t_refine) * 1000),
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        candidate = _extract_code_block(reply)
        if not candidate:
            stripped = (reply or "").strip()
            candidate = "" if _is_placeholder_patch(stripped) else stripped

        if not candidate or candidate == current_code:
            step = AgentStep(
                step="self_verify",
                status="completed",
                summary=(
                    f"Stopped verification loop at round {next_round} (no further code changes); "
                    f"{len(blocking)} issue(s) remain ({rule_summary})."
                ),
                duration_ms=int((time.perf_counter() - t_refine) * 1000),
            )
            return {
                "verify_done": True,
                "pending_blocking_signals": [],
                "trace": [*state.get("trace", []), step],
                "new_steps": [step],
            }

        step = AgentStep(
            step=f"self_refine_{next_round}",
            status="completed",
            summary=(
                f"Refinement round {next_round}: static check flagged {len(blocking)} issue(s) "
                f"({rule_summary}); regenerated refined patch."
            ),
            duration_ms=int((time.perf_counter() - t_refine) * 1000),
        )
        return {
            "patched_code": candidate,
            "refine_round": next_round,
            "pending_blocking_signals": [],
            "verify_done": False,
            "trace": [*state.get("trace", []), step],
            "new_steps": [step],
        }

    # ---------- LangGraph Conditional Edge Routers ----------

    def route_after_act(state: CodeReviewGraphState) -> Literal["tool_observe", "verify_findings"]:
        if state.get("pending_tool_calls"):
            return "tool_observe"
        return "verify_findings"

    def route_after_observe(state: CodeReviewGraphState) -> Literal["agent_act", "finalize_stop"]:
        reason = state.get("stopping_reason", "")
        if reason in ("max_tool_calls_reached", "duplicate_loop_guard"):
            return "finalize_stop"
        if int(state.get("iteration", 0)) >= int(state["max_iterations"]):
            return "finalize_stop"
        return "agent_act"

    def route_after_self_verify(state: CodeReviewGraphState) -> Literal["self_refine", "__end__"]:
        if not state.get("verify_done", True) and state.get("pending_blocking_signals"):
            return "self_refine"
        return END

    def route_after_self_refine(state: CodeReviewGraphState) -> Literal["self_verify", "__end__"]:
        if state.get("verify_done", False):
            return END
        return "self_verify"

    # ---------- Assemble & Compile LangGraph StateGraph ----------

    workflow = StateGraph(CodeReviewGraphState)
    workflow.add_node("plan", plan_node)
    workflow.add_node("agent_act", agent_act_node)
    workflow.add_node("tool_observe", tool_observe_node)
    workflow.add_node("finalize_stop", finalize_stop_node)
    workflow.add_node("verify_findings", verify_findings_node)
    workflow.add_node("self_verify", self_verify_node)
    workflow.add_node("self_refine", self_refine_node)

    workflow.add_edge(START, "plan")
    workflow.add_edge("plan", "agent_act")
    workflow.add_conditional_edges(
        "agent_act",
        route_after_act,
        {
            "tool_observe": "tool_observe",
            "verify_findings": "verify_findings",
        },
    )
    workflow.add_conditional_edges(
        "tool_observe",
        route_after_observe,
        {
            "agent_act": "agent_act",
            "finalize_stop": "finalize_stop",
        },
    )
    workflow.add_edge("finalize_stop", "verify_findings")
    workflow.add_edge("verify_findings", "self_verify")
    workflow.add_conditional_edges(
        "self_verify",
        route_after_self_verify,
        {
            "self_refine": "self_refine",
            END: END,
        },
    )
    workflow.add_conditional_edges(
        "self_refine",
        route_after_self_refine,
        {
            "self_verify": "self_verify",
            END: END,
        },
    )

    return workflow.compile()


def _state_to_result(
    final_state: CodeReviewGraphState,
    *,
    inspect_step: AgentStep | None = None,
) -> CodeReviewResult:
    trace_steps = list(final_state.get("trace", []))
    if inspect_step is not None:
        trace_steps = [inspect_step, *trace_steps]
    plan_obj = final_state.get("plan")
    tool_records = final_state.get("tool_records", [])
    return CodeReviewResult(
        input_type=final_state["input_type"],
        code_language=final_state["code_language"],
        filenames=[f.filename for f in final_state["files"]],
        provider=final_state["provider"],
        model_used=final_state["model_name"],
        verdict=final_state.get("verdict", "comment"),
        overall_score=int(final_state.get("overall_score", 70)),
        summary=final_state.get("summary", ""),
        review_markdown=final_state.get("review_markdown", ""),
        patched_code=final_state.get("patched_code", ""),
        findings=list(final_state.get("findings", [])),
        hits=list(final_state.get("effective_hits", [])),
        trace=[asdict(s) for s in trace_steps],
        plan=plan_obj.model_dump() if plan_obj is not None else None,
        tool_calls=[r.model_dump() for r in tool_records],
    )


class LangGraphCodeReviewer:
    """High-level runner for the compiled LangGraph Code Reviewer StateGraph (sync + live node streaming)."""

    def __init__(self, agent: CodeReviewerAgent):
        self.agent = agent

    def _prepare_graph_and_state(
        self,
        *,
        input_type: str,
        code_language: str,
        files: list[CodeFileInput],
        raw_diff: str | None,
        focus: list[str],
        strictness: str,
        instructions: str,
        ui_language: str,
        provider: str,
        model_name: str,
        include_rag: bool,
        include_static_analysis: bool,
        index: VectorIndex | QdrantVectorStore | None,
        embedder: Embedder | None,
        min_score: float,
        doc_ids: set[int] | None,
        pdf_doc_ids: set[int] | None,
        code_doc_ids: set[int] | None,
        max_iterations: int,
        max_tool_calls: int,
        max_verify_rounds: int,
    ) -> tuple[Any, CodeReviewGraphState, CodeReviewToolRegistry]:
        if not self.agent.supports_tool_calling(provider):
            raise ToolCallingUnsupportedError(f"Provider '{provider}' does not expose chat_with_tools.")

        registry = CodeReviewToolRegistry(
            files=files,
            static_scanner=run_static_analysis,
            blocking_severities=VERIFY_BLOCKING_SEVERITIES,
            include_rag=include_rag,
            include_static_analysis=include_static_analysis,
            index=index,
            embedder=embedder,
            min_score=min_score,
            doc_ids=doc_ids,
            pdf_doc_ids=pdf_doc_ids,
            code_doc_ids=code_doc_ids,
        )
        has_chunks = bool(index is not None and index.has_chunks())
        compiled = build_code_review_graph(
            agent=self.agent,
            registry=registry,
            has_rag_chunks=has_chunks,
        )
        initial_state: CodeReviewGraphState = {
            "input_type": input_type,
            "code_language": code_language,
            "files": files,
            "raw_diff": raw_diff,
            "focus": focus,
            "strictness": strictness,
            "instructions": instructions,
            "ui_language": ui_language,
            "provider": provider,
            "model_name": model_name,
            "include_rag": include_rag,
            "include_static_analysis": include_static_analysis,
            "max_iterations": max_iterations,
            "max_tool_calls": max_tool_calls,
            "max_verify_rounds": max_verify_rounds,
            "trace": [],
            "new_steps": [],
        }
        return compiled, initial_state, registry

    def run(
        self,
        *,
        inspect_step: AgentStep | None = None,
        **kwargs: Any,
    ) -> tuple[CodeReviewResult, CodeReviewToolRegistry]:
        compiled, initial_state, registry = self._prepare_graph_and_state(**kwargs)
        recursion_limit = max(25, (kwargs["max_iterations"] * 3) + (kwargs["max_verify_rounds"] * 3) + 10)
        final_state: CodeReviewGraphState = compiled.invoke(
            initial_state,
            config={"recursion_limit": recursion_limit},
        )
        return _state_to_result(final_state, inspect_step=inspect_step), registry

    def stream_events(
        self,
        *,
        inspect_step: AgentStep | None = None,
        **kwargs: Any,
    ) -> Iterator[tuple[str, Any]]:
        """
        Stream live LangGraph node updates as `("step", AgentStep)` events, ending with
        `("result", (CodeReviewResult, CodeReviewToolRegistry))`.
        """
        compiled, initial_state, registry = self._prepare_graph_and_state(**kwargs)
        recursion_limit = max(25, (kwargs["max_iterations"] * 3) + (kwargs["max_verify_rounds"] * 3) + 10)

        merged_state: dict[str, Any] = dict(initial_state)
        if inspect_step is not None:
            yield ("step", inspect_step)

        for chunk in compiled.stream(
            initial_state,
            config={"recursion_limit": recursion_limit},
            stream_mode="updates",
        ):
            for _node_name, node_update in chunk.items():
                if not isinstance(node_update, dict):
                    continue
                merged_state.update(node_update)
                for step in node_update.get("new_steps") or []:
                    yield ("step", step)

        result = _state_to_result(merged_state, inspect_step=inspect_step)  # type: ignore[arg-type]
        yield ("result", (result, registry))


def get_langgraph_topology() -> dict[str, Any]:
    """Return the compiled LangGraph StateGraph nodes, edges, and Mermaid diagram."""
    from app.core.claude_client import AnthropicClient
    from app.core.llm import OllamaClient

    dummy_agent = CodeReviewerAgent(ollama=OllamaClient(), anthropic=AnthropicClient(api_key=""))
    dummy_registry = CodeReviewToolRegistry(
        files=[],
        static_scanner=lambda *_a, **_kw: [],
        blocking_severities=VERIFY_BLOCKING_SEVERITIES,
    )
    compiled = build_code_review_graph(agent=dummy_agent, registry=dummy_registry)
    graph_repr = compiled.get_graph()
    nodes = [node_id for node_id in graph_repr.nodes.keys()]
    edges = [
        {
            "source": edge.source,
            "target": edge.target,
            "conditional": bool(edge.conditional),
        }
        for edge in graph_repr.edges
    ]
    return {
        "framework": "langgraph",
        "pattern": "plan-thought-act-observe + self-verify-refine",
        "nodes": nodes,
        "edges": edges,
        "mermaid": graph_repr.draw_mermaid(),
    }
