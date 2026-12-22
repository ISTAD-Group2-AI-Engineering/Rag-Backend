"""Pydantic-validated code-review tools, JSON schemas, and execution registry for LLM function calling."""
from __future__ import annotations

import ast
import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.code_loader import detect_language
from app.core.models import Hit
from app.core.qdrant_store import QdrantVectorStore
from app.core.retrieval import Embedder, VectorIndex

# ---------- Shared Tool Context & Result Contracts ----------


class ToolCallSpec(BaseModel):
    """Normalized LLM function call emitted by Ollama or Anthropic Claude."""

    id: str = Field(default="")
    name: str = Field(..., min_length=1, max_length=80)
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolChatResponse(BaseModel):
    """Unified single-turn response from a tool-calling LLM (Ollama or Claude)."""

    text: str = ""
    tool_calls: list[ToolCallSpec] = Field(default_factory=list)
    stop_reason: str = "end_turn"
    assistant_message: dict[str, Any] = Field(default_factory=dict)


class ToolExecutionRecord(BaseModel):
    """Pydantic-validated audit record for a single Act -> Observe tool execution."""

    iteration: int = Field(..., ge=1)
    tool_call_id: str = Field(default="")
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    output: dict[str, Any] = Field(default_factory=dict)
    error: str = ""
    duration_ms: int = Field(default=0, ge=0)


class ReviewPlan(BaseModel):
    """Structured Plan produced before entering the Act-Observe tool loop."""

    goal: str
    filenames: list[str]
    code_language: str
    focus_areas: list[str]
    planned_steps: list[str]
    available_tools: list[str]
    max_iterations: int = Field(..., ge=1, le=10)
    max_tool_calls: int = Field(..., ge=1, le=20)


# ---------- Tool 1: inspect_code_structure ----------


class InspectCodeInput(BaseModel):
    """Input schema for inspecting a submitted source file's structure and symbols."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Name of the submitted file to inspect (e.g., 'app.py').",
    )


class InspectCodeOutput(BaseModel):
    """Structured code metrics and extracted symbols."""

    filename: str
    language: str
    line_count: int
    char_count: int
    functions: list[str] = Field(default_factory=list)
    classes: list[str] = Field(default_factory=list)
    imports: list[str] = Field(default_factory=list)
    has_syntax_error: bool = False
    syntax_error_detail: str = ""


# ---------- Tool 2: get_code_lines ----------


class GetCodeLinesInput(BaseModel):
    """Input schema for reading a specific line range of a submitted file."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Name of the submitted file to read.",
    )
    start_line: int = Field(
        default=1,
        ge=1,
        le=100_000,
        description="1-based starting line number (inclusive).",
    )
    end_line: int = Field(
        default=60,
        ge=1,
        le=100_000,
        description="1-based ending line number (inclusive, max 120 lines per call).",
    )


class GetCodeLinesOutput(BaseModel):
    """Numbered source lines for targeted inspection."""

    filename: str
    start_line: int
    end_line: int
    total_lines: int
    snippet: str


# ---------- Tool 3: run_static_security_scan ----------


class StaticScanInput(BaseModel):
    """Input schema for running deterministic AST & security regex checks."""

    model_config = ConfigDict(extra="forbid")

    filename: str | None = Field(
        default=None,
        max_length=200,
        description="Optional specific submitted filename to scan. Omit to scan all submitted files.",
    )
    include_low_severity: bool = Field(
        default=True,
        description="Whether to include low-severity maintainability signals (e.g., TODO markers, long functions).",
    )


class StaticFindingDTO(BaseModel):
    """Validated static analysis diagnostic item."""

    file: str
    line: int
    severity: Literal["critical", "high", "medium", "low", "info"]
    category: str
    rule_id: str
    message: str
    suggestion: str


class StaticScanOutput(BaseModel):
    """Validated output of deterministic static & security analysis."""

    scanned_files: list[str]
    total_signals: int
    blocking_count: int
    signals: list[StaticFindingDTO] = Field(default_factory=list)


# ---------- Tool 4: search_knowledge_base ----------


class KnowledgeSearchInput(BaseModel):
    """Input schema for searching uploaded PDF coding guidelines and indexed codebase files."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        ...,
        min_length=2,
        max_length=400,
        description="Semantic search query (e.g., 'SQL injection parameterized query policy').",
    )
    scope: Literal["all", "guidelines", "codebase"] = Field(
        default="all",
        description="Which RAG corpus to search: 'guidelines' (PDFs), 'codebase' (indexed code), or 'all'.",
    )
    top_k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Maximum number of passages to retrieve.",
    )


class RetrievedPassageDTO(BaseModel):
    """Validated retrieved passage with exact citation label."""

    citation_label: str
    source: str
    page: int
    kind: Literal["guideline", "codebase"]
    score: float
    text: str


class KnowledgeSearchOutput(BaseModel):
    """Validated output of RAG knowledge base search."""

    query: str
    scope: str
    hit_count: int
    passages: list[RetrievedPassageDTO] = Field(default_factory=list)


# ---------- Tool 5: verify_patched_code ----------


class VerifyPatchInput(BaseModel):
    """Input schema for verifying a candidate fixed code snippet via AST & security rules."""

    model_config = ConfigDict(extra="forbid")

    filename: str = Field(
        ...,
        min_length=1,
        max_length=200,
        description="Target filename of the candidate fixed code (determines language checks).",
    )
    patched_code: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="Complete proposed fixed source code to verify.",
    )
    language: str | None = Field(
        default=None,
        max_length=40,
        description="Optional explicit programming language override (e.g., 'python', 'typescript').",
    )


class VerifyPatchOutput(BaseModel):
    """Validated verification result for a proposed code fix."""

    filename: str
    language: str
    passed: bool
    blocking_count: int
    total_signals: int
    remaining_issues: list[StaticFindingDTO] = Field(default_factory=list)


# ---------- Registered Tool Wrapper & Schema Builder ----------


def _clean_json_schema(schema: dict[str, Any]) -> dict[str, Any]:
    """Strip Pydantic root `title` noise while keeping valid strict JSON Schema for LLMs."""
    cleaned = dict(schema)
    cleaned.pop("title", None)
    return cleaned


@dataclass(frozen=True)
class RegisteredTool:
    name: str
    description: str
    input_model: type[BaseModel]
    output_model: type[BaseModel]
    handler: Callable[[BaseModel], BaseModel]

    def input_json_schema(self) -> dict[str, Any]:
        return _clean_json_schema(self.input_model.model_json_schema())

    def output_json_schema(self) -> dict[str, Any]:
        return _clean_json_schema(self.output_model.model_json_schema())

    def to_anthropic_tool(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_json_schema(),
        }

    def to_ollama_tool(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_json_schema(),
            },
        }

    def to_public_spec(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_json_schema(),
            "output_schema": self.output_json_schema(),
            "anthropic_schema": self.to_anthropic_tool(),
            "ollama_schema": self.to_ollama_tool(),
        }


# ---------- Symbol Extraction Helper ----------

_FUNC_RE = re.compile(
    r"^\s*(?:export\s+)?(?:default\s+)?(?:pub\s+)?(?:async\s+)?(?:def|function|func|fn)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_CLASS_RE = re.compile(
    r"^\s*(?:export\s+)?(?:public\s+|private\s+)?(?:class|interface|struct|enum)\s+([A-Za-z_][A-Za-z0-9_]*)",
    re.MULTILINE,
)
_IMPORT_RE = re.compile(
    r"^\s*(?:import|from|using|require)\s+([A-Za-z0-9_./'\"]+)",
    re.MULTILINE,
)


def _inspect_file_content(filename: str, content: str, language: str) -> InspectCodeOutput:
    lang = (language or "").strip().lower() or detect_language(filename, content)
    lines = content.splitlines()
    functions: list[str] = []
    classes: list[str] = []
    imports: list[str] = []
    has_syntax_error = False
    syntax_error_detail = ""

    if lang == "python":
        try:
            tree = ast.parse(content)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    functions.append(node.name)
                elif isinstance(node, ast.ClassDef):
                    classes.append(node.name)
                elif isinstance(node, ast.Import):
                    imports.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imports.append(node.module)
        except SyntaxError as exc:
            has_syntax_error = True
            syntax_error_detail = f"Line {exc.lineno or 1}: {exc.msg}"
            functions = _FUNC_RE.findall(content)
            classes = _CLASS_RE.findall(content)
            imports = _IMPORT_RE.findall(content)
    else:
        functions = _FUNC_RE.findall(content)
        classes = _CLASS_RE.findall(content)
        imports = _IMPORT_RE.findall(content)

    return InspectCodeOutput(
        filename=filename,
        language=lang,
        line_count=len(lines),
        char_count=len(content),
        functions=list(dict.fromkeys(functions))[:40],
        classes=list(dict.fromkeys(classes))[:30],
        imports=list(dict.fromkeys(imports))[:30],
        has_syntax_error=has_syntax_error,
        syntax_error_detail=syntax_error_detail,
    )


# ---------- Tool Registry with Live Review State ----------


class CodeReviewToolRegistry:
    """
    Holds all code-review tools bound to a single review session, validates every input & output
    with Pydantic v2, and accumulates verified RAG hits and static signals observed during the loop.
    """

    def __init__(
        self,
        *,
        files: list[Any],  # list[CodeFileInput]
        static_scanner: Callable[..., list[Any]],
        blocking_severities: set[str],
        include_rag: bool = True,
        include_static_analysis: bool = True,
        index: VectorIndex | QdrantVectorStore | None = None,
        embedder: Embedder | None = None,
        min_score: float = 0.55,
        doc_ids: set[int] | None = None,
        pdf_doc_ids: set[int] | None = None,
        code_doc_ids: set[int] | None = None,
    ):
        self.files = list(files)
        self._files_by_name = {f.filename: f for f in self.files}
        self._static_scanner = static_scanner
        self._blocking_severities = set(blocking_severities)
        self.include_rag = include_rag
        self.include_static_analysis = include_static_analysis
        self.index = index
        self.embedder = embedder
        self.min_score = min_score
        self.doc_ids = doc_ids
        self.pdf_doc_ids = pdf_doc_ids or set()
        self.code_doc_ids = code_doc_ids or set()

        # Accumulated observations across tool calls so final report & citations stay grounded
        self.collected_hits: list[Hit] = []
        self._seen_hit_keys: set[tuple[str, int, int]] = set()
        self.observed_static_signals: list[Any] = []
        self.verified_patches: dict[str, VerifyPatchOutput] = {}

        self._tools: dict[str, RegisteredTool] = self._build_tools()

    def _resolve_file(self, filename: str):
        exact = self._files_by_name.get(filename)
        if exact is not None:
            return exact
        # Allow basename match when LLM omits directory prefix
        for f in self.files:
            if f.filename.endswith(f"/{filename}") or f.filename.endswith(f"\\{filename}"):
                return f
        if len(self.files) == 1:
            return self.files[0]
        available = ", ".join(f.filename for f in self.files)
        raise ValueError(f"File '{filename}' not found in submission. Available files: {available}")

    def _build_tools(self) -> dict[str, RegisteredTool]:
        tools = [
            RegisteredTool(
                name="inspect_code_structure",
                description=(
                    "Inspect a submitted source file to get its programming language, line count, "
                    "functions, classes, imports, and Python syntax validity."
                ),
                input_model=InspectCodeInput,
                output_model=InspectCodeOutput,
                handler=self._tool_inspect_code,
            ),
            RegisteredTool(
                name="get_code_lines",
                description=(
                    "Read a specific numbered line range from a submitted file to inspect suspicious "
                    "logic or verify line numbers before reporting a finding."
                ),
                input_model=GetCodeLinesInput,
                output_model=GetCodeLinesOutput,
                handler=self._tool_get_code_lines,
            ),
            RegisteredTool(
                name="run_static_security_scan",
                description=(
                    "Run deterministic Python AST checks and cross-language security/quality regex "
                    "rules (hardcoded secrets, SQL injection, eval/exec, shell=True, XSS, weak hashes, "
                    "mutable defaults, bare except, unsafe pickle/yaml) on the submitted code."
                ),
                input_model=StaticScanInput,
                output_model=StaticScanOutput,
                handler=self._tool_static_scan,
            ),
            RegisteredTool(
                name="search_knowledge_base",
                description=(
                    "Search the project RAG vector store for relevant coding standards, PDF security "
                    "guidelines, and indexed codebase context. Returns verified [Source N: ...] labels."
                ),
                input_model=KnowledgeSearchInput,
                output_model=KnowledgeSearchOutput,
                handler=self._tool_search_kb,
            ),
            RegisteredTool(
                name="verify_patched_code",
                description=(
                    "Verify a proposed fixed version of the code by running AST syntax validation "
                    "and security/bug static rules before finalizing the review report."
                ),
                input_model=VerifyPatchInput,
                output_model=VerifyPatchOutput,
                handler=self._tool_verify_patch,
            ),
        ]
        return {tool.name: tool for tool in tools}

    # ---------- Concrete Python Tool Functions ----------

    def _tool_inspect_code(self, data: BaseModel) -> InspectCodeOutput:
        inp = InspectCodeInput.model_validate(data)
        target = self._resolve_file(inp.filename)
        return _inspect_file_content(target.filename, target.content, target.language)

    def _tool_get_code_lines(self, data: BaseModel) -> GetCodeLinesOutput:
        inp = GetCodeLinesInput.model_validate(data)
        target = self._resolve_file(inp.filename)
        lines = target.content.splitlines()
        total = len(lines)
        start = min(inp.start_line, max(1, total))
        end = min(inp.end_line, start + 119, max(1, total))
        if end < start:
            end = start
        numbered = "\n".join(
            f"{idx:>4}: {lines[idx - 1]}" for idx in range(start, end + 1) if idx - 1 < total
        )
        return GetCodeLinesOutput(
            filename=target.filename,
            start_line=start,
            end_line=end,
            total_lines=total,
            snippet=numbered,
        )

    def _tool_static_scan(self, data: BaseModel) -> StaticScanOutput:
        inp = StaticScanInput.model_validate(data)
        if not self.include_static_analysis:
            return StaticScanOutput(
                scanned_files=[],
                total_signals=0,
                blocking_count=0,
                signals=[],
            )
        targets = [self._resolve_file(inp.filename)] if inp.filename else list(self.files)
        raw_signals = self._static_scanner(targets, ui_language="en")
        self.observed_static_signals = list(raw_signals)
        filtered = [
            s for s in raw_signals if inp.include_low_severity or s.severity != "low"
        ]
        dtos = [
            StaticFindingDTO(
                file=s.file,
                line=s.line,
                severity=s.severity,
                category=s.category,
                rule_id=s.rule_id,
                message=s.message,
                suggestion=s.suggestion,
            )
            for s in filtered
        ]
        blocking = sum(1 for d in dtos if d.severity in self._blocking_severities)
        return StaticScanOutput(
            scanned_files=[t.filename for t in targets],
            total_signals=len(dtos),
            blocking_count=blocking,
            signals=dtos,
        )

    def _tool_search_kb(self, data: BaseModel) -> KnowledgeSearchOutput:
        inp = KnowledgeSearchInput.model_validate(data)
        if (
            not self.include_rag
            or self.index is None
            or self.embedder is None
            or not self.index.has_chunks()
        ):
            return KnowledgeSearchOutput(
                query=inp.query,
                scope=inp.scope,
                hit_count=0,
                passages=[],
            )

        scope_ids: set[int] | None = self.doc_ids
        if scope_ids is None:
            if inp.scope == "guidelines" and self.pdf_doc_ids:
                scope_ids = self.pdf_doc_ids
            elif inp.scope == "codebase" and self.code_doc_ids:
                scope_ids = self.code_doc_ids

        hits = self.index.search(
            inp.query,
            self.embedder,
            top_k=inp.top_k,
            min_score=self.min_score,
            doc_ids=scope_ids,
        )

        passages: list[RetrievedPassageDTO] = []
        for hit in hits:
            key = (hit.chunk.source, hit.chunk.page, hit.chunk.chunk_id)
            if key not in self._seen_hit_keys:
                self._seen_hit_keys.add(key)
                self.collected_hits.append(hit)
            source_idx = next(
                (
                    i + 1
                    for i, existing in enumerate(self.collected_hits)
                    if (existing.chunk.source, existing.chunk.page, existing.chunk.chunk_id) == key
                ),
                len(self.collected_hits),
            )
            kind: Literal["guideline", "codebase"] = (
                "codebase" if (hit.chunk.doc_id in self.code_doc_ids) else "guideline"
            )
            passages.append(
                RetrievedPassageDTO(
                    citation_label=f"[Source {source_idx}: {hit.chunk.source}, page {hit.chunk.page}]",
                    source=hit.chunk.source,
                    page=int(hit.chunk.page),
                    kind=kind,
                    score=round(float(hit.score), 4),
                    text=hit.chunk.text[:1200],
                )
            )

        return KnowledgeSearchOutput(
            query=inp.query,
            scope=inp.scope,
            hit_count=len(passages),
            passages=passages,
        )

    def _tool_verify_patch(self, data: BaseModel) -> VerifyPatchOutput:
        inp = VerifyPatchInput.model_validate(data)
        lang = (inp.language or "").strip().lower() or detect_language(inp.filename, inp.patched_code)
        from app.core.code_reviewer_agent import CodeFileInput

        signals = self._static_scanner(
            [CodeFileInput(filename=inp.filename, content=inp.patched_code, language=lang)],
            ui_language="en",
        )
        dtos = [
            StaticFindingDTO(
                file=s.file,
                line=s.line,
                severity=s.severity,
                category=s.category,
                rule_id=s.rule_id,
                message=s.message,
                suggestion=s.suggestion,
            )
            for s in signals
        ]
        blocking = [d for d in dtos if d.severity in self._blocking_severities]
        result = VerifyPatchOutput(
            filename=inp.filename,
            language=lang,
            passed=len(blocking) == 0,
            blocking_count=len(blocking),
            total_signals=len(dtos),
            remaining_issues=blocking,
        )
        self.verified_patches[inp.patched_code.strip()] = result
        return result

    # ---------- Public Registry API ----------

    def list_tools(self) -> list[RegisteredTool]:
        return list(self._tools.values())

    def tool_names(self) -> list[str]:
        return list(self._tools.keys())

    def anthropic_schemas(self) -> list[dict[str, Any]]:
        return [t.to_anthropic_tool() for t in self._tools.values()]

    def ollama_schemas(self) -> list[dict[str, Any]]:
        return [t.to_ollama_tool() for t in self._tools.values()]

    def execute(
        self,
        *,
        iteration: int,
        tool_call: ToolCallSpec,
    ) -> ToolExecutionRecord:
        """Validate inputs with Pydantic, invoke the tool function, and validate the output."""
        started = time.perf_counter()
        tool = self._tools.get(tool_call.name)
        if tool is None:
            return ToolExecutionRecord(
                iteration=iteration,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                ok=False,
                error=f"Unknown tool '{tool_call.name}'. Available tools: {', '.join(self.tool_names())}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        try:
            validated_input = tool.input_model.model_validate(tool_call.arguments or {})
        except ValidationError as exc:
            return ToolExecutionRecord(
                iteration=iteration,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=tool_call.arguments,
                ok=False,
                error=f"Input validation failed: {exc.errors(include_url=False)}",
                duration_ms=int((time.perf_counter() - started) * 1000),
            )

        try:
            raw_output = tool.handler(validated_input)
            validated_output = tool.output_model.model_validate(raw_output)
            return ToolExecutionRecord(
                iteration=iteration,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=validated_input.model_dump(),
                ok=True,
                output=validated_output.model_dump(),
                duration_ms=int((time.perf_counter() - started) * 1000),
            )
        except Exception as exc:
            return ToolExecutionRecord(
                iteration=iteration,
                tool_call_id=tool_call.id,
                tool_name=tool_call.name,
                arguments=validated_input.model_dump(),
                ok=False,
                error=str(exc),
                duration_ms=int((time.perf_counter() - started) * 1000),
            )


def list_static_tool_specs() -> list[dict[str, Any]]:
    """Return the static JSON schemas of all code-review tools (for FastAPI /api/agent/tools)."""
    dummy_registry = CodeReviewToolRegistry(
        files=[],
        static_scanner=lambda *_a, **_kw: [],
        blocking_severities={"critical", "high", "medium"},
    )
    return [tool.to_public_spec() for tool in dummy_registry.list_tools()]


def format_observation_json(record: ToolExecutionRecord) -> str:
    """Serialize a validated tool observation for returning back to the LLM."""
    payload = (
        {"ok": True, "tool": record.tool_name, "result": record.output}
        if record.ok
        else {"ok": False, "tool": record.tool_name, "error": record.error}
    )
    return json.dumps(payload, ensure_ascii=False)
