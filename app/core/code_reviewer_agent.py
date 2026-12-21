"""Claude-style multi-step Code Reviewer Agent integrated with the RAG vector store."""
from __future__ import annotations

import ast
import json
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field

from app.config import SETTINGS
from app.core.claude_client import AnthropicClient, AnthropicError
from app.core.code_loader import (
    detect_language,
    parse_unified_diff,
)
from app.core.llm import OllamaClient, OllamaError, validate_citations
from app.core.models import Hit
from app.core.qdrant_store import QdrantVectorStore
from app.core.retrieval import Embedder, VectorIndex
from app.core.review_tools import (
    CodeReviewToolRegistry,
    ReviewPlan,
    ToolChatResponse,
    ToolExecutionRecord,
    format_observation_json,
)


class ToolCallingUnsupportedError(RuntimeError):
    """Raised when the active LLM provider/model does not support native function calling."""

SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}
SEVERITY_PENALTY = {"critical": 25, "high": 15, "medium": 7, "low": 3, "info": 0}
VALID_SEVERITIES = set(SEVERITY_RANK.keys())
VERIFY_BLOCKING_SEVERITIES = {"critical", "high", "medium"}
VALID_CATEGORIES = {"bug", "security", "performance", "style", "architecture", "guideline", "maintainability"}
VALID_VERDICTS = {"approve", "comment", "request_changes"}


@dataclass(frozen=True)
class CodeFileInput:
    filename: str
    content: str
    language: str = ""


@dataclass(frozen=True)
class StaticSignal:
    file: str
    line: int
    severity: str
    category: str
    rule_id: str
    message: str
    suggestion: str


@dataclass(frozen=True)
class ReviewFinding:
    file: str
    line: int | None
    severity: str
    category: str
    title: str
    description: str
    suggestion: str
    source_citation: str = ""


@dataclass(frozen=True)
class AgentStep:
    step: str
    status: str  # "completed" | "skipped"
    summary: str
    duration_ms: int


@dataclass(frozen=True)
class PreparedReview:
    input_type: str  # "snippet" | "files" | "diff"
    code_language: str
    filenames: list[str]
    files: list[CodeFileInput]
    static_signals: list[StaticSignal]
    hits: list[Hit]
    guideline_hit_count: int
    codebase_hit_count: int
    system_prompt: str
    user_prompt: str
    trace: list[AgentStep]


@dataclass(frozen=True)
class CodeReviewResult:
    input_type: str
    code_language: str
    filenames: list[str]
    provider: str
    model_used: str
    verdict: str
    overall_score: int
    summary: str
    review_markdown: str
    patched_code: str
    findings: list[dict]
    hits: list[Hit]
    trace: list[dict]
    plan: dict | None = None
    tool_calls: list[dict] = field(default_factory=list)


# ---------- Deterministic Static & Security Pre-Scan ----------

REGEX_RULES: tuple[tuple[str, str, str, re.Pattern[str], str, str], ...] = (
    (
        "SEC001",
        "critical",
        "security",
        re.compile(
            r"""(?:api[_-]?key|secret[_-]?key|password|passwd|access[_-]?token|private[_-]?key)\s*[:=]\s*['"][A-Za-z0-9_\-/.+=]{8,}['"]""",
            re.IGNORECASE,
        ),
        "Hardcoded credential or API secret detected.",
        "Move secrets to environment variables or a secret manager instead of hardcoding them in source code.",
    ),
    (
        "SEC002",
        "critical",
        "security",
        re.compile(
            r"""(?:SELECT|INSERT|UPDATE|DELETE)\b[^\n;]{0,120}(?:\+\s*\w+|\{\w+\}|%s\s*%\s*\w+|\$\{[^}]+\})""",
            re.IGNORECASE,
        ),
        "Potential SQL injection via string concatenation or interpolation.",
        "Use parameterized queries / prepared statements instead of interpolating variables directly into SQL strings.",
    ),
    (
        "SEC003",
        "high",
        "security",
        re.compile(r"""\b(?:eval|exec)\s*\("""),
        "Dynamic code execution (`eval`/`exec`) can allow arbitrary code injection.",
        "Replace `eval`/`exec` with safe parsers (e.g., `json.loads`, `ast.literal_eval`) or explicit dispatch tables.",
    ),
    (
        "SEC004",
        "high",
        "security",
        re.compile(r"""shell\s*=\s*True"""),
        "Subprocess executed with `shell=True`, risking OS command injection.",
        "Pass an argument list (`['cmd', arg]`) with `shell=False`.",
    ),
    (
        "SEC005",
        "high",
        "security",
        re.compile(r"""verify\s*=\s*False|rejectUnauthorized\s*:\s*false""", re.IGNORECASE),
        "TLS certificate verification is disabled, enabling MITM attacks.",
        "Enable certificate verification (`verify=True` / `rejectUnauthorized: true`) and configure trusted CA bundles if needed.",
    ),
    (
        "SEC006",
        "high",
        "security",
        re.compile(r"""dangerouslySetInnerHTML|\.innerHTML\s*=|document\.write\s*\("""),
        "Unescaped HTML injection sink detected (XSS risk).",
        "Use safe text bindings or sanitize HTML with a vetted library (e.g., DOMPurify) before rendering.",
    ),
    (
        "SEC007",
        "medium",
        "security",
        re.compile(r"""hashlib\.(?:md5|sha1)\s*\(|crypto\.createHash\s*\(\s*['"](?:md5|sha1)['"]\s*\)""", re.IGNORECASE),
        "Weak cryptographic hash algorithm (MD5/SHA-1) detected.",
        "Use SHA-256+ for integrity checks or Argon2/bcrypt/scrypt for password hashing.",
    ),
    (
        "QUAL001",
        "low",
        "maintainability",
        re.compile(r"""\b(?:TODO|FIXME|HACK|XXX)\b"""),
        "Unresolved TODO/FIXME marker found in code.",
        "Resolve before merging or link to a tracked issue ticket.",
    ),
)


def _scan_python_ast(filename: str, content: str) -> list[StaticSignal]:
    signals: list[StaticSignal] = []
    try:
        tree = ast.parse(content)
    except SyntaxError as exc:
        signals.append(
            StaticSignal(
                file=filename,
                line=int(exc.lineno or 1),
                severity="critical",
                category="bug",
                rule_id="PY_SYNTAX",
                message=f"Python syntax error: {exc.msg}",
                suggestion="Fix the syntax error before running or deploying this module.",
            )
        )
        return signals

    for node in ast.walk(tree):
        # Mutable default arguments in def/async def
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for default in defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    signals.append(
                        StaticSignal(
                            file=filename,
                            line=node.lineno,
                            severity="medium",
                            category="bug",
                            rule_id="PY001",
                            message=f"Function `{node.name}` uses a mutable default argument.",
                            suggestion="Default to `None` and initialize the mutable container inside the function body.",
                        )
                    )
                    break

            # Long function check
            end_line = getattr(node, "end_lineno", None)
            if end_line and (end_line - node.lineno) > 85:
                signals.append(
                    StaticSignal(
                        file=filename,
                        line=node.lineno,
                        severity="low",
                        category="maintainability",
                        rule_id="PY002",
                        message=f"Function `{node.name}` spans {end_line - node.lineno} lines.",
                        suggestion="Extract cohesive helper functions to improve readability and testability.",
                    )
                )

        # Bare except
        elif isinstance(node, ast.ExceptHandler) and node.type is None:
            signals.append(
                StaticSignal(
                    file=filename,
                    line=node.lineno,
                    severity="medium",
                    category="bug",
                    rule_id="PY003",
                    message="Bare `except:` catches SystemExit and KeyboardInterrupt and hides unexpected bugs.",
                    suggestion="Catch specific exception types (e.g., `except ValueError as exc:`).",
                )
            )

        # Dangerous pickle.loads / yaml.load without SafeLoader
        elif isinstance(node, ast.Call):
            func_name = ""
            if isinstance(node.func, ast.Attribute) and isinstance(node.func.value, ast.Name):
                func_name = f"{node.func.value.id}.{node.func.attr}"
            if func_name in ("pickle.loads", "pickle.load"):
                signals.append(
                    StaticSignal(
                        file=filename,
                        line=node.lineno,
                        severity="high",
                        category="security",
                        rule_id="PY004",
                        message=f"Unsafe deserialization via `{func_name}` can execute arbitrary code.",
                        suggestion="Use safe serialization formats such as JSON or Pydantic schemas for untrusted data.",
                    )
                )
            elif func_name == "yaml.load":
                has_safe_loader = any(
                    kw.arg == "Loader"
                    and isinstance(kw.value, ast.Name)
                    and "Safe" in kw.value.id
                    for kw in node.keywords
                )
                if not has_safe_loader:
                    signals.append(
                        StaticSignal(
                            file=filename,
                            line=node.lineno,
                            severity="high",
                            category="security",
                            rule_id="PY005",
                            message="`yaml.load()` without `SafeLoader` allows arbitrary object instantiation.",
                            suggestion="Use `yaml.safe_load(...)` instead.",
                        )
                    )

    return signals


STATIC_RULE_KM: dict[str, tuple[str, str]] = {
    "SEC001": (
        "រកឃើញពាក្យសម្ងាត់ ឬ API key ដែលបានសរសេរផ្ទាល់ក្នុងកូដ (Hardcoded secret)។",
        "សូមផ្ទេរពាក្យសម្ងាត់ ឬ API key ទៅក្នុងអថេរបរិស្ថាន (environment variables) ឬ secret manager ជំនួសការសរសេរផ្ទាល់ក្នុងកូដ។",
    ),
    "SEC002": (
        "មានហានិភ័យ SQL Injection តាមរយៈការតភ្ជាប់អក្សរផ្ទាល់ចូលក្នុងសំណួរ SQL។",
        "សូមប្រើ parameterized queries ឬ prepared statements ជំនួសការបញ្ចូលអថេរផ្ទាល់ទៅក្នុងខ្សែអក្សរ SQL។",
    ),
    "SEC003": (
        "ការប្រើប្រាស់ `eval`/`exec` អាចបង្កហានិភ័យការចាក់បញ្ចូលកូដមិនសុវត្ថិភាព (code injection)។",
        "សូមជំនួស `eval`/`exec` ដោយឧបករណ៍វិភាគដែលមានសុវត្ថិភាពដូចជា `json.loads` ឬ `ast.literal_eval`។",
    ),
    "SEC004": (
        "ការដំណើរការ subprocess ដោយប្រើ `shell=True` មានហានិភ័យ OS command injection។",
        "សូមបញ្ជូនពាក្យបញ្ជាជាបញ្ជី (`['cmd', arg]`) ហើយប្រើ `shell=False`។",
    ),
    "SEC005": (
        "ការផ្ទៀងផ្ទាត់វិញ្ញាបនបត្រ TLS ត្រូវបានបិទ ដែលអាចបង្កហានិភ័យវាយប្រហារ MITM។",
        "សូមបើកការផ្ទៀងផ្ទាត់វិញ្ញាបនបត្រ (`verify=True` / `rejectUnauthorized: true`) ឡើងវិញ។",
    ),
    "SEC006": (
        "រកឃើញការបញ្ចូល HTML ដោយគ្មានការសម្អាត (ហានិភ័យ XSS)។",
        "សូមប្រើការបង្ហាញអត្ថបទធម្មតា ឬសម្អាត HTML ជាមួយបណ្ណាល័យសុវត្ថិភាព (ដូចជា DOMPurify) មុនពេលបង្ហាញ។",
    ),
    "SEC007": (
        "រកឃើញការប្រើក្បួនដោះស្រាយ hash ខ្សោយ (MD5/SHA-1)។",
        "សូមប្រើ SHA-256 ឡើងទៅសម្រាប់ផ្ទៀងផ្ទាត់ទិន្នន័យ ឬ Argon2/bcrypt/scrypt សម្រាប់ពាក្យសម្ងាត់។",
    ),
    "QUAL001": (
        "រកឃើញកំណត់ចំណាំ TODO/FIXME ដែលមិនទាន់បានដោះស្រាយនៅក្នុងកូដ។",
        "សូមដោះស្រាយបញ្ហាទាំងនេះមុនពេលបញ្ចូលកូដ ឬភ្ជាប់ទៅកាន់កំណត់ត្រាការងារ។",
    ),
    "PY_SYNTAX": (
        "មានកំហុសវេយ្យាករណ៍ Python (Syntax error) នៅក្នុងកូដ។",
        "សូមកែតម្រូវកំហុសវេយ្យាករណ៍ Python នេះជាមុនសិនមុនពេលដំណើរការ។",
    ),
    "PY001": (
        "អនុគមន៍ប្រើប្រាស់ប៉ារ៉ាម៉ែត្រលំនាំដើមដែលអាចផ្លាស់ប្តូរបាន (mutable default argument ដូចជា `[]` ឬ `{}`)។",
        "សូមកំណត់តម្លៃលំនាំដើមជា `None` ហើយបង្កើត list/dict ថ្មីនៅខាងក្នុងតួអនុគមន៍។",
    ),
    "PY002": (
        "អនុគមន៍មានប្រវែងវែងពេក ដែលពិបាកអាន និងថែទាំ។",
        "សូមបំបែកទៅជាអនុគមន៍តូចៗដែលមានតួនាទីច្បាស់លាស់ ដើម្បីងាយស្រួលអាន និងសាកល្បង។",
    ),
    "PY003": (
        "ការប្រើ `except:` ទទេចាប់យកកំហុសទាំងអស់ (រួមទាំង SystemExit/KeyboardInterrupt) និងលាក់បាំងកំហុសពិត។",
        "សូមចាប់យកប្រភេទកំហុសជាក់លាក់ (ឧ. `except ValueError as exc:`)។",
    ),
    "PY004": (
        "ការបម្លែងទិន្នន័យមិនសុវត្ថិភាពតាម `pickle.loads`/`pickle.load` អាចឱ្យគេដំណើរការកូដអាក្រក់បាន។",
        "សូមប្រើទម្រង់សុវត្ថិភាពដូចជា JSON ឬ Pydantic សម្រាប់ទិន្នន័យដែលមិនទុកចិត្ត។",
    ),
    "PY005": (
        "ការប្រើ `yaml.load()` ដោយគ្មាន `SafeLoader` មានហានិភ័យសុវត្ថិភាពខ្ពស់។",
        "សូមប្រើ `yaml.safe_load(...)` ជំនួសវិញ។",
    ),
}


def _localize_static_signal(sig: StaticSignal, ui_language: str) -> StaticSignal:
    if ui_language != "km":
        return sig
    localized = STATIC_RULE_KM.get(sig.rule_id)
    if not localized:
        return sig
    msg_km, sug_km = localized
    return StaticSignal(
        file=sig.file,
        line=sig.line,
        severity=sig.severity,
        category=sig.category,
        rule_id=sig.rule_id,
        message=msg_km,
        suggestion=sug_km,
    )


def run_static_analysis(files: list[CodeFileInput], ui_language: str = "en") -> list[StaticSignal]:
    """Run fast deterministic security, bug, and Python AST checks on submitted code."""
    signals: list[StaticSignal] = []
    seen: set[tuple[str, int, str]] = set()

    for item in files:
        lines = item.content.splitlines()
        for line_no, line in enumerate(lines, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            for rule_id, severity, category, pattern, message, suggestion in REGEX_RULES:
                if pattern.search(line):
                    key = (item.filename, line_no, rule_id)
                    if key not in seen:
                        seen.add(key)
                        signals.append(
                            _localize_static_signal(
                                StaticSignal(
                                    file=item.filename,
                                    line=line_no,
                                    severity=severity,
                                    category=category,
                                    rule_id=rule_id,
                                    message=message,
                                    suggestion=suggestion,
                                ),
                                ui_language,
                            )
                        )

        lang = item.language or detect_language(item.filename, item.content)
        if lang == "python":
            for sig in _scan_python_ast(item.filename, item.content):
                key = (sig.file, sig.line, sig.rule_id)
                if key not in seen:
                    seen.add(key)
                    signals.append(_localize_static_signal(sig, ui_language))

    signals.sort(key=lambda s: (SEVERITY_RANK.get(s.severity, 9), s.file, s.line))
    return signals[:30]


# ---------- Input Inspection & Symbol Extraction ----------

SYMBOL_RE = re.compile(
    r"\b(?:def|class|function|interface|type|func|fn|import|from)\s+([A-Za-z_][A-Za-z0-9_]*)"
)


def inspect_submission(
    *,
    code: str | None = None,
    filename: str | None = None,
    language: str | None = None,
    files: list[CodeFileInput] | None = None,
    diff: str | None = None,
) -> tuple[str, str, list[CodeFileInput]]:
    """Normalize code snippet, multi-file submission, or git diff into structured CodeFileInputs."""
    if diff and diff.strip():
        parsed = parse_unified_diff(diff)
        if parsed:
            diff_files: list[CodeFileInput] = []
            for pf in parsed:
                # Reconstruct reviewable added code + full diff hunk context
                added_text = "\n".join(line for _, line in pf.added_lines) or pf.raw_hunks
                diff_files.append(
                    CodeFileInput(
                        filename=pf.filename,
                        content=added_text,
                        language=pf.language,
                    )
                )
            primary_lang = diff_files[0].language if len(diff_files) == 1 else "multi"
            return "diff", primary_lang, diff_files
        return "diff", "diff", [CodeFileInput(filename="changes.diff", content=diff.strip(), language="diff")]

    if files:
        normalized: list[CodeFileInput] = []
        for idx, item in enumerate(files):
            fname = (item.filename or f"file_{idx + 1}.txt").strip()
            lang = (item.language or "").strip().lower() or detect_language(fname, item.content)
            normalized.append(CodeFileInput(filename=fname, content=item.content, language=lang))
        langs = {f.language for f in normalized if f.language}
        primary_lang = next(iter(langs)) if len(langs) == 1 else ("multi" if len(langs) > 1 else "text")
        return "files", primary_lang, normalized

    raw_code = (code or "").strip()
    if not raw_code:
        raise ValueError("Please provide `code`, `files`, or `diff` to review.")

    # Auto-detect unified diff pasted into `code`
    if raw_code.startswith("diff --git ") or ("\n@@ " in raw_code and "\n+++" in raw_code):
        return inspect_submission(diff=raw_code)

    fname = (filename or "snippet").strip()
    detected = (language or "").strip().lower() or detect_language(fname, raw_code)
    if fname == "snippet":
        ext_map = {
            "python": ".py",
            "javascript": ".js",
            "typescript": ".ts",
            "tsx": ".tsx",
            "jsx": ".jsx",
            "go": ".go",
            "rust": ".rs",
            "java": ".java",
            "sql": ".sql",
        }
        fname = f"snippet{ext_map.get(detected, '.txt')}"

    return "snippet", detected, [CodeFileInput(filename=fname, content=raw_code, language=detected)]


def _build_rag_queries(
    files: list[CodeFileInput],
    code_language: str,
    focus: list[str],
    instructions: str,
    static_signals: list[StaticSignal],
) -> list[str]:
    queries: list[str] = []
    symbols: list[str] = []
    for f in files[:4]:
        found = SYMBOL_RE.findall(f.content)
        symbols.extend(found[:8])

    focus_str = " ".join(focus) if focus else "security bugs architecture coding standards"
    if instructions.strip():
        queries.append(f"{instructions.strip()} {code_language} {focus_str}".strip())

    symbol_str = " ".join(dict.fromkeys(symbols))[:180]
    filenames_str = " ".join(f.filename for f in files[:4])
    queries.append(f"{code_language} {filenames_str} {symbol_str} {focus_str}".strip())

    if static_signals:
        categories = " ".join(sorted({s.category for s in static_signals}))
        top_msgs = " ".join(s.message for s in static_signals[:3])
        queries.append(f"{code_language} {categories} guideline: {top_msgs}"[:260])

    # Keep unique non-empty queries (max 3 for speed)
    unique: list[str] = []
    for q in queries:
        norm = " ".join(q.split())
        if norm and norm not in unique:
            unique.append(norm)
    return unique[:3]


# ---------- Claude-Style Prompts & Output Parsing ----------

CLAUDE_REVIEW_SYSTEM_PROMPT = """You are an expert Principal Software Engineer & Security Reviewer (Claude-style AI Code Reviewer).

Review philosophy:
1. Prioritize real impact: catch correctness bugs, edge cases, race conditions, security vulnerabilities, data loss risks, and performance bottlenecks before minor style nits.
2. Be specific and actionable: cite exact file names and line numbers, explain *why* an issue matters, and provide a concrete fix.
3. Ground your review in the supplied RAG CONTEXT (project coding guidelines, PDFs, security policies, and indexed codebase files) whenever relevant:
   - Cite supplied passages using their exact bracketed label, e.g. [Source 1: coding_guide.pdf, page 3].
   - Never fabricate or guess citations that are not in RAG CONTEXT.
4. Confirm or refute the STATIC ANALYSIS SIGNALS provided — do not blindly repeat false positives, and do not miss real vulnerabilities they surfaced.
5. Be constructive, clear, and concise (keep prose tight and under ~450 words so reviews stay crisp and fast) — acknowledge what the code does well alongside what must change.
6. Match the requested output language strictly:
   - If output_language is `km` (Khmer), write explanations and summaries in clear, natural Khmer (keep code identifiers, file paths, and code blocks in their original syntax).
   - If output_language is `en` (English), write in clear English.

Required response format:
1. A clean, concise Markdown code review containing ONLY essential sections:
   - **Issues Found**: Bullet list of the real bugs, security risks, or guideline violations (with line numbers and RAG citation `[Source N: ...]` only if applicable). Skip unnecessary filler or praise.
   - **Fixed Code**: ALWAYS end with the complete, ready-to-run fixed version of the code in a fenced code block (e.g. ```python ... ```).
2. At the very end of your response, include ONE fenced ```json block with this exact schema:
```json
{
  "verdict": "approve | comment | request_changes",
  "overall_score": 85,
  "summary": "1-2 concise sentences summarizing the main issues.",
  "findings": [
    {
      "file": "filename.py",
      "line": 12,
      "severity": "critical | high | medium | low | info",
      "category": "bug | security | performance | style | architecture | guideline | maintainability",
      "title": "Short issue title",
      "description": "Why this is an issue.",
      "suggestion": "Concrete fix.",
      "source_citation": ""
    }
  ],
  "patched_code": "Complete fixed code here (required whenever any issue is found)"
}
```"""


CLAUDE_REVIEW_SYSTEM_PROMPT_KM = """អ្នកគឺជាវិស្វករសូហ្វវែរជាន់ខ្ពស់ និងអ្នកជំនាញត្រួតពិនិត្យកូដ (AI Code Reviewer)។

ច្បាប់ភាសាដាច់ខាត (MUST FOLLOW)៖
1. រាល់ការពន្យល់ មតិយោបល់ ចំណងជើង សេចក្តីសង្ខេប និងការណែនាំទាំងអស់ **ត្រូវតែសរសេរជាភាសាខ្មែរ (Khmer) ១០០%**។ ហាមសរសេរប្រយោគពន្យល់ជាភាសាអង់គ្លេសដាច់ខាត។
2. **កូដកម្មវិធីទាំងអស់ត្រូវរក្សាទុកជាភាសាអង់គ្លេសដដែល** (ឈ្មោះអថេរ ឈ្មោះអនុគមន៍ ឈ្មោះឯកសារ និងកូដនៅក្នុង ```code block```)។ ហាមណែនាំឱ្យប្តូរឈ្មោះអថេរ ឬកូដទៅជាភាសាខ្មែរ។
3. រាល់មតិយោបល់ (comments) ទាំងខាងក្រៅ និង comment ក្នុងកូដ (ដូចជា `# ...` ឬ `// ...`) **ត្រូវសរសេរជាភាសាខ្មែរទាំងអស់** — មានតែកូដកម្មវិធីប៉ុណ្ណោះដែលសរសេរជាភាសាអង់គ្លេស។

គោលការណ៍ត្រួតពិនិត្យ៖
- រកកំហុសពិតប្រាកដក្នុងកូដ៖ IndexError, TypeError, ការផ្ទៀងផ្ទាត់ទិន្នន័យ (validation), ហានិភ័យសុវត្ថិភាព (SQL injection, hardcoded secret) និងបញ្ហាល្បឿន។
- បញ្ជាក់លេខបន្ទាត់ឱ្យច្បាស់ ពន្យល់មូលហេតុជាភាសាខ្មែរ និងប្រាប់វិធីកែជាភាសាខ្មែរ។
- ប្រើប្រភព RAG `[Source N: ...]` តែពេលមានប្រភព RAG ពិតប្រាកដប៉ុណ្ណោះ ហាមប្រឌិតប្រភពយោង។

ទម្រង់ចម្លើយដែលតម្រូវ៖
1. **បញ្ហាដែលបានរកឃើញ**៖ បញ្ជីចំណុចបញ្ហាជាក់ស្តែងជាភាសាខ្មែរ (បញ្ជាក់លេខបន្ទាត់ មូលហេតុ និងវិធីកែ)។
2. **កូដដែលបានកែតម្រូវ**៖ បង្ហាញកូដពេញលេញដែលបានកែតម្រូវរួចរាល់ (សរសេរកូដជាភាសាអង់គ្លេស) នៅក្នុង fenced code block (ឧ. ```python ... ```)។
3. នៅចុងបញ្ចប់បំផុត សូមបន្ថែម ```json block មួយ (រក្សាឈ្មោះ key និងតម្លៃ verdict/severity/category ជាភាសាអង់គ្លេស ប៉ុន្តែសរសេរ summary, title, description, suggestion ជាភាសាខ្មែរពិតប្រាកដ ហាមចម្លងអក្សរគំរូ)៖
```json
{
  "verdict": "request_changes",
  "overall_score": 55,
  "summary": "<សរសេរសេចក្តីសង្ខេបបញ្ហាជាភាសាខ្មែរ>",
  "findings": [
    {
      "file": "app.py",
      "line": 7,
      "severity": "high",
      "category": "bug",
      "title": "<ចំណងជើងបញ្ហាពិតប្រាកដជាភាសាខ្មែរ>",
      "description": "<ពន្យល់មូលហេតុបញ្ហាពិតប្រាកដជាភាសាខ្មែរ>",
      "suggestion": "<វិធីកែតម្រូវជាក់ស្តែងជាភាសាខ្មែរ>",
      "source_citation": ""
    }
  ],
  "patched_code": "<កូដពេញលេញដែលបានកែតម្រូវជាភាសាអង់គ្លេស>"
}
```"""


def _format_code_block(
    files: list[CodeFileInput],
    raw_diff: str | None = None,
    ui_language: str = "en",
) -> str:
    if raw_diff and raw_diff.strip():
        heading = "### កូដ DIFF ដែលត្រូវត្រួតពិនិត្យ" if ui_language == "km" else "### GIT DIFF UNDER REVIEW"
        return f"{heading}\n```diff\n{raw_diff.strip()[:24000]}\n```"
    sections: list[str] = []
    for item in files:
        lines = item.content.splitlines()
        numbered = "\n".join(f"{idx:>4}: {line}" for idx, line in enumerate(lines[:600], start=1))
        if len(lines) > 600:
            numbered += f"\n... ({len(lines) - 600} more lines truncated)"
        header = (
            f"### ឯកសារ៖ {item.filename} ({item.language})"
            if ui_language == "km"
            else f"### FILE: {item.filename} (language: {item.language})"
        )
        sections.append(f"{header}\n```{item.language}\n{numbered}\n```")
    return "\n\n".join(sections)


def _format_static_signals(signals: list[StaticSignal], ui_language: str = "en") -> str:
    if not signals:
        return (
            "មិនមានការព្រមានស្វ័យប្រវត្តិទេ។"
            if ui_language == "km"
            else "No automated static/security warnings triggered."
        )
    if ui_language == "km":
        lines = [
            f"- [{s.severity.upper()} | {s.rule_id}] {s.file} បន្ទាត់ {s.line} — {s.message} (ការណែនាំ៖ {s.suggestion})"
            for s in signals
        ]
        return "\n".join(lines)
    lines = [
        f"- [{s.severity.upper()} | {s.rule_id} | {s.category}] {s.file}:{s.line} — {s.message} (Hint: {s.suggestion})"
        for s in signals
    ]
    return "\n".join(lines)


def _format_rag_context(
    hits: list[Hit],
    code_doc_ids: set[int],
    ui_language: str = "en",
) -> str:
    if not hits:
        return (
            "មិនមានឯកសារគោលការណ៍ ឬកូដពាក់ព័ន្ធក្នុង RAG ទេ។"
            if ui_language == "km"
            else "No project guidelines or codebase passages matched in the RAG store."
        )
    blocks: list[str] = []
    for idx, hit in enumerate(hits, start=1):
        kind = "Codebase Context" if (hit.chunk.doc_id in code_doc_ids) else "Document / Guideline"
        unit = "line" if (hit.chunk.doc_id in code_doc_ids) else "page"
        blocks.append(
            f"[Source {idx}: {hit.chunk.source}, page {hit.chunk.page}] ({kind}, starts at {unit} {hit.chunk.page}, score={hit.score:.2f})\n"
            f"{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def build_review_prompts(
    *,
    files: list[CodeFileInput],
    raw_diff: str | None,
    static_signals: list[StaticSignal],
    hits: list[Hit],
    code_doc_ids: set[int],
    focus: list[str],
    strictness: str,
    instructions: str,
    ui_language: str,
) -> tuple[str, str]:
    focus_label = ", ".join(focus) if focus else "bugs, security, performance, architecture, guidelines"

    if ui_language == "km":
        extra_instructions = instructions.strip() or "សូមត្រួតពិនិត្យកូដឱ្យបានលម្អិត និងពន្យល់ជាភាសាខ្មែរទាំងស្រុង (រក្សាទុកកូដជាភាសាអង់គ្លេស)។"
        user_prompt = (
            f"ការកំណត់ការត្រួតពិនិត្យ៖\n"
            f"- ផ្នែកដែលផ្តោតលើ៖ {focus_label}\n"
            f"- ភាសាចម្លើយ៖ ភាសាខ្មែរ ១០០% (កូដតែប៉ុណ្ណោះដែលសរសេរជាភាសាអង់គ្លេស)\n"
            f"- ការណែនាំបន្ថែម៖ {extra_instructions}\n\n"
            f"ប្រភព RAG៖\n"
            f"{_format_rag_context(hits, code_doc_ids, ui_language='km')}\n\n"
            f"សញ្ញាវិភាគស្វ័យប្រវត្តិ៖\n"
            f"{_format_static_signals(static_signals, ui_language='km')}\n\n"
            f"កូដដែលត្រូវត្រួតពិនិត្យ៖\n"
            f"{_format_code_block(files, raw_diff=raw_diff, ui_language='km')}\n\n"
            f"សូមចាប់ផ្តើមឆ្លើយជាភាសាខ្មែរឥឡូវនេះ (រាល់ការពន្យល់ និងមតិយោបល់ជាភាសាខ្មែរ កូដជាភាសាអង់គ្លេស)៖\n"
        )
        return CLAUDE_REVIEW_SYSTEM_PROMPT_KM, user_prompt

    extra_instructions = instructions.strip() or "Perform a thorough, senior-level code review."
    user_prompt = (
        f"REVIEW CONFIGURATION:\n"
        f"- Focus areas: {focus_label}\n"
        f"- Strictness: {strictness}\n"
        f"- Output language: English (`{ui_language}`)\n"
        f"- Additional instructions: {extra_instructions}\n\n"
        f"RAG CONTEXT (Uploaded guidelines, PDFs, and indexed codebase files):\n"
        f"{_format_rag_context(hits, code_doc_ids)}\n\n"
        f"STATIC ANALYSIS SIGNALS (Pre-scan findings to verify & expand upon):\n"
        f"{_format_static_signals(static_signals)}\n\n"
        f"CODE TO REVIEW:\n"
        f"{_format_code_block(files, raw_diff=raw_diff)}\n"
    )
    return CLAUDE_REVIEW_SYSTEM_PROMPT, user_prompt


# ---------- Plan-Act-Observe Tool-Calling Agent Prompts & Planner ----------

TOOL_AGENT_SYSTEM_PROMPT = (
    CLAUDE_REVIEW_SYSTEM_PROMPT
    + """

AGENTIC PLAN-ACT-OBSERVE WORKFLOW (FUNCTION CALLING):
You have access to deterministic code-review tools via native function calling:
- `inspect_code_structure`: inspect symbols, imports, line count, and Python syntax validity.
- `run_static_security_scan`: run deterministic AST & security/quality rules on submitted code.
- `search_knowledge_base`: search uploaded PDF coding guidelines and indexed codebase files (returns `[Source N: ...]`).
- `get_code_lines`: inspect exact numbered lines in a file when verifying line numbers.
- `verify_patched_code`: validate your proposed fixed code with AST & security checks before finishing.

Execution rules (ReAct: Thought -> Action -> Observation):
1. Before calling any tool, write a brief explicit `Thought: <1-2 sentences>` explaining what you know so far and why you are calling the next tool(s).
2. Follow Plan -> Thought -> Act -> Observe: call `run_static_security_scan` (and `search_knowledge_base` if project guidelines/codebase exist) to gather verified evidence before drafting your review.
3. Before giving your final answer, call `verify_patched_code` on your proposed fix whenever you write fixed code; if it fails, reflect on the error, fix it, and re-verify.
4. Do NOT repeat an identical tool call with the same arguments.
5. Once your observations are complete and your fix is verified, stop calling tools and output ONLY the final Markdown review + trailing ```json block."""
)

TOOL_AGENT_SYSTEM_PROMPT_KM = (
    CLAUDE_REVIEW_SYSTEM_PROMPT_KM
    + """

ដំណើរការ Agent តាមបែប ReAct (Plan -> Thought -> Act -> Observe)៖
- មុនពេលហៅឧបករណ៍នីមួយៗ សូមសរសេរ `Thought:` ខ្លី ១-២ ប្រយោគពន្យល់មូលហេតុនៃការហៅឧបករណ៍បន្ទាប់។
- សូមប្រើឧបករណ៍ `run_static_security_scan`, `search_knowledge_base`, `inspect_code_structure`, `get_code_lines`, និង `verify_patched_code` ដើម្បីប្រមូលភស្តុតាងពិតប្រាកដ និងផ្ទៀងផ្ទាត់កូដដែលបានកែតម្រូវ មុនពេលផ្តល់របាយការណ៍ចុងក្រោយ។
- ហាមហៅឧបករណ៍ដដែលៗដោយប្រើប៉ារ៉ាម៉ែត្រដូចគ្នា។ ពេលផ្ទៀងផ្ទាត់រួចរាល់ សូមបញ្ឈប់ការហៅឧបករណ៍ ហើយឆ្លើយរបាយការណ៍ចុងក្រោយជាភាសាខ្មែរ (កូដជាភាសាអង់គ្លេស) រួមជាមួយ ```json block។"""
)


LEADING_THOUGHT_RE = re.compile(r"^\s*(?:Thought|Reasoning)\s*:\s*(.+?)(?:\n\s*\n|\n(?=#|\*\*|```)|$)", re.IGNORECASE | re.DOTALL)


def _format_thought_summary(raw_text: str, called_names: str, iteration: int) -> str:
    cleaned = " ".join((raw_text or "").split()).strip()
    if cleaned:
        if not cleaned.lower().startswith("thought:"):
            cleaned = f"Thought: {cleaned}"
        return cleaned[:320]
    return f"Thought: Iteration {iteration} — invoking [{called_names}] to gather verified evidence."


def _split_leading_thought(final_text: str) -> tuple[str, str]:
    """If final answer starts with an explicit `Thought: ...` block, extract it for the trace."""
    text = (final_text or "").strip()
    match = LEADING_THOUGHT_RE.match(text)
    if not match:
        return "", text
    thought = " ".join(match.group(1).split()).strip()[:320]
    remainder = text[match.end() :].strip()
    if not remainder:
        return "", text
    return f"Thought: {thought}", remainder


def build_review_plan(
    *,
    files: list[CodeFileInput],
    code_language: str,
    focus: list[str],
    available_tools: list[str],
    include_static_analysis: bool,
    include_rag: bool,
    has_rag_chunks: bool,
    max_iterations: int,
    max_tool_calls: int,
) -> ReviewPlan:
    focus_list = focus or ["bugs", "security", "performance", "guidelines"]
    filenames = [f.filename for f in files]
    planned_steps = [
        "Plan review scope, language, and target files",
        "Inspect code structure and symbols",
    ]
    if include_static_analysis:
        planned_steps.append("Act/Observe: run deterministic AST & security static scan")
    if include_rag and has_rag_chunks:
        planned_steps.append("Act/Observe: search RAG knowledge base for guidelines and codebase context")
    planned_steps.extend(
        [
            "Act/Observe: draft fixed code and verify via verify_patched_code",
            "Verify findings, validate citations, and generate final report",
        ]
    )
    goal = (
        f"Review {len(filenames)} file(s) ({', '.join(filenames[:3])}) "
        f"focusing on {', '.join(focus_list)} and produce verified findings and fixed code."
    )
    return ReviewPlan(
        goal=goal,
        filenames=filenames,
        code_language=code_language,
        focus_areas=focus_list,
        planned_steps=planned_steps,
        available_tools=available_tools,
        max_iterations=max_iterations,
        max_tool_calls=max_tool_calls,
    )


def _build_tool_agent_prompts(
    *,
    plan: ReviewPlan,
    files: list[CodeFileInput],
    raw_diff: str | None,
    strictness: str,
    instructions: str,
    ui_language: str,
) -> tuple[str, str]:
    sys_prompt = TOOL_AGENT_SYSTEM_PROMPT_KM if ui_language == "km" else TOOL_AGENT_SYSTEM_PROMPT
    focus_label = ", ".join(plan.focus_areas)
    plan_steps_text = "\n".join(f"  {i}. {step}" for i, step in enumerate(plan.planned_steps, start=1))
    extra = instructions.strip() or (
        "សូមត្រួតពិនិត្យកូដឱ្យបានលម្អិតជាភាសាខ្មែរ (កូដជាភាសាអង់គ្លេស)។"
        if ui_language == "km"
        else "Perform a thorough, senior-level code review using the available tools."
    )
    user_prompt = (
        f"REVIEW PLAN:\n"
        f"- Goal: {plan.goal}\n"
        f"- Focus areas: {focus_label}\n"
        f"- Strictness: {strictness}\n"
        f"- Output language: {'Khmer (ភាសាខ្មែរ)' if ui_language == 'km' else 'English'} (`{ui_language}`)\n"
        f"- Planned steps:\n{plan_steps_text}\n"
        f"- Budget: max {plan.max_iterations} iterations, max {plan.max_tool_calls} tool calls\n"
        f"- Additional instructions: {extra}\n\n"
        f"CODE TO REVIEW:\n"
        f"{_format_code_block(files, raw_diff=raw_diff, ui_language=ui_language)}\n"
    )
    return sys_prompt, user_prompt


JSON_FENCE_RE = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", re.DOTALL)
UNCLOSED_CODE_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\n([\s\S]+)$")

PLACEHOLDER_PATCH_SNIPPETS = (
    "complete fixed code here",
    "fixed code here",
    "<កូដពេញលេញ",
    "your fixed code",
)


def _is_placeholder_patch(value: str) -> bool:
    cleaned = (value or "").strip()
    if not cleaned:
        return True
    lower = cleaned.lower()
    if any(p in lower for p in PLACEHOLDER_PATCH_SNIPPETS) and len(cleaned) < 160:
        return True
    if cleaned in ("...", "N/A", "none", "null"):
        return True
    return False


def _extract_code_block(markdown_body: str) -> str:
    """Extract the last non-JSON fenced code block, including an unclosed trailing code block."""
    body = (markdown_body or "").strip()
    if not body:
        return ""
    # Strip trailing ```json block if present before scanning code blocks
    json_idx = body.lower().rfind("```json")
    scan_text = body[:json_idx].strip() if json_idx != -1 else body

    code_blocks = [
        m.group(2).strip()
        for m in CODE_FENCE_RE.finditer(scan_text)
        if (m.group(1) or "").lower() != "json" and m.group(2).strip()
    ]
    if code_blocks:
        return code_blocks[-1]

    # Handle truncated/unclosed trailing code fence (e.g., smaller models hitting token limit)
    unclosed = UNCLOSED_CODE_FENCE_RE.search(scan_text)
    if unclosed and (unclosed.group(1) or "").lower() != "json":
        candidate = unclosed.group(2).strip()
        if candidate and not _is_placeholder_patch(candidate):
            return candidate
    return ""


def _normalize_finding(raw: dict, default_file: str) -> dict | None:
    if not isinstance(raw, dict):
        return None
    title = str(raw.get("title") or raw.get("message") or "").strip()
    description = str(raw.get("description") or title).strip()
    if not title and not description:
        return None
    sev = str(raw.get("severity") or "medium").strip().lower()
    if sev not in VALID_SEVERITIES:
        sev = "medium"
    cat = str(raw.get("category") or "bug").strip().lower()
    if cat not in VALID_CATEGORIES:
        cat = "bug"
    line_raw = raw.get("line")
    try:
        line_val = int(line_raw) if line_raw is not None and str(line_raw).strip() else None
    except (TypeError, ValueError):
        line_val = None
    return {
        "file": str(raw.get("file") or default_file).strip() or default_file,
        "line": line_val,
        "severity": sev,
        "category": cat,
        "title": title or description[:80],
        "description": description,
        "suggestion": str(raw.get("suggestion") or "").strip(),
        "source_citation": str(raw.get("source_citation") or "").strip(),
    }


def _compute_fallback_score(findings: list[dict]) -> tuple[int, str]:
    penalty = sum(SEVERITY_PENALTY.get(f.get("severity", "low"), 3) for f in findings)
    score = max(10, min(100, 100 - penalty))
    severities = {f.get("severity") for f in findings}
    if "critical" in severities or "high" in severities:
        verdict = "request_changes"
    elif "medium" in severities:
        verdict = "comment"
    else:
        verdict = "approve"
    return score, verdict


def parse_review_output(
    raw_output: str,
    *,
    hits: list[Hit],
    static_signals: list[StaticSignal],
    default_file: str,
) -> tuple[str, int, str, str, str, list[dict]]:
    """
    Parse model output into (verdict, overall_score, summary, review_markdown, patched_code, findings).
    Gracefully handles models that omit the trailing JSON block by merging static signals and
    extracting clean markdown + code patch blocks.
    """
    text = (raw_output or "").strip()
    if hits:
        text = validate_citations(text, hits, strict=False)

    parsed_json: dict | None = None
    markdown_body = text

    matches = list(JSON_FENCE_RE.finditer(text))
    if matches:
        last_match = matches[-1]
        try:
            candidate = json.loads(last_match.group(1))
            if isinstance(candidate, dict):
                parsed_json = candidate
                markdown_body = (text[: last_match.start()] + text[last_match.end() :]).strip()
        except json.JSONDecodeError:
            parsed_json = None

    findings: list[dict] = []
    if parsed_json and isinstance(parsed_json.get("findings"), list):
        for item in parsed_json["findings"]:
            norm = _normalize_finding(item, default_file)
            if norm:
                if hits and norm["source_citation"]:
                    norm["source_citation"] = validate_citations(norm["source_citation"], hits, strict=False)
                findings.append(norm)

    # Ensure critical/high deterministic static signals are never silently lost
    existing_keys = {(f["file"], f["line"], f["category"]) for f in findings}
    for sig in static_signals:
        if sig.severity in ("critical", "high") or not findings:
            key = (sig.file, sig.line, sig.category)
            if key not in existing_keys:
                existing_keys.add(key)
                findings.append(
                    {
                        "file": sig.file,
                        "line": sig.line,
                        "severity": sig.severity,
                        "category": sig.category,
                        "title": f"[{sig.rule_id}] {sig.message}",
                        "description": sig.message,
                        "suggestion": sig.suggestion,
                        "source_citation": "",
                    }
                )

    findings.sort(key=lambda f: (SEVERITY_RANK.get(f["severity"], 9), f["file"], f["line"] or 0))

    fallback_score, fallback_verdict = _compute_fallback_score(findings)

    verdict = str((parsed_json or {}).get("verdict", "")).strip().lower()
    if verdict not in VALID_VERDICTS:
        verdict = fallback_verdict

    raw_score = (parsed_json or {}).get("overall_score")
    try:
        overall_score = max(0, min(100, int(raw_score))) if raw_score is not None else fallback_score
    except (TypeError, ValueError):
        overall_score = fallback_score

    summary = str((parsed_json or {}).get("summary") or "").strip()
    if not summary:
        first_para = next((p.strip() for p in markdown_body.split("\n\n") if p.strip() and not p.strip().startswith("#")), "")
        summary = first_para[:400] or f"Completed code review with {len(findings)} finding(s)."

    raw_patch = str((parsed_json or {}).get("patched_code") or "").strip()
    patched_code = "" if _is_placeholder_patch(raw_patch) else raw_patch
    if not patched_code:
        patched_code = _extract_code_block(markdown_body)

    if not markdown_body:
        markdown_body = summary

    return verdict, overall_score, summary, markdown_body, patched_code, findings


# ---------- Agent Orchestrator ----------

class CodeReviewerAgent:
    """
    Multi-step Claude-style RAG Code Reviewer Agent with an iterative self-verification loop:
      1. Inspect code / multi-file / git diff & extract symbols
      2. Run deterministic static & security pre-scan (AST + pattern rules)
      3. Retrieve relevant PDF guidelines + cross-file codebase context from RAG
      4. Generate deep review via Ollama or Anthropic Claude (sync or SSE streaming)
      5. Validate citations & synthesize structured findings, score, verdict, and patch
      6. Self-Verify & Refine Loop: re-run AST/security static checks on `patched_code`,
         and iteratively feed remaining errors back to the LLM until clean (or max rounds)
    """

    def __init__(
        self,
        ollama: OllamaClient,
        anthropic: AnthropicClient,
        default_ollama_model: str = SETTINGS.default_llm,
        default_claude_model: str = SETTINGS.claude_default_model,
    ):
        self.ollama = ollama
        self.anthropic = anthropic
        self.default_ollama_model = default_ollama_model
        self.default_claude_model = default_claude_model

    def resolve_provider(
        self,
        provider: str = "auto",
        model: str | None = None,
    ) -> tuple[str, str]:
        """Resolve ('ollama' | 'anthropic', model_name) cleanly."""
        chosen_provider = (provider or "auto").strip().lower()
        requested_model = (model or "").strip()

        if chosen_provider == "anthropic":
            return "anthropic", requested_model or self.default_claude_model

        if chosen_provider == "ollama":
            return "ollama", requested_model or self.default_ollama_model

        # auto mode: if explicit claude-* model requested or ANTHROPIC_API_KEY is configured with no ollama model override
        if requested_model.lower().startswith("claude"):
            return "anthropic", requested_model
        if not requested_model and self.anthropic.is_configured():
            return "anthropic", self.default_claude_model
        return "ollama", requested_model or self.default_ollama_model

    def prepare(
        self,
        *,
        code: str | None = None,
        filename: str | None = None,
        code_language: str | None = None,
        files: list[CodeFileInput] | None = None,
        diff: str | None = None,
        focus: list[str] | None = None,
        strictness: str = "balanced",
        instructions: str = "",
        ui_language: str = "en",
        include_rag: bool = True,
        include_static_analysis: bool = True,
        index: VectorIndex | QdrantVectorStore | None = None,
        embedder: Embedder | None = None,
        top_k: int = 5,
        min_score: float = 0.55,
        doc_ids: set[int] | None = None,
        pdf_doc_ids: set[int] | None = None,
        code_doc_ids: set[int] | None = None,
    ) -> PreparedReview:
        trace: list[AgentStep] = []
        focus_list = [f.strip() for f in (focus or []) if f.strip()]

        # Step 1: Inspect input
        t0 = time.perf_counter()
        input_type, detected_lang, normalized_files = inspect_submission(
            code=code,
            filename=filename,
            language=code_language,
            files=files,
            diff=diff,
        )
        total_lines = sum(len(f.content.splitlines()) for f in normalized_files)
        trace.append(
            AgentStep(
                step="inspect",
                status="completed",
                summary=f"Parsed {len(normalized_files)} file(s) ({total_lines} lines, language={detected_lang}, input={input_type}).",
                duration_ms=int((time.perf_counter() - t0) * 1000),
            )
        )

        # Step 2: Static analysis
        t1 = time.perf_counter()
        if include_static_analysis:
            static_signals = run_static_analysis(normalized_files, ui_language=ui_language)
            trace.append(
                AgentStep(
                    step="static_scan",
                    status="completed",
                    summary=f"Static & security pre-scan detected {len(static_signals)} signal(s).",
                    duration_ms=int((time.perf_counter() - t1) * 1000),
                )
            )
        else:
            static_signals = []
            trace.append(
                AgentStep(
                    step="static_scan",
                    status="skipped",
                    summary="Static analysis skipped by request.",
                    duration_ms=0,
                )
            )

        # Step 3: Dual RAG Retrieval (Guidelines PDFs + Indexed Codebase Files)
        t2 = time.perf_counter()
        hits: list[Hit] = []
        guideline_count = 0
        codebase_count = 0
        code_ids_set = code_doc_ids or set()
        pdf_ids_set = pdf_doc_ids or set()

        if include_rag and index is not None and embedder is not None and index.has_chunks():
            queries = _build_rag_queries(
                files=normalized_files,
                code_language=detected_lang,
                focus=focus_list,
                instructions=instructions,
                static_signals=static_signals,
            )
            seen_keys: set[tuple[str, int, int]] = set()
            collected: list[Hit] = []

            def _collect_from(scope: set[int] | None, limit: int):
                for q in queries:
                    found = index.search(q, embedder, top_k=limit, min_score=min_score, doc_ids=scope)
                    for h in found:
                        k = (h.chunk.source, h.chunk.page, h.chunk.chunk_id)
                        if k not in seen_keys:
                            seen_keys.add(k)
                            collected.append(h)

            if doc_ids is not None:
                _collect_from(doc_ids, top_k)
            elif pdf_ids_set and code_ids_set:
                # Balanced dual retrieval: pull both guidelines/PDFs and cross-file codebase context
                half_k = max(2, (top_k + 1) // 2)
                _collect_from(pdf_ids_set, half_k)
                _collect_from(code_ids_set, half_k)
            else:
                _collect_from(None, top_k)

            collected.sort(key=lambda h: h.score, reverse=True)
            hits = collected[:top_k]
            codebase_count = sum(1 for h in hits if h.chunk.doc_id in code_ids_set)
            guideline_count = len(hits) - codebase_count

            trace.append(
                AgentStep(
                    step="rag_retrieval",
                    status="completed",
                    summary=(
                        f"Retrieved {len(hits)} RAG passage(s) "
                        f"({guideline_count} guideline/doc, {codebase_count} codebase context)."
                    ),
                    duration_ms=int((time.perf_counter() - t2) * 1000),
                )
            )
        else:
            reason = "No indexed RAG documents available." if include_rag else "RAG retrieval disabled by request."
            trace.append(
                AgentStep(
                    step="rag_retrieval",
                    status="skipped",
                    summary=reason,
                    duration_ms=int((time.perf_counter() - t2) * 1000),
                )
            )

        # Step 4: Prompt assembly
        system_prompt, user_prompt = build_review_prompts(
            files=normalized_files,
            raw_diff=diff if input_type == "diff" else None,
            static_signals=static_signals,
            hits=hits,
            code_doc_ids=code_ids_set,
            focus=focus_list,
            strictness=strictness,
            instructions=instructions,
            ui_language=ui_language,
        )

        return PreparedReview(
            input_type=input_type,
            code_language=detected_lang,
            filenames=[f.filename for f in normalized_files],
            files=normalized_files,
            static_signals=static_signals,
            hits=hits,
            guideline_hit_count=guideline_count,
            codebase_hit_count=codebase_count,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            trace=trace,
        )

    def _call_llm(
        self,
        provider: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        num_predict: int = 1536,
    ) -> str:
        if provider == "anthropic":
            return self.anthropic.generate(
                prompt=user_prompt,
                model_name=model_name,
                system_prompt=system_prompt,
            )
        combined = f"{system_prompt}\n\n---\n\n{user_prompt}"
        try:
            return self.ollama.generate(combined, model_name=model_name, num_predict=num_predict)
        except TypeError:
            return self.ollama.generate(combined, model_name=model_name)

    def _stream_llm(
        self,
        provider: str,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        num_predict: int = 1536,
    ) -> Iterator[str]:
        if provider == "anthropic":
            return self.anthropic.stream_generate(
                prompt=user_prompt,
                model_name=model_name,
                system_prompt=system_prompt,
            )
        combined = f"{system_prompt}\n\n---\n\n{user_prompt}"
        try:
            return self.ollama.stream_generate(combined, model_name=model_name, num_predict=num_predict)
        except TypeError:
            return self.ollama.stream_generate(combined, model_name=model_name)

    def supports_tool_calling(self, provider: str) -> bool:
        client = self.anthropic if provider == "anthropic" else self.ollama
        return callable(getattr(client, "chat_with_tools", None))

    def _chat_with_tools(
        self,
        *,
        provider: str,
        model_name: str,
        messages: list[dict],
        tools: list[dict],
        system_prompt: str,
    ) -> ToolChatResponse:
        if provider == "anthropic":
            if not callable(getattr(self.anthropic, "chat_with_tools", None)):
                raise ToolCallingUnsupportedError("Anthropic client does not support tool calling.")
            return self.anthropic.chat_with_tools(
                messages=messages,
                tools=tools,
                model_name=model_name,
                system_prompt=system_prompt,
            )

        if not callable(getattr(self.ollama, "chat_with_tools", None)):
            raise ToolCallingUnsupportedError("Ollama client does not support tool calling.")
        try:
            return self.ollama.chat_with_tools(
                messages=messages,
                tools=tools,
                model_name=model_name,
            )
        except OllamaError as exc:
            msg = str(exc).lower()
            if exc.status_code == 400 and ("does not support tools" in msg or "tool" in msg):
                raise ToolCallingUnsupportedError(str(exc)) from exc
            raise

    def run_tool_calling_loop(
        self,
        *,
        files: list[CodeFileInput],
        code_language: str,
        raw_diff: str | None,
        focus: list[str],
        strictness: str,
        instructions: str,
        ui_language: str,
        provider: str,
        model_name: str,
        include_rag: bool = True,
        include_static_analysis: bool = True,
        index: VectorIndex | QdrantVectorStore | None = None,
        embedder: Embedder | None = None,
        min_score: float = 0.55,
        doc_ids: set[int] | None = None,
        pdf_doc_ids: set[int] | None = None,
        code_doc_ids: set[int] | None = None,
        max_iterations: int = SETTINGS.code_review_max_iterations,
        max_tool_calls: int = SETTINGS.code_review_max_tool_calls,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> tuple[str, list[AgentStep], list[ToolExecutionRecord], ReviewPlan, CodeReviewToolRegistry, str]:
        """
        Execute a controlled Plan -> Act -> Observe LLM function-calling loop with stopping conditions:
          1. LLM completes reasoning without requesting more tools (`completed_final_answer`)
          2. `max_tool_calls` budget reached (`max_tool_calls_reached`)
          3. Consecutive duplicate tool-call loop guard (`duplicate_loop_guard`)
          4. `max_iterations` cap reached (`max_iterations_reached`)
        """
        if not self.supports_tool_calling(provider):
            raise ToolCallingUnsupportedError(f"Provider '{provider}' does not expose chat_with_tools.")

        steps: list[AgentStep] = []

        def _record_step(step: AgentStep) -> None:
            steps.append(step)
            if on_step is not None:
                on_step(step)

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

        # Phase 1: PLAN
        t_plan = time.perf_counter()
        has_chunks = bool(index is not None and index.has_chunks())
        plan = build_review_plan(
            files=files,
            code_language=code_language,
            focus=focus,
            available_tools=registry.tool_names(),
            include_static_analysis=include_static_analysis,
            include_rag=include_rag,
            has_rag_chunks=has_chunks,
            max_iterations=max_iterations,
            max_tool_calls=max_tool_calls,
        )
        _record_step(
            AgentStep(
                step="plan",
                status="completed",
                summary=(
                    f"Planned {len(plan.planned_steps)}-step review for {len(files)} file(s) "
                    f"with {len(plan.available_tools)} tools (budget: {max_iterations} iters / {max_tool_calls} calls)."
                ),
                duration_ms=int((time.perf_counter() - t_plan) * 1000),
            )
        )

        system_prompt, user_prompt = _build_tool_agent_prompts(
            plan=plan,
            files=files,
            raw_diff=raw_diff,
            strictness=strictness,
            instructions=instructions,
            ui_language=ui_language,
        )

        if provider == "anthropic":
            tools_payload = registry.anthropic_schemas()
            messages: list[dict] = [{"role": "user", "content": user_prompt}]
        else:
            tools_payload = registry.ollama_schemas()
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]

        tool_records: list[ToolExecutionRecord] = []
        seen_signatures: set[tuple[str, str]] = set()
        consecutive_dup_turns = 0
        final_text = ""
        stopping_reason = "max_iterations_reached"

        # Phase 2: Controlled ACT -> OBSERVE loop
        for iteration in range(1, max_iterations + 1):
            t_act = time.perf_counter()
            turn = self._chat_with_tools(
                provider=provider,
                model_name=model_name,
                messages=messages,
                tools=tools_payload,
                system_prompt=system_prompt,
            )
            act_ms = int((time.perf_counter() - t_act) * 1000)

            if turn.assistant_message:
                messages.append(turn.assistant_message)
            else:
                messages.append({"role": "assistant", "content": turn.text})

            # Stopping condition 1: LLM finished calling tools and produced the final answer
            if not turn.tool_calls:
                extracted_thought, cleaned_final = _split_leading_thought(turn.text)
                final_text = cleaned_final
                stopping_reason = "completed_final_answer"
                if extracted_thought:
                    _record_step(
                        AgentStep(
                            step=f"thought_{iteration}",
                            status="completed",
                            summary=extracted_thought,
                            duration_ms=0,
                        )
                    )
                _record_step(
                    AgentStep(
                        step=f"act_{iteration}",
                        status="completed",
                        summary=(
                            f"Iteration {iteration}: {provider}:{model_name} finished reasoning "
                            f"with final review (stop_reason={turn.stop_reason})."
                        ),
                        duration_ms=act_ms,
                    )
                )
                break

            called_names = ", ".join(tc.name for tc in turn.tool_calls)
            _record_step(
                AgentStep(
                    step=f"thought_{iteration}",
                    status="completed",
                    summary=_format_thought_summary(turn.text, called_names, iteration),
                    duration_ms=0,
                )
            )
            _record_step(
                AgentStep(
                    step=f"act_{iteration}",
                    status="completed",
                    summary=f"Iteration {iteration}: LLM requested {len(turn.tool_calls)} tool call(s) ({called_names}).",
                    duration_ms=act_ms,
                )
            )

            # OBSERVE: validate & execute requested tools under budget/duplicate guards
            t_obs = time.perf_counter()
            anthropic_results: list[dict] = []
            turn_obs_summaries: list[str] = []
            turn_all_duplicates = True
            budget_hit = False

            for call in turn.tool_calls:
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
                    if sig in seen_signatures:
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
                        seen_signatures.add(sig)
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

            _record_step(
                AgentStep(
                    step=f"observe_{iteration}",
                    status="completed",
                    summary=f"Iteration {iteration}: Observed [{', '.join(turn_obs_summaries)}].",
                    duration_ms=int((time.perf_counter() - t_obs) * 1000),
                )
            )

            # Stopping condition 2: Tool call budget reached
            if budget_hit:
                stopping_reason = "max_tool_calls_reached"
                break

            # Stopping condition 3: Consecutive duplicate calls guard
            if turn_all_duplicates:
                consecutive_dup_turns += 1
                if consecutive_dup_turns >= 2:
                    stopping_reason = "duplicate_loop_guard"
                    break
            else:
                consecutive_dup_turns = 0

        # If loop ended via budget/cap/duplicate guard before final text, run one tool-free synthesis turn
        if not final_text:
            t_final = time.perf_counter()
            obs_digest = "\n".join(
                f"- [{r.tool_name}] ({'ok' if r.ok else 'error'}): {json.dumps(r.output if r.ok else {'error': r.error}, ensure_ascii=False)[:1200]}"
                for r in tool_records
            )
            synth_user = (
                f"{user_prompt}\n\n"
                f"COLLECTED TOOL OBSERVATIONS (stopping_reason={stopping_reason}):\n"
                f"{obs_digest or 'No tool observations recorded.'}\n\n"
                f"Now write the complete final Markdown code review + trailing ```json block. Do NOT call any tools."
            )
            final_text = self._call_llm(
                provider=provider,
                model_name=model_name,
                system_prompt=CLAUDE_REVIEW_SYSTEM_PROMPT_KM if ui_language == "km" else CLAUDE_REVIEW_SYSTEM_PROMPT,
                user_prompt=synth_user,
            )
            _record_step(
                AgentStep(
                    step="finalize_after_stop",
                    status="completed",
                    summary=(
                        f"Stopping condition `{stopping_reason}` triggered after {len(tool_records)} tool call(s); "
                        f"synthesized final review."
                    ),
                    duration_ms=int((time.perf_counter() - t_final) * 1000),
                )
            )

        return final_text, steps, tool_records, plan, registry, stopping_reason

    def finalize_tool_loop_review(
        self,
        *,
        input_type: str,
        code_language: str,
        files: list[CodeFileInput],
        raw_output: str,
        loop_steps: list[AgentStep],
        tool_records: list[ToolExecutionRecord],
        plan: ReviewPlan,
        registry: CodeReviewToolRegistry,
        stopping_reason: str,
        provider: str,
        model_name: str,
        ui_language: str,
        include_static_analysis: bool,
        max_verify_rounds: int,
        fallback_hits: list[Hit] | None = None,
        on_step: Callable[[AgentStep], None] | None = None,
    ) -> CodeReviewResult:
        """Verify findings, validate citations, verify/refine patched_code, and assemble final report."""
        trace = list(loop_steps)

        def _append_step(step: AgentStep) -> None:
            trace.append(step)
            if on_step is not None:
                on_step(step)

        effective_hits = list(registry.collected_hits)
        if not effective_hits and fallback_hits:
            effective_hits = list(fallback_hits)

        if include_static_analysis:
            effective_signals = (
                list(registry.observed_static_signals)
                if registry.observed_static_signals
                else run_static_analysis(files, ui_language=ui_language)
            )
        else:
            effective_signals = []

        t_verify = time.perf_counter()
        default_file = files[0].filename if files else "snippet.txt"
        verdict, score, summary, markdown_body, patched_code, findings = parse_review_output(
            raw_output,
            hits=effective_hits,
            static_signals=effective_signals,
            default_file=default_file,
        )

        # Build lightweight PreparedReview for fallback/verification helpers
        dummy_prepared = PreparedReview(
            input_type=input_type,
            code_language=code_language,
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

        if not patched_code and findings:
            patched_code = self.generate_fixed_code_fallback(
                dummy_prepared,
                findings,
                provider=provider,
                model_name=model_name,
            )

        _append_step(
            AgentStep(
                step="verify_findings",
                status="completed",
                summary=(
                    f"Verified {len(findings)} finding(s), validated citations against {len(effective_hits)} "
                    f"RAG source(s), verdict={verdict}, score={score}/100 (stop={stopping_reason})."
                ),
                duration_ms=int((time.perf_counter() - t_verify) * 1000),
            )
        )

        # Skip redundant re-verification if LLM already verified this exact patched_code cleanly via tool
        cached_verify = registry.verified_patches.get((patched_code or "").strip())
        if cached_verify is not None and cached_verify.passed:
            _append_step(
                AgentStep(
                    step="self_verify",
                    status="completed",
                    summary="Patched code already verified clean during agent tool loop (0 blocking issues).",
                    duration_ms=0,
                )
            )
        else:
            patched_code, verify_steps = self.verify_and_refine_patch(
                dummy_prepared,
                patched_code,
                provider=provider,
                model_name=model_name,
                max_rounds=max_verify_rounds,
                include_static_analysis=include_static_analysis,
            )
            for v_step in verify_steps:
                _append_step(v_step)

        return CodeReviewResult(
            input_type=input_type,
            code_language=code_language,
            filenames=[f.filename for f in files],
            provider=provider,
            model_used=model_name,
            verdict=verdict,
            overall_score=score,
            summary=summary,
            review_markdown=markdown_body,
            patched_code=patched_code,
            findings=findings,
            hits=effective_hits,
            trace=[asdict(s) for s in trace],
            plan=plan.model_dump(),
            tool_calls=[r.model_dump() for r in tool_records],
        )

    def generate_fixed_code_fallback(
        self,
        prepared: PreparedReview,
        findings: list[dict],
        *,
        provider: str,
        model_name: str,
    ) -> str:
        """Guarantee a concrete Fixed Code snippet when errors are found but the primary pass omitted code."""
        if not prepared.files or not findings:
            return ""
        primary = prepared.files[0]
        issue_lines = "\n".join(
            f"- Line {f.get('line') or '?'}: {f.get('title')} — {f.get('suggestion') or f.get('description')}"
            for f in findings[:8]
        )
        sys_p = (
            "You are a senior software engineer. Return ONLY ONE fenced code block containing the complete, "
            "working, fixed version of the code that resolves every listed issue. Do not add prose."
        )
        usr_p = (
            f"FILE: {primary.filename} ({primary.language})\n"
            f"ISSUES TO FIX:\n{issue_lines}\n\n"
            f"ORIGINAL CODE:\n```{primary.language}\n{primary.content[:12000]}\n```\n\n"
            f"Return ONLY the fixed code inside ```{primary.language} ... ```:"
        )
        try:
            reply = self._call_llm(
                provider=provider,
                model_name=model_name,
                system_prompt=sys_p,
                user_prompt=usr_p,
                num_predict=1024,
            )
        except Exception:
            return ""
        extracted = _extract_code_block(reply)
        if extracted:
            return extracted
        stripped = (reply or "").strip()
        return "" if _is_placeholder_patch(stripped) else stripped

    def verify_and_refine_patch(
        self,
        prepared: PreparedReview,
        patched_code: str,
        *,
        provider: str,
        model_name: str,
        max_rounds: int = SETTINGS.code_review_max_verify_rounds,
        include_static_analysis: bool = True,
    ) -> tuple[str, list[AgentStep]]:
        """
        Agentic Self-Verification & Refinement Loop:
          1. Run deterministic static & Python AST checks on the generated `patched_code`.
          2. If 0 blocking issues (critical/high/medium) remain, exit early (verified).
          3. Otherwise feed the exact tool diagnostics back to the LLM to self-correct
             and re-verify, repeating up to `max_rounds` iterations.
        """
        steps: list[AgentStep] = []
        current_code = (patched_code or "").strip()

        if not include_static_analysis:
            steps.append(
                AgentStep(
                    step="self_verify",
                    status="skipped",
                    summary="Self-verification skipped because static analysis is disabled.",
                    duration_ms=0,
                )
            )
            return current_code, steps

        if max_rounds <= 0:
            steps.append(
                AgentStep(
                    step="self_verify",
                    status="skipped",
                    summary="Self-verification loop disabled (max_verify_rounds=0).",
                    duration_ms=0,
                )
            )
            return current_code, steps

        if not current_code or not prepared.files:
            steps.append(
                AgentStep(
                    step="self_verify",
                    status="skipped",
                    summary="No patched code generated to verify.",
                    duration_ms=0,
                )
            )
            return current_code, steps

        primary = prepared.files[0]
        refinements_done = 0

        for round_idx in range(1, max_rounds + 1):
            t_check = time.perf_counter()
            signals = run_static_analysis(
                [CodeFileInput(filename=primary.filename, content=current_code, language=primary.language)],
                ui_language="en",
            )
            blocking = [s for s in signals if s.severity in VERIFY_BLOCKING_SEVERITIES]

            if not blocking:
                steps.append(
                    AgentStep(
                        step="self_verify",
                        status="completed",
                        summary=(
                            f"Verified fixed code via static & AST checks "
                            f"(0 blocking issues after {refinements_done} refinement round(s))."
                        ),
                        duration_ms=int((time.perf_counter() - t_check) * 1000),
                    )
                )
                return current_code, steps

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
                f"VERIFICATION ROUND: {round_idx} of {max_rounds}\n"
                f"STATIC/AST ERRORS FOUND IN YOUR PREVIOUS PATCH:\n{diagnostics}\n\n"
                f"CURRENT PATCHED CODE TO FIX:\n```{primary.language}\n{current_code[:12000]}\n```\n\n"
                f"Return ONLY the corrected code inside ```{primary.language} ... ```:"
            )

            t_refine = time.perf_counter()
            try:
                reply = self._call_llm(
                    provider=provider,
                    model_name=model_name,
                    system_prompt=sys_prompt,
                    user_prompt=user_prompt,
                    num_predict=1024,
                )
            except Exception:
                steps.append(
                    AgentStep(
                        step="self_verify",
                        status="completed",
                        summary=(
                            f"Static verification found {len(blocking)} remaining issue(s) ({rule_summary}); "
                            f"refinement round {round_idx} could not complete."
                        ),
                        duration_ms=int((time.perf_counter() - t_check) * 1000),
                    )
                )
                return current_code, steps

            candidate = _extract_code_block(reply)
            if not candidate:
                stripped = (reply or "").strip()
                candidate = "" if _is_placeholder_patch(stripped) else stripped

            if not candidate or candidate == current_code:
                steps.append(
                    AgentStep(
                        step="self_verify",
                        status="completed",
                        summary=(
                            f"Stopped verification loop at round {round_idx} (no further code changes); "
                            f"{len(blocking)} issue(s) remain ({rule_summary})."
                        ),
                        duration_ms=int((time.perf_counter() - t_check) * 1000),
                    )
                )
                return current_code, steps

            refinements_done += 1
            current_code = candidate
            steps.append(
                AgentStep(
                    step=f"self_refine_{round_idx}",
                    status="completed",
                    summary=(
                        f"Refinement round {round_idx}: static check flagged {len(blocking)} issue(s) "
                        f"({rule_summary}); regenerated refined patch."
                    ),
                    duration_ms=int((time.perf_counter() - t_refine) * 1000),
                )
            )

        # Final verification check after exhausting max_rounds refinements
        t_final = time.perf_counter()
        final_signals = run_static_analysis(
            [CodeFileInput(filename=primary.filename, content=current_code, language=primary.language)],
            ui_language="en",
        )
        final_blocking = [s for s in final_signals if s.severity in VERIFY_BLOCKING_SEVERITIES]
        if not final_blocking:
            steps.append(
                AgentStep(
                    step="self_verify",
                    status="completed",
                    summary=(
                        f"Verified fixed code via static & AST checks "
                        f"(0 blocking issues after {refinements_done} refinement round(s))."
                    ),
                    duration_ms=int((time.perf_counter() - t_final) * 1000),
                )
            )
        else:
            final_rules = ", ".join(dict.fromkeys(s.rule_id for s in final_blocking))
            steps.append(
                AgentStep(
                    step="self_verify",
                    status="completed",
                    summary=(
                        f"Completed {refinements_done} refinement round(s) (max reached); "
                        f"{len(final_blocking)} issue(s) remain ({final_rules})."
                    ),
                    duration_ms=int((time.perf_counter() - t_final) * 1000),
                )
            )
        return current_code, steps

    def run_review(
        self,
        prepared: PreparedReview,
        *,
        provider: str = "auto",
        model: str | None = None,
        max_verify_rounds: int = SETTINGS.code_review_max_verify_rounds,
        include_static_analysis: bool = True,
    ) -> CodeReviewResult:
        resolved_provider, resolved_model = self.resolve_provider(provider=provider, model=model)
        trace = list(prepared.trace)

        t_llm = time.perf_counter()
        raw_output = self._call_llm(
            provider=resolved_provider,
            model_name=resolved_model,
            system_prompt=prepared.system_prompt,
            user_prompt=prepared.user_prompt,
        )
        trace.append(
            AgentStep(
                step="llm_review",
                status="completed",
                summary=f"Generated deep code review using {resolved_provider}:{resolved_model}.",
                duration_ms=int((time.perf_counter() - t_llm) * 1000),
            )
        )

        t_parse = time.perf_counter()
        default_file = prepared.filenames[0] if prepared.filenames else "snippet.txt"
        verdict, score, summary, markdown_body, patched_code, findings = parse_review_output(
            raw_output,
            hits=prepared.hits,
            static_signals=prepared.static_signals,
            default_file=default_file,
        )
        if not patched_code and findings:
            patched_code = self.generate_fixed_code_fallback(
                prepared,
                findings,
                provider=resolved_provider,
                model_name=resolved_model,
            )
        trace.append(
            AgentStep(
                step="synthesis",
                status="completed",
                summary=f"Synthesized verdict={verdict}, score={score}/100, {len(findings)} finding(s).",
                duration_ms=int((time.perf_counter() - t_parse) * 1000),
            )
        )

        patched_code, verify_steps = self.verify_and_refine_patch(
            prepared,
            patched_code,
            provider=resolved_provider,
            model_name=resolved_model,
            max_rounds=max_verify_rounds,
            include_static_analysis=include_static_analysis,
        )
        trace.extend(verify_steps)

        return CodeReviewResult(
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
            hits=prepared.hits,
            trace=[asdict(step) for step in trace],
        )

    def stream_tokens(
        self,
        prepared: PreparedReview,
        *,
        provider: str = "auto",
        model: str | None = None,
    ) -> tuple[str, str, Iterator[str]]:
        resolved_provider, resolved_model = self.resolve_provider(provider=provider, model=model)
        token_iter = self._stream_llm(
            provider=resolved_provider,
            model_name=resolved_model,
            system_prompt=prepared.system_prompt,
            user_prompt=prepared.user_prompt,
        )
        return resolved_provider, resolved_model, token_iter
