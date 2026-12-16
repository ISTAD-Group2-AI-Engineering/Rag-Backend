"""Source code extraction, language detection, code-aware chunking, and git diff parsing."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from app.config import SETTINGS
from app.core.models import Chunk

EXTENSION_LANGUAGE_MAP: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".js": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".jsx": "jsx",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".java": "java",
    ".kt": "kotlin",
    ".go": "go",
    ".rs": "rust",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".hpp": "cpp",
    ".cs": "csharp",
    ".php": "php",
    ".rb": "ruby",
    ".swift": "swift",
    ".scala": "scala",
    ".sql": "sql",
    ".sh": "bash",
    ".bash": "bash",
    ".ps1": "powershell",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".json": "json",
    ".toml": "toml",
    ".xml": "xml",
    ".html": "html",
    ".css": "css",
    ".scss": "scss",
    ".md": "markdown",
    ".dockerfile": "dockerfile",
    ".env": "dotenv",
    ".diff": "diff",
    ".patch": "diff",
}

SPECIAL_FILENAMES: dict[str, str] = {
    "dockerfile": "dockerfile",
    "makefile": "makefile",
    "cmakelists.txt": "cmake",
    "requirements.txt": "text",
    "gemfile": "ruby",
    "rakefile": "ruby",
}

BOUNDARY_RE = re.compile(
    r"^\s*(?:"
    r"(?:async\s+)?def\s+|class\s+|"  # Python
    r"(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+|"  # JS/TS
    r"(?:export\s+)?(?:interface|type|enum)\s+|"  # TS
    r"func\s+|type\s+\w+\s+struct\b|"  # Go
    r"(?:pub\s+)?(?:async\s+)?fn\s+|(?:pub\s+)?struct\s+|impl\s+|"  # Rust
    r"(?:public|private|protected)\s+(?:static\s+)?(?:class|interface|enum|\w[\w<>\[\]]*\s+\w+\s*\()"  # Java/C#
    r")"
)

SAFE_CODE_FILENAME_RE = re.compile(r"[^\w\-. \u1780-\u17FF]+", re.UNICODE)


class CodeExtractionError(ValueError):
    """Raised when a submitted or uploaded source code file cannot be processed."""


@dataclass(frozen=True)
class ParsedDiffFile:
    filename: str
    language: str
    added_lines: tuple[tuple[int, str], ...]
    removed_lines: tuple[str, ...]
    raw_hunks: str


def is_supported_code_filename(filename: str) -> bool:
    name = Path(filename or "").name
    lower = name.lower()
    if lower in SPECIAL_FILENAMES:
        return True
    suffix = Path(lower).suffix
    return suffix in EXTENSION_LANGUAGE_MAP


def detect_language(filename: str | None = None, code: str = "") -> str:
    if filename:
        name = Path(filename).name.lower()
        if name in SPECIAL_FILENAMES:
            return SPECIAL_FILENAMES[name]
        suffix = Path(name).suffix
        if suffix in EXTENSION_LANGUAGE_MAP:
            return EXTENSION_LANGUAGE_MAP[suffix]

    snippet = (code or "").strip()
    if not snippet:
        return "text"
    if snippet.startswith("diff --git") or ("\n@@ " in snippet and ("\n+++" in snippet or snippet.startswith("---"))):
        return "diff"
    if re.search(r"^\s*(?:def |class |import |from .+ import )", snippet, re.MULTILINE):
        return "python"
    if re.search(r"\b(?:interface |type \w+\s*=|:\s*(?:string|number|boolean))\b", snippet):
        return "typescript"
    if re.search(r"\b(?:const |let |function |=>|console\.log)\b", snippet):
        return "javascript"
    if re.search(r"^\s*package\s+\w+|func\s+\w+\(", snippet, re.MULTILINE):
        return "go"
    if re.search(r"\b(?:fn main|let mut |impl |pub fn )\b", snippet):
        return "rust"
    if re.search(r"\b(?:public class |System\.out\.println)\b", snippet):
        return "java"
    if re.search(r"\b(?:SELECT\s+.+\s+FROM|CREATE\s+TABLE|INSERT\s+INTO)\b", snippet, re.IGNORECASE):
        return "sql"
    return "text"


def sanitize_code_filename(filename: str) -> str:
    base = Path(filename or "snippet.txt").name
    cleaned = SAFE_CODE_FILENAME_RE.sub("_", base).strip(" .")
    if not cleaned:
        cleaned = "snippet.txt"
    return cleaned[:160]


def decode_code_bytes(raw_bytes: bytes, max_bytes: int = SETTINGS.code_review_max_bytes) -> str:
    if not raw_bytes:
        raise CodeExtractionError("Uploaded code file is empty.")
    if len(raw_bytes) > max_bytes:
        raise CodeExtractionError(
            f"Code file exceeds maximum allowed size of {max_bytes // 1024} KB."
        )
    if b"\x00" in raw_bytes[:4096]:
        raise CodeExtractionError("Binary files cannot be indexed or reviewed as source code.")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        try:
            text = raw_bytes.decode("latin-1")
        except UnicodeDecodeError as exc:
            raise CodeExtractionError("Could not decode source code file as text.") from exc
    if not text.strip():
        raise CodeExtractionError("Code file contains only whitespace.")
    return text.replace("\r\n", "\n").replace("\r", "\n")


def build_code_chunks(
    source_label: str,
    code_text: str,
    doc_id: int | None = None,
    max_lines: int = SETTINGS.code_chunk_lines,
    overlap_lines: int = SETTINGS.code_chunk_overlap_lines,
) -> list[Chunk]:
    """
    Split source code into overlapping, line-numbered chunks aligned with function/class boundaries.
    Stores the 1-based starting line number in `Chunk.page` so citations and VectorIndex/Qdrant
    work seamlessly alongside PDF pages.
    """
    lines = code_text.splitlines()
    if not lines:
        return []

    language = detect_language(source_label, code_text)
    max_lines = max(10, max_lines)
    overlap_lines = max(0, min(overlap_lines, max_lines // 3))

    chunks: list[Chunk] = []
    start = 0
    chunk_id = 0
    total = len(lines)

    while start < total:
        target_end = min(start + max_lines, total)
        end = target_end

        if target_end < total:
            min_split = start + int(max_lines * 0.55)
            chosen = None
            for idx in range(target_end, min_split, -1):
                if BOUNDARY_RE.match(lines[idx]):
                    chosen = idx
                    break
            if chosen is None:
                for idx in range(target_end - 1, min_split, -1):
                    if not lines[idx].strip():
                        chosen = idx + 1
                        break
            if chosen is not None and chosen > start:
                end = chosen

        slice_lines = lines[start:end]
        numbered = "\n".join(
            f"{line_no:>4}: {line}" for line_no, line in enumerate(slice_lines, start=start + 1)
        )
        start_line = start + 1
        end_line = end
        header = f"[Code: {source_label} | lang={language} | lines {start_line}-{end_line}]\n"
        text = (header + numbered).strip()
        if text:
            chunks.append(
                Chunk(
                    source=source_label,
                    page=start_line,
                    chunk_id=chunk_id,
                    text=text,
                    doc_id=doc_id,
                )
            )
            chunk_id += 1

        if end >= total:
            break
        start = max(end - overlap_lines, start + 1)

    return chunks


def parse_unified_diff(diff_text: str) -> list[ParsedDiffFile]:
    """Parse a unified git diff into per-file hunks and added/removed lines with line numbers."""
    text = (diff_text or "").replace("\r\n", "\n").replace("\r", "\n")
    if not text.strip():
        return []

    files: list[ParsedDiffFile] = []
    current_file: str | None = None
    added: list[tuple[int, str]] = []
    removed: list[str] = []
    hunk_lines: list[str] = []
    new_line_no = 0
    hunk_re = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")

    def flush():
        if current_file:
            raw = "\n".join(hunk_lines).strip()
            sample = "\n".join(line for _, line in added)
            files.append(
                ParsedDiffFile(
                    filename=current_file,
                    language=detect_language(current_file, sample),
                    added_lines=tuple(added),
                    removed_lines=tuple(removed),
                    raw_hunks=raw,
                )
            )

    for line in text.splitlines():
        if line.startswith("diff --git "):
            flush()
            current_file = None
            added = []
            removed = []
            hunk_lines = [line]
            parts = line.split()
            if len(parts) >= 4:
                candidate = parts[3]
                current_file = candidate[2:] if candidate.startswith("b/") else candidate
            continue

        if line.startswith("+++ "):
            target = line[4:].strip().split("\t")[0]
            if target != "/dev/null":
                current_file = target[2:] if target.startswith("b/") else target
            hunk_lines.append(line)
            continue

        if line.startswith("--- "):
            hunk_lines.append(line)
            continue

        m = hunk_re.match(line)
        if m:
            new_line_no = int(m.group(1))
            hunk_lines.append(line)
            continue

        if current_file is None and (line.startswith("+") or line.startswith("-")):
            current_file = "patch.diff"

        if line.startswith("+") and not line.startswith("+++"):
            added.append((new_line_no, line[1:]))
            new_line_no += 1
            hunk_lines.append(line)
        elif line.startswith("-") and not line.startswith("---"):
            removed.append(line[1:])
            hunk_lines.append(line)
        else:
            if new_line_no > 0:
                new_line_no += 1
            if current_file is not None:
                hunk_lines.append(line)

    flush()
    return files
