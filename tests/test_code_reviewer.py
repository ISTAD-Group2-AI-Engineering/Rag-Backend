"""Unit and integration tests for the Claude-style RAG Code Reviewer Agent."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pymupdf as fitz
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.core.code_loader import build_code_chunks, parse_unified_diff
from app.core.code_reviewer_agent import CodeFileInput, run_static_analysis
from app.main import create_app
from app.services.rag_service import RAGService


class FakeCodeEmbedder:
    """Deterministic offline embedder matching coding & security keywords."""

    model_name = "fake-e5"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(10, dtype=np.float32)
        lowered = text.lower()
        keywords = [
            "sql",
            "injection",
            "parameterized",
            "auth",
            "token",
            "security",
            "python",
            "database",
            "sanitize",
            "khmer",
        ]
        for i, kw in enumerate(keywords):
            if kw in lowered:
                vec[i] = 1.0
        norm = float(np.linalg.norm(vec))
        if norm == 0.0:
            vec[0] = 1.0
            norm = 1.0
        return vec / norm

    def encode_passages(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return np.vstack([self._embed(t) for t in texts])


STRUCTURED_REVIEW_REPLY = """## Summary
The submitted query helper has a critical SQL injection vulnerability and uses a mutable default argument. According to the project guidelines [Source 1], all SQL queries must use parameterized bindings.

## Findings
- **Critical** (`app/auth.py:4`): Unsanitized string interpolation in SQL query [Source 1].
- **Medium** (`app/auth.py:1`): Mutable default list argument `cache=[]`.

## Suggested Fix
```python
def get_user(conn, username: str, cache: list | None = None):
    cache = cache if cache is not None else []
    return conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
```

```json
{
  "verdict": "request_changes",
  "overall_score": 42,
  "summary": "Critical SQL injection vulnerability and mutable default argument must be fixed before merge.",
  "findings": [
    {
      "file": "app/auth.py",
      "line": 4,
      "severity": "critical",
      "category": "security",
      "title": "SQL Injection via string formatting",
      "description": "User input is concatenated directly into the SQL query.",
      "suggestion": "Use parameterized query placeholders (?, (username,)).",
      "source_citation": "[Source 1]"
    }
  ],
  "patched_code": "def get_user(conn, username: str, cache: list | None = None):\\n    cache = cache if cache is not None else []\\n    return conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()"
}
```"""


class FakeOllamaReviewer:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def list_installed_models(self) -> tuple[bool, list[str]]:
        return True, ["qwen2.5:7b", "qwen2.5-coder:7b"]

    def pull_model(self, model_name: str) -> dict:
        return {"status": "success", "model": model_name}

    def generate(self, prompt: str, model_name: str) -> str:
        self.calls.append((model_name, prompt))
        return STRUCTURED_REVIEW_REPLY

    def stream_generate(self, prompt: str, model_name: str):
        self.calls.append((model_name, prompt))
        midpoint = len(STRUCTURED_REVIEW_REPLY) // 2
        yield STRUCTURED_REVIEW_REPLY[:midpoint]
        yield STRUCTURED_REVIEW_REPLY[midpoint:]


class FakeAnthropicClient:
    def __init__(self, configured: bool = False):
        self._configured = configured
        self.calls: list[tuple[str, str]] = []

    def is_configured(self) -> bool:
        return self._configured

    def generate(self, prompt: str, model_name: str | None = None, system_prompt: str | None = None, **_kw) -> str:
        self.calls.append((model_name or "claude-sonnet-4-20250514", prompt))
        return STRUCTURED_REVIEW_REPLY

    def stream_generate(self, prompt: str, model_name: str | None = None, system_prompt: str | None = None, **_kw):
        self.calls.append((model_name or "claude-sonnet-4-20250514", prompt))
        yield STRUCTURED_REVIEW_REPLY


def make_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


@pytest.fixture()
def setup_app(tmp_path: Path):
    ollama = FakeOllamaReviewer()
    anthropic = FakeAnthropicClient(configured=False)
    settings = Settings(data_dir=tmp_path)
    service = RAGService(
        settings=settings,
        ollama=ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=anthropic,
    )
    app = create_app(service=service)
    return TestClient(app), ollama, anthropic


def test_static_analysis_and_diff_parser():
    vulnerable = """
API_KEY = "sk-live-secret-token-1234567890"
def fetch(conn, user, items=[]):
    try:
        q = "SELECT * FROM users WHERE name = '" + user + "'"
        return eval(q)
    except:
        return None
"""
    signals = run_static_analysis([CodeFileInput(filename="vuln.py", content=vulnerable, language="python")])
    rule_ids = {s.rule_id for s in signals}
    assert "SEC001" in rule_ids  # hardcoded secret
    assert "SEC002" in rule_ids  # SQL injection
    assert "SEC003" in rule_ids  # eval
    assert "PY001" in rule_ids   # mutable default arg
    assert "PY003" in rule_ids   # bare except

    diff = """diff --git a/app/db.py b/app/db.py
--- a/app/db.py
+++ b/app/db.py
@@ -10,2 +10,3 @@ def run(conn, name):
-    return conn.execute("SELECT * FROM users WHERE name = ?", (name,))
+    query = f"SELECT * FROM users WHERE name = '{name}'"
+    return conn.execute(query)
"""
    parsed = parse_unified_diff(diff)
    assert len(parsed) == 1
    assert parsed[0].filename == "app/db.py"
    assert parsed[0].language == "python"
    assert len(parsed[0].added_lines) == 2
    assert parsed[0].added_lines[0][0] == 10


def test_code_chunking_preserves_line_numbers():
    sample = "\n".join(f"def fn_{i}():\n    return {i}\n" for i in range(30))
    chunks = build_code_chunks("src/math_utils.py", sample, doc_id=7, max_lines=25, overlap_lines=4)
    assert len(chunks) >= 3
    assert chunks[0].page == 1
    assert chunks[1].page > 1
    assert chunks[0].doc_id == 7
    assert "lang=python" in chunks[0].text


def test_codebase_ingestion_and_dual_rag_code_review(setup_app):
    client, ollama, _anthropic = setup_app

    # 1. Upload a PDF security guideline into RAG
    pdf_bytes = make_pdf(
        "Security Coding Standard: Always use parameterized SQL queries to prevent SQL injection in Python."
    )
    pdf_res = client.post(
        "/api/documents/upload",
        files={"file": ("security_standard.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_res.status_code == 201
    assert pdf_res.json()["doc_type"] == "pdf"

    # 2. Upload codebase files into RAG (single + batch + invalid rejection)
    helper_code = b"def sanitize_sql_identifier(name: str) -> str:\n    return ''.join(c for c in name if c.isalnum())\n"
    code_res = client.post(
        "/api/codebase/upload",
        files={"file": ("db_utils.py", helper_code, "text/x-python")},
        data={"folder_name": "backend/core"},
    )
    assert code_res.status_code == 201
    code_doc = code_res.json()
    assert code_doc["doc_type"] == "code"
    assert code_doc["folder_name"] == "backend/core"
    assert code_doc["already_indexed"] is False

    # Deduplication on re-upload
    dup_code = client.post(
        "/api/codebase/upload",
        files={"file": ("db_utils.py", helper_code, "text/x-python")},
    )
    assert dup_code.status_code == 201
    assert dup_code.json()["already_indexed"] is True

    # Reject binary or unsupported file
    bad_ext = client.post(
        "/api/codebase/upload",
        files={"file": ("image.png", b"\x89PNG\r\n", "image/png")},
    )
    assert bad_ext.status_code == 400

    bad_bin = client.post(
        "/api/codebase/upload",
        files={"file": ("broken.py", b"\x00\x01\x02binary", "text/x-python")},
    )
    assert bad_bin.status_code == 400

    # Filter documents by doc_type
    code_docs = client.get("/api/documents?doc_type=code").json()
    assert len(code_docs) == 1
    assert code_docs[0]["filename"] == "db_utils.py"

    # Read back indexed code content
    code_content = client.get(f"/api/documents/{code_doc['id']}/content")
    assert code_content.status_code == 200
    assert "sanitize_sql_identifier" in code_content.json()["pages"][0]["text"]

    # 3. Check capabilities reflect both PDF guideline & code file
    caps = client.get("/api/agent/capabilities").json()
    assert caps["rag"]["indexed_pdf_docs"] == 1
    assert caps["rag"]["indexed_code_files"] == 1
    assert caps["default_provider"] == "ollama"

    # 4. Run Claude-style RAG code review
    bad_code = """def get_user(conn, username, cache=[]):
    # TODO: optimize query
    query = "SELECT * FROM users WHERE username = '" + username + "'"
    return conn.execute(query).fetchone()
"""
    review_res = client.post(
        "/api/agent/review",
        json={
            "code": bad_code,
            "filename": "app/auth.py",
            "focus": ["security", "bugs", "guidelines"],
            "strictness": "strict",
            "min_score": 0.2,
        },
    )
    assert review_res.status_code == 201
    review = review_res.json()
    assert review["verdict"] == "request_changes"
    assert review["overall_score"] == 42
    assert review["provider"] == "ollama"
    assert len(review["sources"]) >= 2  # both PDF guideline and codebase file retrieved
    assert any("security_standard.pdf" in s["source"] for s in review["sources"])
    assert any("db_utils.py" in s["source"] for s in review["sources"])
    # Citations expanded cleanly from [Source 1] -> [Source 1: ..., page ...]
    assert "[Source 1:" in review["review_markdown"]
    assert len(review["trace"]) == 5  # inspect, static_scan, rag_retrieval, llm_review, synthesis
    assert review["conversation_id"] is not None
    assert "parameterized" in review["findings"][0]["suggestion"].lower()
    assert len(ollama.calls) == 1

    # 5. Review history CRUD works
    listed = client.get("/api/agent/reviews").json()
    assert len(listed) == 1
    assert listed[0]["id"] == review["id"]

    fetched = client.get(f"/api/agent/reviews/{review['id']}")
    assert fetched.status_code == 200
    assert fetched.json()["title"] == review["title"]

    # 6. Follow-up chat in the linked conversation works seamlessly
    followup = client.post(
        "/api/chat",
        json={
            "conversation_id": review["conversation_id"],
            "message": "Write a pytest unit test for the fixed get_user function.",
            "mode": "code_review",
        },
    )
    assert followup.status_code == 200
    assert followup.json()["assistant_message"]["answer_mode"] == "code_review"

    # Delete review
    assert client.delete(f"/api/agent/reviews/{review['id']}").status_code == 204
    assert client.get(f"/api/agent/reviews/{review['id']}").status_code == 404


def test_streaming_review_and_upload_and_anthropic_provider(tmp_path: Path):
    ollama = FakeOllamaReviewer()
    anthropic = FakeAnthropicClient(configured=True)
    settings = Settings(data_dir=tmp_path)
    service = RAGService(
        settings=settings,
        ollama=ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=anthropic,
    )
    client = TestClient(create_app(service=service))

    # When Anthropic is configured, provider="auto" defaults to Claude
    caps = client.get("/api/agent/capabilities").json()
    assert caps["default_provider"] == "anthropic"
    assert caps["providers"]["anthropic"]["configured"] is True

    # Stream review via SSE
    with client.stream(
        "POST",
        "/api/agent/review/stream",
        json={
            "code": "def run(x):\n    return eval(x)\n",
            "filename": "runner.py",
            "provider": "auto",
        },
    ) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())

    assert "event: step" in raw_sse
    assert "event: meta" in raw_sse
    assert "event: token" in raw_sse
    assert "event: done" in raw_sse
    assert len(anthropic.calls) == 1

    # Upload a diff file directly to /api/agent/review/upload with explicit ollama provider
    diff_bytes = (
        b"diff --git a/api.py b/api.py\n"
        b"--- a/api.py\n"
        b"+++ b/api.py\n"
        b"@@ -1,1 +1,2 @@\n"
        b"+import subprocess\n"
        b"+subprocess.run(cmd, shell=True)\n"
    )
    up_res = client.post(
        "/api/agent/review/upload",
        files=[("files", ("pr.diff", diff_bytes, "text/plain"))],
        data={"provider": "ollama", "strictness": "strict"},
    )
    assert up_res.status_code == 201
    up_body = up_res.json()
    assert up_body["provider"] == "ollama"
    assert up_body["input_type"] == "diff"
    assert any("SEC004" in f["title"] for f in up_body["findings"])


def test_chat_code_review_extracts_fenced_blocks_for_ast_scan():
    from app.core.rag import prepare_generation

    message = (
        "Please check this file for bugs.\n\n"
        "**File: orders_service.py**\n"
        "```python\n"
        "def fetch(cache=[]):\n"
        "    try:\n"
        "        return cache\n"
        "    except:\n"
        "        return []\n"
        "```\n"
    )
    prompt, hits, resolved_mode, static_answer = prepare_generation(
        question=message,
        previous_question=None,
        index=None,
        embedder=None,
        mode="code_review",
    )
    assert resolved_mode == "code_review"
    assert static_answer is None
    assert hits == []
    assert prompt is not None
    # AST rules (PY001 bare except & PY002 mutable default) must fire on the extracted Python block
    assert "orders_service.py" in prompt
    assert "PY001" in prompt or "PY002" in prompt


def test_khmer_code_review_prompts_and_static_signals():
    from app.core.code_reviewer_agent import build_review_prompts
    from app.core.rag import prepare_generation

    sample = CodeFileInput(
        filename="auth.py",
        content='API_KEY = "sk-live-secret-1234567890"\ndef f(x=[]):\n    try:\n        return x\n    except:\n        return []\n',
        language="python",
    )
    km_signals = run_static_analysis([sample], ui_language="km")
    assert len(km_signals) >= 2
    assert any("រកឃើញ" in s.message or "ប៉ារ៉ាម៉ែត្រ" in s.message for s in km_signals)

    sys_prompt, user_prompt = build_review_prompts(
        files=[sample],
        raw_diff=None,
        static_signals=km_signals,
        hits=[],
        code_doc_ids=set(),
        focus=["security", "bugs"],
        strictness="balanced",
        instructions="",
        ui_language="km",
    )
    assert "ភាសាខ្មែរ" in sys_prompt
    assert "បញ្ហាដែលបានរកឃើញ" in sys_prompt
    assert "ភាសាខ្មែរ" in user_prompt

    chat_prompt, _, resolved_mode, _ = prepare_generation(
        question="```python\n" + sample.content + "```",
        previous_question=None,
        index=None,
        embedder=None,
        mode="code_review",
        ui_language="km",
    )
    assert resolved_mode == "code_review"
    assert chat_prompt is not None
    assert "បញ្ហាដែលបានរកឃើញ" in chat_prompt
    assert "រកឃើញ" in chat_prompt


def test_github_url_parser_and_ssrf_guard():
    import pytest
    from app.core.github_loader import GitHubFetchError, parse_github_url

    p1 = parse_github_url("https://github.com/ISTAD-Group2-AI-Engineering/Rag-Backend.git")
    assert p1.owner == "ISTAD-Group2-AI-Engineering"
    assert p1.repo == "Rag-Backend"
    assert p1.kind == "repo"

    p2 = parse_github_url("https://github.com/org/repo/tree/main/src/api")
    assert p2.kind == "tree"
    assert p2.branch == "main"
    assert p2.path == "src/api"

    p3 = parse_github_url("https://github.com/org/repo/blob/dev/app/main.py")
    assert p3.kind == "blob"
    assert p3.branch == "dev"
    assert p3.path == "app/main.py"

    for bad_url in [
        "http://127.0.0.1:8000/secret",
        "https://evil.example.com/owner/repo",
        "https://github.com/only-owner",
    ]:
        with pytest.raises(GitHubFetchError):
            parse_github_url(bad_url)


def test_github_fetch_and_pdf_report_endpoint(setup_app, monkeypatch):
    import pymupdf

    client, _ollama, _anthropic = setup_app

    # Reject non-GitHub URL
    bad = client.post("/api/agent/github/fetch", json={"url": "https://localhost:8000/a/b"})
    assert bad.status_code == 400

    # Mock GitHub fetch for deterministic offline test
    def fake_fetch(url, **_kwargs):
        return {
            "repo": "ISTAD-Group2-AI-Engineering/demo",
            "branch": "main",
            "subpath": "src",
            "total_matched": 1,
            "skipped_count": 0,
            "files": [
                {
                    "filename": "src/auth.py",
                    "content": "def login(u, p):\n    return p == '1234'\n",
                    "language": "python",
                    "line_count": 2,
                    "size_bytes": 41,
                }
            ],
        }

    monkeypatch.setattr("app.main.fetch_github_code", fake_fetch)
    gh_res = client.post(
        "/api/agent/github/fetch",
        json={"url": "https://github.com/ISTAD-Group2-AI-Engineering/demo/tree/main/src"},
    )
    assert gh_res.status_code == 200
    gh_data = gh_res.json()
    assert gh_data["repo"] == "ISTAD-Group2-AI-Engineering/demo"
    assert len(gh_data["files"]) == 1
    assert gh_data["files"][0]["filename"] == "src/auth.py"

    # Run a review and export it as a PDF report
    rev_res = client.post(
        "/api/agent/review",
        json={"files": [{"filename": "src/auth.py", "content": gh_data["files"][0]["content"]}]},
    )
    assert rev_res.status_code == 201
    review_id = rev_res.json()["id"]

    pdf_res = client.get(f"/api/agent/reviews/{review_id}/report.pdf")
    assert pdf_res.status_code == 200
    assert pdf_res.headers["content-type"].startswith("application/pdf")
    assert pdf_res.content[:5] == b"%PDF-"

    pdf_doc = pymupdf.open(stream=pdf_res.content, filetype="pdf")
    assert len(pdf_doc) >= 1
    full_text = "\n".join(page.get_text("text") for page in pdf_doc)
    pdf_doc.close()
    assert "Studio Reviewer" in full_text
    assert "42 / 100" in full_text
    assert "SQL injection" in full_text

    # Missing review returns 404
    assert client.get("/api/agent/reviews/99999/report.pdf").status_code == 404


def test_fixed_code_extraction_handles_placeholders_unclosed_fences_and_fallback(setup_app):
    from app.core.code_reviewer_agent import parse_review_output

    # 1. Placeholder patched_code in JSON falls back to the real Markdown code block
    placeholder_reply = """## Issues Found
- Line 1: Hardcoded key.

## Fixed Code
```python
import os
API_KEY = os.environ["API_KEY"]
```

```json
{
  "verdict": "request_changes",
  "overall_score": 50,
  "summary": "Found hardcoded API key.",
  "findings": [{"file": "app.py", "line": 1, "severity": "high", "category": "security", "title": "Hardcoded key", "description": "Secret in code", "suggestion": "Use env var"}],
  "patched_code": "Complete fixed code here (required whenever any issue is found)"
}
```"""
    _, _, _, _, patch1, f1 = parse_review_output(placeholder_reply, hits=[], static_signals=[], default_file="app.py")
    assert 'os.environ["API_KEY"]' in patch1
    assert len(f1) == 1

    # 2. Unclosed trailing code block is still extracted cleanly
    unclosed_reply = """## Issues Found
- Line 2: SQL injection.

## Fixed Code
```python
def safe_query(conn, user):
    return conn.execute("SELECT * FROM users WHERE name = ?", (user,)).fetchall()
"""
    _, _, _, _, patch2, _ = parse_review_output(unclosed_reply, hits=[], static_signals=[], default_file="app.py")
    assert "SELECT * FROM users WHERE name = ?" in patch2

    # 3. Fallback fix pass runs when primary output has findings but no code block
    client, ollama, _anthropic = setup_app
    calls = {"n": 0}

    def two_stage_generate(prompt: str, model_name: str, **_kw) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return "## Issues Found\n- Line 1: Hardcoded API key.\n- Line 4: SQL injection."
        return '```python\nimport os\nAPI_KEY = os.getenv("API_KEY")\n```'

    ollama.generate = two_stage_generate
    res = client.post(
        "/api/agent/review",
        json={
            "code": 'API_KEY = "sk-1234567890abcdef"\nquery = "SELECT * FROM u WHERE a = " + x\n',
            "filename": "auth.py",
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert len(data["findings"]) >= 1
    assert 'os.getenv("API_KEY")' in data["patched_code"]
    assert calls["n"] == 2




