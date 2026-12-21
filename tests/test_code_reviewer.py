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
    assert len(review["trace"]) == 6  # inspect, static_scan, rag_retrieval, llm_review, synthesis, self_verify
    assert review["trace"][-1]["step"] == "self_verify"
    assert review["trace"][-1]["status"] == "completed"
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


def test_self_verification_and_refinement_loop_sync_and_stream(setup_app):
    client, ollama, _anthropic = setup_app

    # Scenario 1: Multi-round self-correction loop
    # Pass 1 (initial review) returns a patch with a Python syntax error (PY_SYNTAX)
    # Round 1 refinement fixes syntax but still leaves SQL injection (SEC002)
    # Round 2 refinement fixes SQL injection -> verification passes with 0 blocking issues
    prompts_seen: list[str] = []

    def iterative_generate(prompt: str, model_name: str, **_kw) -> str:
        prompts_seen.append(prompt)
        call_num = len(prompts_seen)
        if call_num == 1:
            return """## Issues Found
- Line 2: SQL injection.

## Fixed Code
```python
def get_user(conn, name)
    return conn.execute("SELECT * FROM users WHERE name = '" + name + "'")
```"""
        if call_num == 2:
            # Verify AST syntax diagnostic was fed back into refinement round 1
            assert "PY_SYNTAX" in prompt
            return """```python
def get_user(conn, name):
    return conn.execute("SELECT * FROM users WHERE name = '" + name + "'")
```"""
        # Verify SEC002 SQL injection diagnostic was fed back into refinement round 2
        assert "SEC002" in prompt
        return """```python
def get_user(conn, name):
    return conn.execute("SELECT * FROM users WHERE name = ?", (name,)).fetchone()
```"""

    ollama.generate = iterative_generate
    res = client.post(
        "/api/agent/review",
        json={
            "code": "def get_user(conn, name):\n    return conn.execute(\"SELECT * FROM users WHERE name = '\" + name + \"'\")\n",
            "filename": "users.py",
            "max_verify_rounds": 2,
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert len(prompts_seen) == 3  # 1 initial review + 2 refinement iterations
    assert "WHERE name = ?" in data["patched_code"]
    step_names = [s["step"] for s in data["trace"]]
    assert "self_refine_1" in step_names
    assert "self_refine_2" in step_names
    assert step_names[-1] == "self_verify"
    assert "0 blocking issues after 2 refinement round(s)" in data["trace"][-1]["summary"]

    # Scenario 2: Max-rounds stop guard prevents infinite loops when patch remains flawed
    bad_calls = {"n": 0}

    def always_bad_generate(prompt: str, model_name: str, **_kw) -> str:
        bad_calls["n"] += 1
        return f'```python\nAPI_KEY = "sk-still-hardcoded-{bad_calls["n"]}-123456789"\n```'

    ollama.generate = always_bad_generate
    res_capped = client.post(
        "/api/agent/review",
        json={
            "code": 'API_KEY = "sk-live-secret-1234567890"\n',
            "filename": "secrets.py",
            "max_verify_rounds": 1,
        },
    )
    assert res_capped.status_code == 201
    capped_data = res_capped.json()
    assert bad_calls["n"] == 2  # 1 initial + 1 capped refinement round
    assert capped_data["trace"][-1]["step"] == "self_verify"
    assert "max reached" in capped_data["trace"][-1]["summary"]
    assert "SEC001" in capped_data["trace"][-1]["summary"]

    # Scenario 3: Disabling the loop (max_verify_rounds=0) skips verification with 1 LLM call
    skip_calls = {"n": 0}

    def single_bad_generate(prompt: str, model_name: str, **_kw) -> str:
        skip_calls["n"] += 1
        return '```python\nAPI_KEY = "sk-live-secret-999999999"\n```'

    ollama.generate = single_bad_generate
    res_skip = client.post(
        "/api/agent/review",
        json={
            "code": 'API_KEY = "sk-live-secret-1234567890"\n',
            "filename": "secrets.py",
            "max_verify_rounds": 0,
        },
    )
    assert res_skip.status_code == 201
    assert skip_calls["n"] == 1
    assert res_skip.json()["trace"][-1]["step"] == "self_verify"
    assert res_skip.json()["trace"][-1]["status"] == "skipped"

    # Scenario 4: Streaming review SSE emits self_refine_1 and self_verify steps live
    def bad_initial_stream(prompt: str, model_name: str, **_kw):
        yield '## Issues\n- Uses eval.\n\n## Fixed Code\n```python\ndef run(x):\n    return eval(x)\n```'

    def clean_refine_generate(prompt: str, model_name: str, **_kw) -> str:
        assert "SEC003" in prompt
        return "```python\nimport ast\ndef run(x):\n    return ast.literal_eval(x)\n```"

    ollama.stream_generate = bad_initial_stream
    ollama.generate = clean_refine_generate

    with client.stream(
        "POST",
        "/api/agent/review/stream",
        json={
            "code": "def run(x):\n    return eval(x)\n",
            "filename": "runner.py",
            "max_verify_rounds": 2,
        },
    ) as resp:
        assert resp.status_code == 200
        raw_sse = "".join(resp.iter_text())

    assert '"step": "self_refine_1"' in raw_sse
    assert '"step": "self_verify"' in raw_sse
    assert "ast.literal_eval(x)" in raw_sse


def test_tool_registry_json_schemas_and_pydantic_validation(setup_app):
    from app.core.review_tools import CodeReviewToolRegistry, ToolCallSpec

    client, _ollama, _anthropic = setup_app

    # FastAPI /api/agent/tools exposes all 5 Pydantic-backed JSON schemas
    tools_res = client.get("/api/agent/tools")
    assert tools_res.status_code == 200
    specs = tools_res.json()
    names = {s["name"] for s in specs}
    assert names == {
        "inspect_code_structure",
        "get_code_lines",
        "run_static_security_scan",
        "search_knowledge_base",
        "verify_patched_code",
    }
    for spec in specs:
        assert spec["input_schema"]["type"] == "object"
        assert spec["output_schema"]["type"] == "object"
        assert spec["anthropic_schema"]["name"] == spec["name"]
        assert "input_schema" in spec["anthropic_schema"]
        assert spec["ollama_schema"]["type"] == "function"
        assert spec["ollama_schema"]["function"]["name"] == spec["name"]

    # Capabilities report LangGraph framework + agent_loop + tools
    caps = client.get("/api/agent/capabilities").json()
    assert caps["agent_loop"]["framework"] == "langgraph"
    assert caps["agent_loop"]["pattern"] == "plan-thought-act-observe"
    assert caps["agent_loop"]["function_calling"] is True
    assert set(caps["tools"]) == names

    # FastAPI /api/agent/graph exposes the live compiled LangGraph StateGraph topology & Mermaid diagram
    graph_res = client.get("/api/agent/graph")
    assert graph_res.status_code == 200
    graph_data = graph_res.json()
    assert graph_data["framework"] == "langgraph"
    for expected_node in (
        "plan",
        "agent_act",
        "tool_observe",
        "finalize_stop",
        "verify_findings",
        "self_verify",
        "self_refine",
    ):
        assert expected_node in graph_data["nodes"]
    assert any(e["source"] == "agent_act" and e["target"] == "tool_observe" and e["conditional"] for e in graph_data["edges"])
    assert any(e["source"] == "self_verify" and e["target"] == "self_refine" and e["conditional"] for e in graph_data["edges"])
    assert "agent_act" in graph_data["mermaid"]
    assert "self_refine" in graph_data["mermaid"]

    # Direct Pydantic I/O validation checks
    reg = CodeReviewToolRegistry(
        files=[
            CodeFileInput(
                filename="demo.py",
                content='import sqlite3\ndef q(c, u):\n    return c.execute("SELECT * FROM t WHERE x = " + u)\n',
                language="python",
            )
        ],
        static_scanner=run_static_analysis,
        blocking_severities={"critical", "high", "medium"},
    )

    ok_rec = reg.execute(
        iteration=1,
        tool_call=ToolCallSpec(id="c1", name="inspect_code_structure", arguments={"filename": "demo.py"}),
    )
    assert ok_rec.ok is True
    assert ok_rec.output["language"] == "python"
    assert "q" in ok_rec.output["functions"]

    # Reject extra forbidden field via Pydantic ConfigDict(extra="forbid")
    bad_extra = reg.execute(
        iteration=1,
        tool_call=ToolCallSpec(
            id="c2",
            name="inspect_code_structure",
            arguments={"filename": "demo.py", "unexpected": True},
        ),
    )
    assert bad_extra.ok is False
    assert "Input validation failed" in bad_extra.error

    # Reject invalid literal / range
    bad_range = reg.execute(
        iteration=1,
        tool_call=ToolCallSpec(
            id="c3",
            name="get_code_lines",
            arguments={"filename": "demo.py", "start_line": 0, "end_line": 10},
        ),
    )
    assert bad_range.ok is False
    assert "Input validation failed" in bad_range.error

    # Reject unknown tool cleanly
    bad_tool = reg.execute(
        iteration=1,
        tool_call=ToolCallSpec(id="c4", name="nonexistent_tool", arguments={}),
    )
    assert bad_tool.ok is False
    assert "Unknown tool" in bad_tool.error


def test_plan_act_observe_function_calling_loop_ollama_and_claude(tmp_path: Path):
    from app.core.review_tools import ToolCallSpec, ToolChatResponse

    class ToolCallingOllama(FakeOllamaReviewer):
        def __init__(self):
            super().__init__()
            self.tool_turns = 0
            self.received_messages: list[list[dict]] = []

        def chat_with_tools(self, *, messages, tools, model_name=None, **_kw) -> ToolChatResponse:
            self.tool_turns += 1
            self.received_messages.append(list(messages))
            assert any(t["function"]["name"] == "run_static_security_scan" for t in tools)

            if self.tool_turns == 1:
                return ToolChatResponse(
                    text="Planning to inspect structure, scan security, and search guidelines.",
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallSpec(id="call_1", name="inspect_code_structure", arguments={"filename": "app/auth.py"}),
                        ToolCallSpec(id="call_2", name="run_static_security_scan", arguments={}),
                        ToolCallSpec(
                            id="call_3",
                            name="search_knowledge_base",
                            arguments={"query": "SQL injection parameterized query", "scope": "all", "top_k": 3},
                        ),
                    ],
                    assistant_message={
                        "role": "assistant",
                        "content": "Calling analysis tools.",
                        "tool_calls": [
                            {"id": "call_1", "function": {"name": "inspect_code_structure", "arguments": {"filename": "app/auth.py"}}},
                            {"id": "call_2", "function": {"name": "run_static_security_scan", "arguments": {}}},
                            {"id": "call_3", "function": {"name": "search_knowledge_base", "arguments": {"query": "SQL injection parameterized query", "scope": "all", "top_k": 3}}},
                        ],
                    },
                )
            if self.tool_turns == 2:
                # Verify observations were appended as role="tool" messages
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                assert len(tool_msgs) == 3
                assert "SEC002" in tool_msgs[1]["content"]
                # Verify proposed clean fix via verify_patched_code
                clean_patch = (
                    "def get_user(conn, username: str, cache: list | None = None):\n"
                    "    cache = cache if cache is not None else []\n"
                    "    return conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()"
                )
                return ToolChatResponse(
                    text="Verifying proposed fix.",
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallSpec(
                            id="call_4",
                            name="verify_patched_code",
                            arguments={"filename": "app/auth.py", "patched_code": clean_patch},
                        )
                    ],
                    assistant_message={
                        "role": "assistant",
                        "content": "Verifying fix.",
                        "tool_calls": [
                            {"id": "call_4", "function": {"name": "verify_patched_code", "arguments": {"filename": "app/auth.py", "patched_code": clean_patch}}}
                        ],
                    },
                )

            # Turn 3: verify observation showed passed=True, then stop with final structured review
            last_tool = [m for m in messages if m.get("role") == "tool"][-1]
            assert '"passed": true' in last_tool["content"].lower()
            return ToolChatResponse(
                text=STRUCTURED_REVIEW_REPLY,
                stop_reason="end_turn",
                tool_calls=[],
                assistant_message={"role": "assistant", "content": STRUCTURED_REVIEW_REPLY},
            )

    class ToolCallingClaude(FakeAnthropicClient):
        def __init__(self):
            super().__init__(configured=True)
            self.tool_turns = 0

        def chat_with_tools(self, *, messages, tools, model_name=None, system_prompt=None, **_kw) -> ToolChatResponse:
            self.tool_turns += 1
            assert any(t["name"] == "run_static_security_scan" for t in tools)
            if self.tool_turns == 1:
                return ToolChatResponse(
                    text="Scanning code with Claude tool_use.",
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallSpec(id="toolu_1", name="run_static_security_scan", arguments={}),
                    ],
                    assistant_message={
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "toolu_1", "name": "run_static_security_scan", "input": {}}
                        ],
                    },
                )
            # Confirm Anthropic tool_result block was sent back properly
            last_user = messages[-1]
            assert last_user["role"] == "user"
            assert last_user["content"][0]["type"] == "tool_result"
            assert last_user["content"][0]["tool_use_id"] == "toolu_1"
            return ToolChatResponse(
                text=STRUCTURED_REVIEW_REPLY,
                stop_reason="end_turn",
                tool_calls=[],
                assistant_message={"role": "assistant", "content": [{"type": "text", "text": STRUCTURED_REVIEW_REPLY}]},
            )

    ollama = ToolCallingOllama()
    anthropic = ToolCallingClaude()
    service = RAGService(
        settings=Settings(data_dir=tmp_path),
        ollama=ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=anthropic,
    )
    client = TestClient(create_app(service=service))

    # Upload a PDF security guideline so search_knowledge_base tool retrieves it
    pdf_bytes = make_pdf("Security Policy: Always use parameterized SQL queries to prevent SQL injection.")
    assert client.post(
        "/api/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    ).status_code == 201

    bad_code = (
        "def get_user(conn, username, cache=[]):\n"
        "    query = \"SELECT * FROM users WHERE username = '\" + username + \"'\"\n"
        "    return conn.execute(query).fetchone()\n"
    )

    # 1. Run Ollama native function-calling Plan-Act-Observe review
    res = client.post(
        "/api/agent/review",
        json={
            "code": bad_code,
            "filename": "app/auth.py",
            "provider": "ollama",
            "use_tool_calling": True,
            "min_score": 0.2,
        },
    )
    assert res.status_code == 201
    review = res.json()
    assert ollama.tool_turns == 3
    assert review["plan"] is not None
    assert "run_static_security_scan" in review["plan"]["available_tools"]
    assert len(review["tool_calls"]) == 4
    assert all(tc["ok"] for tc in review["tool_calls"])
    trace_steps = [s["step"] for s in review["trace"]]
    assert "plan" in trace_steps
    assert "thought_1" in trace_steps
    assert "act_1" in trace_steps
    assert "observe_1" in trace_steps
    assert trace_steps.index("thought_1") < trace_steps.index("act_1") < trace_steps.index("observe_1")
    thought_1_step = next(s for s in review["trace"] if s["step"] == "thought_1")
    assert thought_1_step["summary"].startswith("Thought:")
    assert "verify_findings" in trace_steps
    assert "self_verify" in trace_steps
    assert "already verified clean" in review["trace"][-1]["summary"]
    assert len(review["sources"]) >= 1
    assert "[Source 1: policy.pdf" in review["review_markdown"]

    # Saved review in SQLite preserves plan & tool_calls, and PDF report still renders
    fetched = client.get(f"/api/agent/reviews/{review['id']}").json()
    assert fetched["plan"]["code_language"] == "python"
    assert len(fetched["tool_calls"]) == 4
    pdf_resp = client.get(f"/api/agent/reviews/{review['id']}/report.pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content[:5] == b"%PDF-"

    # 2. Run Anthropic Claude native tool_use / tool_result loop via SSE streaming
    with client.stream(
        "POST",
        "/api/agent/review/stream",
        json={
            "code": bad_code,
            "filename": "app/auth.py",
            "provider": "anthropic",
            "use_tool_calling": True,
        },
    ) as stream_resp:
        assert stream_resp.status_code == 200
        raw_sse = "".join(stream_resp.iter_text())

    assert anthropic.tool_turns == 2
    assert '"step": "plan"' in raw_sse
    assert '"step": "thought_1"' in raw_sse
    assert '"step": "act_1"' in raw_sse
    assert '"step": "observe_1"' in raw_sse
    assert '"step": "verify_findings"' in raw_sse
    assert "event: done" in raw_sse


def test_controlled_agent_loop_stopping_conditions_and_fallback(tmp_path: Path):
    from app.core.llm import OllamaError
    from app.core.review_tools import ToolCallSpec, ToolChatResponse

    # Case A: Duplicate tool-call loop guard + max_iterations + fallback synthesis
    class LoopingOllama(FakeOllamaReviewer):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode
            self.chat_calls = 0

        def chat_with_tools(self, *, messages, tools, model_name=None, **_kw) -> ToolChatResponse:
            self.chat_calls += 1
            if self.mode == "unsupported":
                raise OllamaError(
                    "Ollama tool-chat error (HTTP 400): registry.ollama.ai/library/gemma3:1b does not support tools",
                    status_code=400,
                )
            if self.mode == "duplicate":
                return ToolChatResponse(
                    text="",
                    stop_reason="tool_use",
                    tool_calls=[
                        ToolCallSpec(id=f"dup_{self.chat_calls}", name="run_static_security_scan", arguments={})
                    ],
                    assistant_message={"role": "assistant", "content": ""},
                )
            # mode == "budget": emit distinct calls every turn until budget hits
            return ToolChatResponse(
                text="",
                stop_reason="tool_use",
                tool_calls=[
                    ToolCallSpec(
                        id=f"c_{self.chat_calls}_a",
                        name="get_code_lines",
                        arguments={"filename": "app.py", "start_line": self.chat_calls, "end_line": self.chat_calls + 1},
                    ),
                    ToolCallSpec(
                        id=f"c_{self.chat_calls}_b",
                        name="get_code_lines",
                        arguments={"filename": "app.py", "start_line": self.chat_calls + 2, "end_line": self.chat_calls + 3},
                    ),
                ],
                assistant_message={"role": "assistant", "content": ""},
            )

    # 1. Duplicate loop guard stops an infinite identical tool call loop cleanly
    dup_ollama = LoopingOllama("duplicate")
    svc_dup = RAGService(
        settings=Settings(data_dir=tmp_path / "dup"),
        ollama=dup_ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=FakeAnthropicClient(configured=False),
    )
    c_dup = TestClient(create_app(service=svc_dup))
    r_dup = c_dup.post(
        "/api/agent/review",
        json={"code": "def f(x):\n    return eval(x)\n", "filename": "app.py", "max_iterations": 6},
    )
    assert r_dup.status_code == 201
    dup_data = r_dup.json()
    assert dup_ollama.chat_calls == 3  # 1st executes, 2nd & 3rd duplicate -> guard triggers
    assert any("duplicate_loop_guard" in s["summary"] for s in dup_data["trace"])

    # 2. Tool call budget guard stops when max_tool_calls is reached
    bud_ollama = LoopingOllama("budget")
    svc_bud = RAGService(
        settings=Settings(data_dir=tmp_path / "bud"),
        ollama=bud_ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=FakeAnthropicClient(configured=False),
    )
    c_bud = TestClient(create_app(service=svc_bud))
    r_bud = c_bud.post(
        "/api/agent/review",
        json={
            "code": "a = 1\nb = 2\nc = 3\nd = 4\ne = 5\n",
            "filename": "app.py",
            "max_iterations": 5,
            "max_tool_calls": 1,
        },
    )
    assert r_bud.status_code == 201
    bud_data = r_bud.json()
    assert len(bud_data["tool_calls"]) == 1
    assert any("max_tool_calls_reached" in s["summary"] for s in bud_data["trace"])

    # 3. Model without native tool support (e.g. gemma3:1b) gracefully falls back to standard review
    unsup_ollama = LoopingOllama("unsupported")
    svc_unsup = RAGService(
        settings=Settings(data_dir=tmp_path / "unsup"),
        ollama=unsup_ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=FakeAnthropicClient(configured=False),
    )
    c_unsup = TestClient(create_app(service=svc_unsup))
    r_unsup = c_unsup.post(
        "/api/agent/review",
        json={"code": "def f(x):\n    return eval(x)\n", "filename": "app.py"},
    )
    assert r_unsup.status_code == 201
    assert r_unsup.json()["verdict"] == "request_changes"
    assert len(unsup_ollama.calls) == 1


def test_langgraph_self_verify_refine_conditional_edge_loop(tmp_path: Path):
    from app.core.review_tools import ToolChatResponse

    class BuggyThenCleanOllama(FakeOllamaReviewer):
        def __init__(self):
            super().__init__()
            self.refine_calls = 0

        def chat_with_tools(self, *, messages, tools, model_name=None, **_kw) -> ToolChatResponse:
            # Return a review whose initial patched_code still contains eval() (SEC003)
            reply = (
                "Thought: I will provide the review and a proposed fix.\n\n"
                "## Issues Found\n- Line 2: Dangerous eval().\n\n"
                "## Fixed Code\n```python\ndef run(x):\n    return eval(x)\n```"
            )
            return ToolChatResponse(
                text=reply,
                stop_reason="end_turn",
                tool_calls=[],
                assistant_message={"role": "assistant", "content": reply},
            )

        def generate(self, prompt: str, model_name: str, **_kw) -> str:
            self.refine_calls += 1
            assert "SEC003" in prompt
            return "```python\nimport ast\ndef run(x):\n    return ast.literal_eval(x)\n```"

    ollama = BuggyThenCleanOllama()
    svc = RAGService(
        settings=Settings(data_dir=tmp_path),
        ollama=ollama,
        embedder=FakeCodeEmbedder(),
        anthropic=FakeAnthropicClient(configured=False),
    )
    client = TestClient(create_app(service=svc))

    res = client.post(
        "/api/agent/review",
        json={
            "code": "def run(x):\n    return eval(x)\n",
            "filename": "runner.py",
            "max_verify_rounds": 2,
        },
    )
    assert res.status_code == 201
    data = res.json()
    assert ollama.refine_calls == 1
    assert "ast.literal_eval(x)" in data["patched_code"]
    steps = [s["step"] for s in data["trace"]]
    assert "plan" in steps
    assert "thought_1" in steps
    assert "verify_findings" in steps
    assert "self_refine_1" in steps
    assert steps[-1] == "self_verify"
    assert "0 blocking issues after 1 refinement round(s)" in data["trace"][-1]["summary"]







