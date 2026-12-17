"""Unit and integration tests for the FastAPI Ollama RAG backend."""
from __future__ import annotations

import json
from pathlib import Path

import pymupdf as fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app
from app.services.rag_service import RAGService, sanitize_filename


class FakeEmbedder:
    """Deterministic lightweight embedder for fast offline testing."""

    model_name = "fake-e5"

    def _embed(self, text: str) -> np.ndarray:
        vec = np.zeros(8, dtype=np.float32)
        lowered = text.lower()
        keywords = ["khmer", "cambodia", "rag", "policy", "leave", "ភ្នំពេញ", "កម្ពុជា", "university"]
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


class FakeOllamaClient:
    """Offline mock for OllamaClient."""

    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def list_installed_models(self) -> tuple[bool, list[str]]:
        return True, ["qwen2.5:3b", "custom-model:latest"]

    def pull_model(self, model_name: str) -> dict:
        return {"status": "success", "model": model_name}

    def stream_pull_model(self, model_name: str):
        yield {"status": "pulling manifest"}
        yield {"status": "downloading", "completed": 500, "total": 1000}
        yield {"status": "downloading", "completed": 1000, "total": 1000}
        yield {"status": "success"}

    def delete_model(self, model_name: str) -> None:
        return None

    def generate(self, prompt: str, model_name: str) -> str:
        self.calls.append((model_name, prompt))
        if "[Source 1:" in prompt:
            return "According to the document, leave policy allows 18 days [Source 1]."
        return "Hello! I am ready to help."

    def stream_generate(self, prompt: str, model_name: str):
        self.calls.append((model_name, prompt))
        for token in ["Streamed ", "answer ", "[Source 1]."]:
            yield token


def make_sample_pdf(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


@pytest.fixture()
def client(tmp_path: Path):
    settings = Settings(data_dir=tmp_path)
    service = RAGService(
        settings=settings,
        ollama=FakeOllamaClient(),
        embedder=FakeEmbedder(),
    )
    app = create_app(service=service)
    return TestClient(app)


def test_health_and_models(client: TestClient):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["ollama_reachable"] is True
    assert body["document_count"] == 0

    models_resp = client.get("/api/models")
    assert models_resp.status_code == 200
    models_data = models_resp.json()
    ids = {m["model_id"]: m["installed"] for m in models_data["models"]}
    assert ids["qwen2.5:3b"] is True
    assert ids["custom-model:latest"] is True


def test_sanitize_filename_prevents_traversal():
    assert sanitize_filename("../../etc/passwd.pdf") == "passwd.pdf"
    assert "/" not in sanitize_filename("foo/bar/report.pdf")
    assert sanitize_filename("ឯកសារ ខ្មែរ.pdf").endswith(".pdf")


def test_document_upload_validation_and_lifecycle(client: TestClient):
    # Reject non-PDF extension
    bad_ext = client.post(
        "/api/documents/upload",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    # Reject fake PDF (bad magic header)
    fake_pdf = client.post(
        "/api/documents/upload",
        files={"file": ("fake.pdf", b"not-a-pdf", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # Accept valid PDF
    pdf_bytes = make_sample_pdf("Company policy: annual leave in Cambodia is 18 days per year.")
    ok = client.post(
        "/api/documents/upload",
        files={"file": ("../../policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert ok.status_code == 201
    doc = ok.json()
    assert doc["filename"] == "policy.pdf"
    assert doc["page_count"] == 1
    assert doc["chunk_count"] >= 1
    assert doc["already_indexed"] is False

    # Re-uploading same PDF returns deduplicated record
    dup = client.post(
        "/api/documents/upload",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert dup.status_code == 201
    assert dup.json()["already_indexed"] is True

    # Delete document removes it cleanly
    delete_resp = client.delete(f"/api/documents/{doc['id']}")
    assert delete_resp.status_code == 204
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{doc['id']}").status_code == 404


def test_chat_rag_general_and_khmer_not_found(client: TestClient):
    # Strict RAG without documents returns localized Khmer not_found
    kh_resp = client.post(
        "/api/chat",
        json={
            "message": "តើគោលការណ៍ឈប់សម្រាកមានប៉ុន្មានថ្ងៃ?",
            "mode": "rag",
            "language": "km",
        },
    )
    assert kh_resp.status_code == 200
    kh_body = kh_resp.json()
    assert kh_body["assistant_message"]["answer_mode"] == "not_found"
    assert "ខ្ញុំមិនអាចរកឃើញ" in kh_body["assistant_message"]["content"]

    # Upload document and query in RAG mode
    pdf_bytes = make_sample_pdf("Company policy: annual leave in Cambodia is 18 days.")
    up = client.post(
        "/api/documents/upload",
        files={"file": ("hr_policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert up.status_code == 201

    rag_resp = client.post(
        "/api/chat",
        json={
            "message": "What is the leave policy in Cambodia?",
            "mode": "rag",
            "min_score": 0.5,
        },
    )
    assert rag_resp.status_code == 200
    rag_body = rag_resp.json()
    assert rag_body["assistant_message"]["answer_mode"] == "rag"
    assert len(rag_body["assistant_message"]["sources"]) == 1
    assert rag_body["assistant_message"]["sources"][0]["source"] == "hr_policy.pdf"

    # Feedback validation
    msg_id = rag_body["assistant_message"]["id"]
    assert client.post(f"/api/messages/{msg_id}/feedback", json={"value": 1}).status_code == 204
    assert client.post(f"/api/messages/{msg_id}/feedback", json={"value": 5}).status_code == 422


def test_chat_stream_sse_and_conversations(client: TestClient):
    pdf_bytes = make_sample_pdf("University RAG research in Cambodia.")
    client.post(
        "/api/documents/upload",
        files={"file": ("uni.pdf", pdf_bytes, "application/pdf")},
    )

    with client.stream(
        "POST",
        "/api/chat/stream",
        json={"message": "Tell me about university RAG", "mode": "auto", "min_score": 0.5},
    ) as resp:
        assert resp.status_code == 200
        raw = "".join(resp.iter_text())

    assert "event: meta" in raw
    assert "event: token" in raw
    assert "event: done" in raw

    convs = client.get("/api/conversations").json()
    assert len(convs) == 1
    conv_id = convs[0]["id"]

    renamed = client.patch(f"/api/conversations/{conv_id}", json={"title": "Renamed Chat"})
    assert renamed.status_code == 200
    assert renamed.json()["title"] == "Renamed Chat"

    msgs = client.get(f"/api/conversations/{conv_id}/messages").json()
    assert len(msgs) == 2
    assert msgs[1]["content"] == "Streamed answer [Source 1: uni.pdf, page 1]."

    assert client.delete(f"/api/conversations/{conv_id}").status_code == 204
    assert client.get(f"/api/conversations/{conv_id}/messages").status_code == 404


def test_multi_pdf_upload_preserves_old_files_and_supports_delete_and_overview(client: TestClient):
    # 1. Default model aligns with Rag Model (qwen2.5:7b)
    assert client.get("/api/health").json()["default_model"] == "qwen2.5:7b"

    # 2. Upload first single file
    pdf_a = make_sample_pdf("Cambodia leave policy grants 18 annual leave days.")
    res_a = client.post(
        "/api/documents/upload",
        files={"file": ("leave_policy.pdf", pdf_a, "application/pdf")},
    )
    assert res_a.status_code == 201
    doc_a = res_a.json()

    # 3. Upload multiple new files in one batch (plus 1 invalid file to verify partial resilience)
    pdf_b = make_sample_pdf("University guidelines for AI Engineering in Phnom Penh.")
    pdf_c = make_sample_pdf("Khmer language RAG evaluation benchmark notes.")
    batch_res = client.post(
        "/api/documents/upload-batch",
        files=[
            ("files", ("university.pdf", pdf_b, "application/pdf")),
            ("files", ("benchmark.pdf", pdf_c, "application/pdf")),
            ("files", ("bad.txt", b"plain text", "text/plain")),
        ],
    )
    assert batch_res.status_code == 201
    batch_body = batch_res.json()
    assert len(batch_body["uploaded"]) == 2
    assert len(batch_body["errors"]) == 1

    # Old file A + new files B and C are ALL still saved
    all_docs = client.get("/api/documents").json()
    assert {d["filename"] for d in all_docs} == {
        "leave_policy.pdf",
        "university.pdf",
        "benchmark.pdf",
    }

    # 4. Overview summary query (Khmer) returns sources from saved documents
    summary_res = client.post(
        "/api/chat",
        json={"message": "សូមសង្ខេបឯកសារនេះ", "mode": "rag", "language": "km"},
    )
    assert summary_res.status_code == 200
    assert summary_res.json()["assistant_message"]["answer_mode"] == "rag"
    assert len(summary_res.json()["assistant_message"]["sources"]) == 3

    # 5. Delete middle document; old & remaining documents stay saved and searchable
    doc_b_id = next(d["id"] for d in all_docs if d["filename"] == "university.pdf")
    assert client.delete(f"/api/documents/{doc_b_id}").status_code == 204
    remaining_docs = client.get("/api/documents").json()
    assert {d["filename"] for d in remaining_docs} == {"leave_policy.pdf", "benchmark.pdf"}
    assert client.get("/api/health").json()["document_count"] == 2

    # Confirm doc_a is still searchable after deleting doc_b
    still_there = client.post(
        "/api/chat",
        json={"message": "What is the Cambodia leave policy?", "mode": "rag", "min_score": 0.5},
    )
    assert still_there.status_code == 200
    sources = still_there.json()["assistant_message"]["sources"]
    assert any(s["source"] == "leave_policy.pdf" for s in sources)
    assert all(s["source"] != "university.pdf" for s in sources)


def test_folder_upload_stores_sanitized_folder_name(client: TestClient):
    pdf_1 = make_sample_pdf("Lecture 1: Cambodia AI policy overview.")
    pdf_2 = make_sample_pdf("Lecture 2: Khmer RAG architecture.")
    resp = client.post(
        "/api/documents/upload-batch",
        files=[
            ("files", ("lecture1.pdf", pdf_1, "application/pdf")),
            ("files", ("lecture2.pdf", pdf_2, "application/pdf")),
        ],
        data={"folder_names": ["../AI Course/Week 1", "AI Course/Week 2"]},
    )
    assert resp.status_code == 201
    uploaded = resp.json()["uploaded"]
    assert len(uploaded) == 2
    assert uploaded[0]["folder_name"] == "AI Course/Week 1"
    assert uploaded[1]["folder_name"] == "AI Course/Week 2"
    assert ".." not in uploaded[0]["folder_name"]

    # Scoped chat restricting retrieval to only lecture2.pdf
    scoped = client.post(
        "/api/chat",
        json={
            "message": "Summarize this document",
            "mode": "rag",
            "doc_ids": [uploaded[1]["id"]],
        },
    )
    assert scoped.status_code == 200
    sources = scoped.json()["assistant_message"]["sources"]
    assert len(sources) == 1
    assert "lecture2.pdf" in sources[0]["source"]

    # Document text viewer endpoint returns per-page extracted text
    content_res = client.get(f"/api/documents/{uploaded[0]['id']}/content")
    assert content_res.status_code == 200
    content_body = content_res.json()
    assert content_body["filename"] == "lecture1.pdf"
    assert content_body["folder_name"] == "AI Course/Week 1"
    assert len(content_body["pages"]) == 1
    assert "Cambodia AI policy overview" in content_body["pages"][0]["text"]

    assert client.get("/api/documents/99999/content").status_code == 404


def test_slide_pdf_detection_and_page_image_preview(client: TestClient):
    # Create a 2-slide landscape presentation PDF (16:9 ratio: 960 x 540 pt)
    doc = fitz.open()
    slide1 = doc.new_page(width=960, height=540)
    slide1.insert_text((72, 100), "Slide 1: Security Patterns Overview")
    slide2 = doc.new_page(width=960, height=540)
    slide2.insert_text((72, 100), "Slide 2: Authentication and Access Control")
    slide_bytes = doc.tobytes()
    doc.close()

    up = client.post(
        "/api/documents/upload",
        files={"file": ("security_slides.pdf", slide_bytes, "application/pdf")},
    )
    assert up.status_code == 201
    doc_id = up.json()["id"]

    content = client.get(f"/api/documents/{doc_id}/content")
    assert content.status_code == 200
    body = content.json()
    assert body["is_slide"] is True
    assert body["has_pdf_file"] is True
    assert len(body["pages"]) == 2
    assert "Security Patterns Overview" in body["pages"][0]["text"]

    # Visual slide PNG endpoint returns valid PNG bytes
    img = client.get(f"/api/documents/{doc_id}/pages/1/image")
    assert img.status_code == 200
    assert img.headers["content-type"] == "image/png"
    assert img.content.startswith(b"\x89PNG")

    # Out-of-range slide returns 404
    assert client.get(f"/api/documents/{doc_id}/pages/99/image").status_code == 404
    assert client.get(f"/api/documents/{doc_id}/pages/0/image").status_code == 400


def test_rag_app_prompt_and_citation_validation():
    from app.core.llm import OllamaError, build_prompt, validate_citations
    from app.core.models import Chunk, Hit

    hits = [Hit(Chunk("manual.pdf", page=2, chunk_id=0, text="Local inference details."), 0.91)]

    # Prompt matches Rag Model/Rag-app rules
    prompt = build_prompt("What does this say, and how does RAG work generally?", hits)
    assert "For mixed questions, separate what the document says" in prompt
    assert "[Source 1: manual.pdf, page 2]" in prompt

    overview_prompt = build_prompt("Summarize this document", hits, overview=True)
    assert "may be a sample, not the entire document" in overview_prompt

    empty_prompt = build_prompt("What is photosynthesis?", [])
    assert "No relevant document passages were retrieved." in empty_prompt
    assert "answer directly from general knowledge" in empty_prompt

    # Citation expansion & strict validation
    assert (
        validate_citations("Supported claim [Source 1].", hits)
        == "Supported claim [Source 1: manual.pdf, page 2]."
    )
    with pytest.raises(OllamaError, match="not in the retrieved passages"):
        validate_citations("Bad [Source 2].", hits, strict=True)
    with pytest.raises(OllamaError, match="incorrect document or page"):
        validate_citations("Wrong [Source 1: other.pdf, page 9].", hits, strict=True)


def test_background_model_pull_status_and_delete(client: TestClient):
    import time

    # Reject invalid model tag
    bad = client.post("/api/models/pull", json={"model": "bad model; rm -rf /"})
    assert bad.status_code == 400

    # Start background pull returns 202 immediately
    start = client.post("/api/models/pull", json={"model": "gemma3:1b"})
    assert start.status_code == 202
    assert start.json()["model"] == "gemma3:1b"

    # Poll until background worker finishes
    final_job = None
    for _ in range(20):
        jobs = client.get("/api/models/pull/status").json()
        match = next((j for j in jobs if j["model"] == "gemma3:1b"), None)
        if match and match["state"] == "done":
            final_job = match
            break
        time.sleep(0.05)
    assert final_job is not None
    assert final_job["percent"] == 100.0

    # Delete model succeeds and rejects invalid names
    assert client.delete("/api/models/gemma3:1b").status_code == 204
    assert client.delete("/api/models/bad%20name").status_code == 400


def test_cancel_background_model_pull(tmp_path: Path):
    import threading
    import time

    started_evt = threading.Event()
    closed_evt = threading.Event()

    class SlowPullOllama(FakeOllamaClient):
        def stream_pull_model(self, model_name: str, cancel_event=None, register_closer=None):
            if register_closer:
                register_closer(closed_evt.set)
            yield {"status": "downloading", "completed": 100, "total": 1000}
            started_evt.set()
            for _ in range(100):
                if cancel_event and cancel_event.is_set():
                    return
                time.sleep(0.02)
            yield {"status": "success", "completed": 1000, "total": 1000}

    service = RAGService(
        settings=Settings(data_dir=tmp_path),
        ollama=SlowPullOllama(),
        embedder=FakeEmbedder(),
    )
    local_client = TestClient(create_app(service=service))

    # Cancelling a non-existent pull returns 404; invalid name returns 400
    assert local_client.post("/api/models/pull/cancel", json={"model": "unknown:1b"}).status_code == 404
    assert local_client.post("/api/models/pull/cancel", json={"model": "bad name!"}).status_code == 400

    start = local_client.post("/api/models/pull", json={"model": "qwen2.5:3b"})
    assert start.status_code == 202
    assert started_evt.wait(timeout=2.0)

    cancel_res = local_client.post("/api/models/pull/cancel", json={"model": "qwen2.5:3b"})
    assert cancel_res.status_code == 200
    body = cancel_res.json()
    assert body["model"] == "qwen2.5:3b"
    assert body["state"] == "cancelled"
    assert closed_evt.wait(timeout=1.0)

    # Ensure background thread settles as cancelled (never flips to done/error)
    time.sleep(0.1)
    jobs = local_client.get("/api/models/pull/status").json()
    match = next((j for j in jobs if j["model"] == "qwen2.5:3b"), None)
    assert match is not None
    assert match["state"] == "cancelled"







