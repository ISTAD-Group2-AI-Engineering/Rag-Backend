# Studio Reviewer — Backend (RAG + Code Reviewer Agent)

Bilingual (**English & Khmer**) FastAPI backend powering **Studio Reviewer**: a Document RAG assistant (PDFs & Slide Decks) and a 6-step **Code Reviewer Agent** with static AST/Regex pre-scanning, Dual-RAG retrieval, live SSE streaming, guaranteed Fixed Code generation, GitHub repo import, and PyMuPDF A4 PDF reporting.

- **Frontend Live App:** `https://studioreviewer.vercel.app/`
- **Backend Live API:** `https://rag-backend-tob1.onrender.com`
- **Frontend Repo:** `https://github.com/ISTAD-Group2-AI-Engineering/Rag-Frontend`

---

## System Architecture

```mermaid
flowchart TB
    FE["Next.js Frontend (Vercel / Local)\nChat · Documents · Code Reviewer Studio"]

    subgraph API["FastAPI Gateway (app/main.py)"]
        R_CHAT["POST /api/chat/stream (SSE)\nGET/POST/DELETE /api/conversations"]
        R_DOCS["POST /api/documents/upload(-batch)\nGET /api/documents/{id}/content & /pages/{n}/image"]
        R_MODELS["GET /api/models · POST /api/models/pull\nPOST /api/models/pull/cancel · DELETE /api/models/{name}"]
        R_AGENT["POST /api/agent/review/stream (SSE)\nPOST /api/agent/github/fetch · GET .../report.pdf"]
    end

    subgraph CORE["Orchestrator & Workflows"]
        RAG["Document RAG Workflow (app/core/rag.py)\nAuto · Docs-only · General · 10-Chunk Overview"]
        AGENT["6-Step Code Reviewer Agent (app/core/code_reviewer_agent.py)\n1. parse_input → 2. static_analysis (AST + Regex)\n3. dual_rag → 4. prompt_assembly (EN/KM)\n5. llm_review (SSE) → 6. synthesis + 2nd-Pass Fix Fallback"]
        LOADERS["Loaders & Builders\npdf_loader · code_loader · github_loader (SSRF Guard) · report_pdf"]
    end

    subgraph ENGINES["Embeddings, Vector DB & LLMs"]
        EMB["intfloat/multilingual-e5-small\n(384-dim English + Khmer)"]
        VDB["Vector Store\nQdrant (Docker) / Local Index (Render)\ndoc_type='pdf' + doc_type='code'"]
        LLM["Ollama (Local/Docker)\ngemma3:1b · qwen2.5 · gemma3:4b\ndynamic num_ctx · keep_alive=30m"]
        CLAUDE["Anthropic Claude (Optional)\nvia ANTHROPIC_API_KEY"]
    end

    DB[("SQLite WAL (data/rag_history.db)\nconversations · messages\ndocuments · code_reviews")]

    FE -->|"HTTPS + SSE"| API
    R_CHAT --> RAG
    R_DOCS --> LOADERS
    R_AGENT --> AGENT
    R_AGENT --> LOADERS
    R_MODELS --> LLM

    LOADERS --> EMB --> VDB
    RAG --> EMB
    AGENT --> EMB
    RAG --> LLM
    AGENT --> LLM
    AGENT -.-> CLAUDE
    RAG --> DB
    AGENT --> DB
```

---

## Code Reviewer Agent Execution Flow

```mermaid
flowchart LR
    IN["Input\nSnippet / Folder / GitHub"] --> P1["1. parse_input\n35+ langs · Diff parser"]
    P1 --> P2["2. static_analysis\nPython AST + Regex\n13 built-in rules"]
    P2 --> P3["3. dual_rag\nSearch PDF Guidelines\n+ Indexed Codebase"]
    P3 --> P4["4. prompt_assembly\nEN / 100% Khmer prompt\n+ Line numbers + Citations"]
    P4 --> P5["5. llm_review\nLive SSE token stream\nOllama / Claude"]
    P5 --> P6["6. synthesis + fix guard\nScore · Validate cites\n2nd-pass Fix if empty"]
    P6 --> DB[("SQLite WAL +\nRecent Chats")]
    DB --> PDF["PyMuPDF A4\nPDF Report"]
```

---

## Key Features

- **Document & Slide RAG:** Upload single PDFs, batches, or entire folders (sanitized folder structure), detect presentation slides with visual PNG page previews, extract text, and query with strict `[Source N: file, page]` citation validation.
- **Bilingual English & Khmer:** Powered by `intfloat/multilingual-e5-small` embeddings and dedicated English / Khmer prompts (keeping code identifiers in English while explaining in natural Khmer).
- **6-Step Code Reviewer Agent:**
  - **13 Deterministic Static Rules:** Python AST (`PY_SYNTAX`, `PY001–PY004`) + Cross-Language Security/Quality Regex (`SEC001–SEC007`, `QUAL001`).
  - **Dual-RAG Retrieval:** Searches both uploaded PDF coding standards and indexed project codebase files.
  - **2-Stage Fixed Code Guarantee:** Filters placeholders, recovers unclosed code fences, and triggers an automatic 1-shot fallback fix pass whenever issues exist and `patched_code` is empty.
  - **SSRF-Guarded GitHub Importer:** Strict `github.com`-only URL allowlist (max 15 files, 60 KB/file).
  - **PyMuPDF A4 PDF Reports:** Downloads executive score, severity-coded findings, citations, Fixed Code, and agent trace.
- **Ollama Model Management:** Pull models in the background with live progress polling, cancel active downloads (`POST /api/models/pull/cancel`), and delete models directly from the UI.
- **Fast CPU Inference Tuning:** Dynamic `num_ctx` (`2048–8192`), `keep_alive: "30m"`, default `chat_num_predict: 768`, and 10-chunk overview sampling.

---

## Project Structure

```text
backend/
├── app/
│   ├── config.py                    # Environment-driven settings & curated Ollama models
│   ├── db.py                        # SQLite WAL persistence (conversations, messages, documents, code_reviews)
│   ├── main.py                      # FastAPI app & all REST / SSE routes
│   ├── schemas.py                   # Pydantic v2 request/response schemas
│   ├── core/
│   │   ├── chunking.py              # Text chunking with overlap
│   │   ├── claude_client.py         # Optional Anthropic Claude client
│   │   ├── code_loader.py           # 35+ language detector, diff parser & line-preserving chunker
│   │   ├── code_reviewer_agent.py   # 6-step Code Reviewer Agent + 13 AST/Regex rules + 2nd-pass Fixer
│   │   ├── github_loader.py         # SSRF-guarded GitHub repository/file fetcher
│   │   ├── llm.py                   # Ollama client (dynamic num_ctx, streaming, cancellable pulls)
│   │   ├── models.py                # Shared dataclasses (Chunk, Hit, Answer)
│   │   ├── pdf_loader.py            # PDF/slide text extractor & PNG page renderer
│   │   ├── qdrant_store.py          # Qdrant vector store adapter
│   │   ├── rag.py                   # Auto / Strict RAG / General / Code Review chat planner
│   │   ├── report_pdf.py            # PyMuPDF A4 Code Review PDF report builder
│   │   └── retrieval.py             # multilingual-e5-small embedder & local NumPy cosine VectorIndex
│   └── services/
│       ├── code_review_service.py   # Sync & SSE streaming Code Review orchestration + chat linkage
│       └── rag_service.py           # Documents, conversations, chat SSE & background Ollama model pulls
├── tests/
│   ├── test_api.py                  # RAG, uploads, slides, chat SSE, model pull/cancel/delete tests
│   └── test_code_reviewer.py        # Static analysis, Dual-RAG, GitHub SSRF, PDF report & fix fallback tests
├── Dockerfile                       # Production container (FastAPI + embeddings)
├── docker-compose.yml               # Local stack: Ollama + Qdrant + FastAPI Backend (project name: rag)
└── requirements.txt
```

---

## Main API Endpoints

| Group | Method & Path | Description |
| :--- | :--- | :--- |
| **System** | `GET /api/health` | Ollama status, installed models, Vector DB type, document & chunk counts |
| **Models** | `GET /api/models` | Curated + installed Ollama models |
| **Models** | `POST /api/models/pull` · `GET /api/models/pull/status` · `POST /api/models/pull/cancel` · `DELETE /api/models/{name}` | Background pull, live progress, cancel active download, and delete model |
| **Documents** | `GET /api/documents` · `POST /api/documents/upload(-batch)` · `DELETE /api/documents/{id}` | Manage uploaded PDFs & folders |
| **Documents** | `GET /api/documents/{id}/content` · `GET /api/documents/{id}/pages/{n}/image` | Full extracted text & PNG slide previews |
| **Chat** | `POST /api/chat/stream` · `POST /api/chat` | SSE streaming / sync chat (`auto`, `rag`, `general`, `code_review`) |
| **Codebase RAG** | `POST /api/codebase/upload(-batch)` | Index source code files (`doc_type="code"`) for Dual-RAG |
| **Code Reviewer** | `GET /api/agent/capabilities` | Providers, RAG counts, focus & strictness metadata |
| **Code Reviewer** | `POST /api/agent/review/stream` · `POST /api/agent/review` · `POST /api/agent/review/upload` | SSE streaming / sync / multipart code review |
| **Code Reviewer** | `POST /api/agent/github/fetch` | SSRF-guarded public GitHub repo code import |
| **Code Reviewer** | `GET /api/agent/reviews` · `GET/DELETE /api/agent/reviews/{id}` · `GET /api/agent/reviews/{id}/report.pdf` | Saved review history & downloadable A4 PDF report |

---

## Quick Start

### Option 1: Docker Compose (Recommended — FastAPI + Ollama + Qdrant)

```bash
docker compose up -d --build
docker compose exec ollama ollama pull gemma3:1b
```

Backend runs at `http://localhost:8000` (Swagger UI at `http://localhost:8000/docs`).

### Option 2: Local Python (Python 3.12+)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

### Run Tests

```bash
pytest -v tests/
```

---

## Key Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL (`http://ollama:11434` in Docker Compose) |
| `DEFAULT_LLM` | `qwen2.5:7b` | Default Ollama model (`gemma3:1b` recommended for CPU cloud deploys) |
| `OLLAMA_NUM_CTX` | `8192` | Max context ceiling (sized dynamically per prompt from `2048` up to ceiling) |
| `OLLAMA_KEEP_ALIVE` | `30m` | Keeps model loaded in RAM between requests |
| `OLLAMA_CHAT_NUM_PREDICT` | `768` | Default chat token cap |
| `EMBEDDING_MODEL` | `intfloat/multilingual-e5-small` | Bilingual EN/KM embedding model |
| `QDRANT_URL` | *(empty = Local Index)* | Qdrant URL (`http://qdrant:6333` in Docker Compose) |
| `CORS_ORIGINS` | `localhost:3000,studioreviewer.vercel.app` | Comma-separated allowed frontend origins |
| `ANTHROPIC_API_KEY` | *(optional)* | Enables optional Claude provider in Code Reviewer |
| `GITHUB_TOKEN` | *(optional)* | Increases GitHub API rate limit for repo imports |
