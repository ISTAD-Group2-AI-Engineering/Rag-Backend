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
        R_AGENT["POST /api/agent/review/stream (SSE)\nGET /api/agent/tools · GET /api/agent/graph\nPOST /api/agent/github/fetch · GET .../report.pdf"]
    end

    subgraph CORE["Orchestrator & Workflows"]
        RAG["Document RAG Workflow (app/core/rag.py)\nAuto · Docs-only · General · 10-Chunk Overview"]
        AGENT["LangGraph Code Reviewer Agent (app/core/langgraph_reviewer.py)\nStateGraph: plan → agent_act (Thought + Function Calling)\n⇄ tool_observe (5 Pydantic Tools) → verify_findings\n→ self_verify ⇄ self_refine → END"]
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
    IN["Input\nSnippet / Files / GitHub"] --> P1["1. Inspect & Plan\nBuild ReviewPlan\nSet budgets & tools"]
    P1 --> P2["2. ACT (LLM Function Calling)\nOllama /api/chat or\nClaude tool_use"]
    P2 -->|"Tool calls requested\n(within budget & guards)"| P3["3. OBSERVE (Pydantic Tools)\ninspect_code · get_code_lines\nstatic_scan · search_kb · verify_patch"]
    P3 --> P2
    P2 -->|"end_turn or\nstop guard"| P4["4. Verify Findings & Citations\nMerge critical signals\nValidate [Source N: ...]"]
    P4 --> P5{"5. self_verify\nAST & security scan\non patched_code"}
    P5 -->|"Issues found\n(≤ max_verify_rounds)"| P6["self_refine_N\nFeed tool errors to LLM"]
    P6 --> P5
    P5 -->|"Verified clean\nor max rounds"| DB[("SQLite WAL +\nPlan & Tool Audit")]
    DB --> PDF["PyMuPDF A4\nPDF Report"]
```

---

## Key Features

- **Document & Slide RAG:** Upload single PDFs, batches, or entire folders (sanitized folder structure), detect presentation slides with visual PNG page previews, extract text, and query with strict `[Source N: file, page]` citation validation.
- **Bilingual English & Khmer:** Powered by `intfloat/multilingual-e5-small` embeddings and dedicated English / Khmer prompts (keeping code identifiers in English while explaining in natural Khmer).
- **LangGraph Code Reviewer Agent (`StateGraph` + Native LLM Function Calling):**
  - **Framework (`app/core/langgraph_reviewer.py`):** Built on **LangGraph `StateGraph`** with 7 explicit nodes (`plan`, `agent_act`, `tool_observe`, `finalize_stop`, `verify_findings`, `self_verify`, `self_refine`), conditional edge routers, live node-by-node SSE streaming (`compiled.stream(..., stream_mode="updates")`), and live graph inspection (`GET /api/agent/graph` with auto-generated Mermaid).
  - **5 Pydantic-Validated Code-Review Tools (`app/core/review_tools.py`):** `inspect_code_structure`, `get_code_lines`, `run_static_security_scan`, `search_knowledge_base`, and `verify_patched_code` — each with strict Pydantic v2 input/output validation and auto-generated Anthropic & Ollama JSON schemas (`GET /api/agent/tools`).
  - **Native Function Calling (Ollama & Claude):** Calls Ollama `/api/chat` (`tools` + `tool_calls`) and Anthropic `/v1/messages` (`tools` + `tool_use`/`tool_result`), with automatic graceful fallback for tiny models (e.g., `gemma3:1b`) that don't support native tool calling.
  - **Controlled ReAct Loop (`Plan → Thought → Act → Observe`) & Stopping Conditions:** Explicit `ReviewPlan`, `thought_N` / `act_N` / `observe_N` trace logging, `max_iterations` (default `5`), `max_tool_calls` (default `8`), and a consecutive duplicate tool-call loop guard.
  - **13 Deterministic Static Rules:** Python AST (`PY_SYNTAX`, `PY001–PY005`) + Cross-Language Security/Quality Regex (`SEC001–SEC007`, `QUAL001`).
  - **Dual-RAG Retrieval:** Searches both uploaded PDF coding standards and indexed project codebase files.
  - **Findings Verification & Self-Refinement Loop:** Validates `[Source N: ...]` citations, merges unaddressed critical/high static signals, and automatically re-runs Python AST & security checks on `patched_code` (looping up to `max_verify_rounds`, default `2`).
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
│   │   ├── langgraph_reviewer.py    # LangGraph StateGraph workflow (7 nodes, conditional edges, live streaming)
│   │   ├── llm.py                   # Ollama client (dynamic num_ctx, streaming, tool calling, cancellable pulls)
│   │   ├── models.py                # Shared dataclasses (Chunk, Hit, Answer)
│   │   ├── pdf_loader.py            # PDF/slide text extractor & PNG page renderer
│   │   ├── qdrant_store.py          # Qdrant vector store adapter
│   │   ├── rag.py                   # Auto / Strict RAG / General / Code Review chat planner
│   │   ├── report_pdf.py            # PyMuPDF A4 Code Review PDF report builder
│   │   ├── retrieval.py             # multilingual-e5-small embedder & local NumPy cosine VectorIndex
│   │   └── review_tools.py          # 5 Pydantic-validated code-review tools, JSON schemas & registry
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
| **Code Reviewer** | `GET /api/agent/capabilities` · `GET /api/agent/tools` · `GET /api/agent/graph` | Providers, RAG counts, tool JSON schemas & compiled LangGraph Mermaid graph |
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
| `CODE_REVIEW_MAX_ITERATIONS` | `5` | Max Plan–Act–Observe tool-calling iterations per review (`1–10`) |
| `CODE_REVIEW_MAX_TOOL_CALLS` | `8` | Max tool executions per review (`1–20`) |
| `CODE_REVIEW_MAX_VERIFY_ROUNDS` | `2` | Max self-verification & refinement loop rounds for generated `patched_code` (`0–3`) |
