#!/usr/bin/env bash
set -euo pipefail

export DATA_DIR="${DATA_DIR:-/app/data}"
export HF_HOME="${HF_HOME:-/app/data/hf_cache}"
export OLLAMA_MODELS="${OLLAMA_MODELS:-/app/data/ollama}"
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_BASE_URL="${OLLAMA_BASE_URL:-http://127.0.0.1:11434}"

mkdir -p "$DATA_DIR" "$HF_HOME" "$OLLAMA_MODELS"

echo "[render] Starting embedded Ollama server..."
ollama serve &

# Wait briefly for Ollama daemon to listen before starting FastAPI
for _ in $(seq 1 30); do
  if curl -fsS http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "[render] Ollama server is up."
    break
  fi
  sleep 1
done

# Pull default model in the background so Render's HTTP port binds immediately
MODEL_TO_PULL="${OLLAMA_AUTO_PULL_MODEL:-${DEFAULT_LLM:-gemma3:4b}}"
if [ -n "$MODEL_TO_PULL" ]; then
  (
    if ! ollama list 2>/dev/null | grep -q "^${MODEL_TO_PULL}"; then
      echo "[render] Pulling Ollama model '${MODEL_TO_PULL}' in background..."
      ollama pull "${MODEL_TO_PULL}" && echo "[render] Model '${MODEL_TO_PULL}' is ready." || echo "[render] Warning: failed to pull '${MODEL_TO_PULL}'."
    else
      echo "[render] Model '${MODEL_TO_PULL}' already present on disk."
    fi
  ) &
fi

echo "[render] Starting FastAPI on port ${PORT:-8000}..."
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
