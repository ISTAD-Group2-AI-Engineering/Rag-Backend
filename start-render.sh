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

# Pull configured model(s) in the background so Render's HTTP port binds immediately.
# Supports comma-separated list in OLLAMA_AUTO_PULL_MODELS (default: 3 lightweight 2GB-safe models).
MODELS_RAW="${OLLAMA_AUTO_PULL_MODELS:-${OLLAMA_AUTO_PULL_MODEL:-gemma3:1b,qwen2.5:1.5b,qwen2.5:0.5b}}"
if [ -n "$MODELS_RAW" ]; then
  (
    IFS=',' read -ra MODEL_LIST <<< "$MODELS_RAW"
    for raw_model in "${MODEL_LIST[@]}"; do
      model="$(echo "$raw_model" | xargs)"
      [ -z "$model" ] && continue
      if ! ollama list 2>/dev/null | grep -q "^${model}"; then
        echo "[render] Pulling Ollama model '${model}' in background..."
        ollama pull "${model}" && echo "[render] Model '${model}' is ready." || echo "[render] Warning: failed to pull '${model}'."
      else
        echo "[render] Model '${model}' already present on disk."
      fi
    done
  ) &
fi

echo "[render] Starting FastAPI on port ${PORT:-8000}..."
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-8000}"
