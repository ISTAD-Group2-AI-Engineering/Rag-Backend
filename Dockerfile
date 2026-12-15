FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/hf_cache \
    DATA_DIR=/app/data

WORKDIR /app

# Install minimal runtime packages, curl for healthcheck, and Tesseract OCR (English + Khmer) for image-based PDF slides
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    tesseract-ocr \
    tesseract-ocr-khm \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
# Install lightweight CPU-only PyTorch first (~180 MB vs ~3.5 GB CUDA wheels) for fast builds
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch \
    && pip install -r requirements.txt

COPY app ./app

# Create non-root user and writable data/cache directories
RUN useradd --create-home --shell /bin/bash appuser \
    && mkdir -p /app/data /app/hf_cache \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/api/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
