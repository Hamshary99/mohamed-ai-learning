# ==============================================================================
# Stage 1: Builder — install Python runtime dependencies into an isolated venv
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# 1. Copy ONLY dependency metadata first so Docker caches pip install across code edits
COPY pyproject.toml ./

# 2. Install lean runtime RAG + API dependencies only (no dev tools, no PyTorch)
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install \
        "httpx>=0.27.0" \
        "pydantic>=2.7.0" \
        "pydantic-settings>=2.3.0" \
        "python-dotenv>=1.0.1" \
        "pyyaml>=6.0.1" \
        "langgraph>=0.2.0" \
        "qdrant-client>=1.11.0" \
        "fastapi>=0.115.0" \
        "uvicorn[standard]>=0.30.0"

# ==============================================================================
# Stage 2: Runtime — minimal non-root production image
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH="/app/src" \
    PORT=8000

WORKDIR /app

# 3. Create non-root user for security (least privilege)
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

# 4. Copy prebuilt virtualenv from Stage 1 (no pip/build artifacts left behind)
COPY --from=builder /opt/venv /opt/venv

# 5. Copy all application source packages in one clean layer
COPY src/ ./src/

# 6. Copy clean runtime corpus artifacts required by BM25 + ParentStore
COPY data/clean/chunks.jsonl ./data/clean/chunks.jsonl
COPY data/clean/parents.jsonl ./data/clean/parents.jsonl

# 7. Create writable log directory and hand ownership to non-root user
RUN mkdir -p /app/data/logs && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

# 8. Liveness probe against FastAPI /health (Python 3.11-safe quoting)
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; p = os.environ.get('PORT', '8000'); urllib.request.urlopen('http://127.0.0.1:' + p + '/health')" || exit 1

# 9. Shell form expands $PORT (8000 locally, 8080 on GCP Cloud Run)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
