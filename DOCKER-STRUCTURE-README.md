# Docker Structure & Dockerfile Order — NEOMA RAG Service

## 1. What Is It & Why Does Layer Order Matter?

A Docker image is built as a read-only stack of cached filesystem layers. Each instruction (`FROM`, `RUN`, `COPY`) adds a new layer on top of the previous one. When rebuilding an image, Docker reuses cached layers from top to bottom until it hits the first instruction whose inputs changed — at which point **that layer and every single layer below it rebuild from scratch**.

The mental model is a stack of clear overhead projector sheets: changing the bottom sheet forces reprinting the entire stack, while changing only the top sheet leaves every lower sheet intact.

### The Golden Rule of Dockerfile Order
Order instructions from **least frequently changing** (top) to **most frequently changing** (bottom):

1. Base image (`FROM python:3.11-slim`) — almost never changes.
2. System packages & build tools (only in the `builder` stage) — rarely changes.
3. Dependency manifest (`COPY pyproject.toml ./`) and `pip install` — changes only when adding or upgrading packages.
4. Application source code (`COPY api/ graph/ models/ retrieval/ ...`) — changes on every code edit.
5. Runtime user, port, healthcheck, and entrypoint (`USER`, `EXPOSE`, `HEALTHCHECK`, `CMD`) — metadata / startup layer.

If I accidentally put `COPY . .` *before* `pip install`, editing a single comment in `api/routes.py` invalidates the cache and forces Docker to re-download and reinstall FastAPI, LangGraph, and Qdrant Client on every build.

---

## 2. How Our NEOMA RAG Docker Structure Works

Containerizing `neoma-rag-service` cleanly requires **three coordinated files** inside `neoma-rag-service/`:

```text
  neoma-rag-service/
  ├── .dockerignore         # Blocks secrets (.env), .venv/, raw data, tests, caches
  ├── Dockerfile            # 2-stage build: [builder] -> [runtime] (zero PyTorch)
  └── docker-compose.yaml   # Local stack: FastAPI (api) + Qdrant (qdrant) + volume
```

### Multi-Stage Build Flow (`builder` -> `runtime`)

```text
  STAGE 1: builder (python:3.11-slim)
  ┌────────────────────────────────────────────────────────┐
  │ 1. Copy ONLY pyproject.toml                            │
  │ 2. Create isolated /opt/venv                           │
  │ 3. pip install --no-cache-dir ".[rag,api]"             │
  │    (build caches & pip temp files stay in Stage 1)     │
  └──────────────────────────┬─────────────────────────────┘
                             │ COPY --from=builder /opt/venv
                             ▼
  STAGE 2: runtime (python:3.11-slim)
  ┌────────────────────────────────────────────────────────┐
  │ 1. Set PYTHONDONTWRITEBYTECODE=1, PYTHONUNBUFFERED=1   │
  │ 2. Add /opt/venv/bin to PATH                           │
  │ 3. Create non-root user (appuser)                      │
  │ 4. Copy compiled /opt/venv from Stage 1                │
  │ 5. Copy app code (api, graph, models, retrieval, ...)  │
  │    + clean BM25/Parent artifacts (chunks & parents)    │
  │ 6. Switch to USER appuser, EXPOSE 8000, HEALTHCHECK    │
  │ 7. CMD: uvicorn api.main:app --host 0.0.0.0 --port $P  │
  └────────────────────────────────────────────────────────┘
```

### Why Every Piece Exists in Our Project

1. **`.dockerignore` (Security & Build Speed):**
   - Never copy `.env` into an image — anyone with image pull access can read baked secrets (`docker history` or `docker run sh`). Secrets are injected at runtime via `env_file` locally and GCP Secret Manager on Cloud Run.
   - Exclude `.venv/`, `data/raw/`, `data/logs/`, `.git/`, `.pytest_cache/`, `.ruff_cache/`, and `tests/` so the build context stays a few megabytes instead of hundreds.
2. **Isolated `/opt/venv` Transfer Across Stages:**
   - Installing packages into `/opt/venv` inside `builder` and copying that single directory into `runtime` guarantees zero leftover compilers, pip cache, or build artifacts in the final production image.
3. **Zero PyTorch Footprint:**
   - Because embeddings (`@cf/baai/bge-m3`), reranking (`@cf/baai/bge-reranker-base`), and chat LLMs run via plain `httpx` cloud APIs, we install only `.[rag,api]` (no `torch`, no `sentence-transformers`, no Playwright). Image size stays around ~250–350 MB instead of 3–6 GB, cutting GCP Cloud Run cold starts drastically.
4. **Runtime Data Artifacts (`chunks.jsonl` & `parents.jsonl`):**
   - Our Hybrid Retriever builds the in-memory BM25 index from `data/clean/chunks.jsonl` and expands child hits via `data/clean/parents.jsonl`. Including those two compact clean files (while excluding `data/raw/`) lets the container boot self-contained immediately; for larger corpora later, they can be pulled from Cloud Storage at startup.
5. **Cloud Run `PORT` Contract & Non-Root User:**
   - Local development binds port `8000`, while GCP Cloud Run injects `PORT=8080`. Using `${PORT:-8000}` in the startup command lets the exact same image run seamlessly both locally and on Cloud Run.
   - Switching to `USER appuser` prevents container-escape escalation if a dependency is ever compromised.
6. **Docker Compose Networking (`qdrant` vs. `127.0.0.1`):**
   - Inside a container, `127.0.0.1` means *that container itself*, not the host machine or sibling containers. In `docker-compose.yaml`, the `api` container reaches the local Qdrant container via Docker's internal DNS (`QDRANT_URL=http://qdrant:6333`), while `QDRANT_CLUSTER_ENDPOINT` + `QDRANT_API_KEY` automatically takes precedence when connecting to Qdrant Cloud.

---

## 3. Trade-Offs & Comparisons (When to Use What)

| Decision | Option A (Chosen) | Option B (Alternative) | Why Option A Wins Here |
| :--- | :--- | :--- | :--- |
| **Build Pattern** | **Multi-stage (`builder` + `runtime`)** | Single-stage Dockerfile | Strips build tools & pip cache out of the deployed image; smaller attack surface and faster Cloud Run pulls. |
| **Base Image** | **`python:3.11-slim` (Debian glibc)** | `python:3.11-alpine` (musl) | Python binary wheels (`pydantic-core`, `orjson`, `httptools`, `grpcio`) target `glibc`. Alpine forces slow C/Rust source compilation and subtle runtime bugs. |
| **Secret Handling** | **Runtime env vars / GCP Secret Manager** | `COPY .env .` inside image | Baking `.env` leaks API keys permanently into image layers; runtime injection lets one immutable image run across dev, staging, and prod. |
| **Container User** | **Non-root (`appuser`)** | Default `root` | Principle of least privilege; standard production & security audit requirement. |
| **Install Target** | **`pip install ".[rag,api]"`** | Full dev + ingestion extras | Production serving does not need `pytest`, `ruff`, `trafilatura`, or `pymupdf` (crawler/ingestion runs as a separate job in Step 27). |
| **Clean JSONL Files** | **Bake `chunks.jsonl` + `parents.jsonl`** | Fetch from GCS on startup | At ~10 MB total for 241 NEOMA docs, baking them eliminates startup network failure and keeps Cloud Run cold starts fast. For GB-scale corpora, fetch from GCS instead. |

---

## 4. Production Code Reference (Target Step 24 Files)

### A. `.dockerignore`
```dockerignore
# Secrets & local environments (NEVER bake into image)
.env
.venv/
venv/
__pycache__/
*.py[cod]

# Git, tests, linters & editor metadata
.git/
.gitignore
.github/
.pytest_cache/
.ruff_cache/
tests/
eval/results/

# Large raw/log artifacts not needed to serve /chat
data/raw/
data/logs/
*.pptx
*.xlsx
*.pdf
```

### B. Multi-Stage `Dockerfile` (Exact Layer Order)
```dockerfile
# ==============================================================================
# Stage 1: Builder — install Python dependencies into an isolated venv
# ==============================================================================
FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

# 1. Copy ONLY dependency metadata first so Docker caches pip install across code edits
COPY pyproject.toml ./

# 2. Install only runtime RAG + API dependencies (no dev tools, no PyTorch)
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install \
        httpx pydantic pydantic-settings python-dotenv pyyaml \
        langgraph qdrant-client fastapi "uvicorn[standard]"

# ==============================================================================
# Stage 2: Runtime — minimal non-root production image
# ==============================================================================
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=8000

WORKDIR /app

# 3. Create non-root user for security
RUN groupadd --system appgroup && useradd --system --gid appgroup appuser

# 4. Copy prebuilt virtualenv from Stage 1 (no build cache left behind)
COPY --from=builder /opt/venv /opt/venv

# 5. Copy application source packages (changes most often -> placed near bottom)
COPY api/ ./api/
COPY graph/ ./graph/
COPY models/ ./models/
COPY retrieval/ ./retrieval/
COPY ingestion/ ./ingestion/

# 6. Copy clean runtime corpus artifacts required by BM25 + ParentStore
COPY data/clean/chunks.jsonl ./data/clean/chunks.jsonl
COPY data/clean/parents.jsonl ./data/clean/parents.jsonl

# 7. Create writable log dir & hand ownership to non-root user
RUN mkdir -p /app/data/logs && chown -R appuser:appgroup /app

USER appuser

EXPOSE 8000

# 8. Liveness probe against FastAPI /health
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"8000\")}/health')" || exit 1

# 9. Shell form expands $PORT (8000 locally, 8080 on GCP Cloud Run)
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
```

### C. `docker-compose.yaml` (Local Full Stack)
```yaml
services:
  qdrant:
    image: qdrant/qdrant:v1.13.4
    container_name: neoma-qdrant
    restart: unless-stopped
    ports:
      - "6333:6333"   # REST API + Web Dashboard
      - "6334:6334"   # gRPC
    volumes:
      - qdrant_storage:/qdrant/storage

  api:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: neoma-rag-api
    restart: unless-stopped
    env_file:
      - .env
    environment:
      # Docker service DNS for local Qdrant (ignored when QDRANT_CLUSTER_ENDPOINT is set)
      QDRANT_URL: http://qdrant:6333
      PORT: "8000"
    ports:
      - "8000:8000"
    depends_on:
      - qdrant

volumes:
  qdrant_storage:
```

---

## 5. Whiteboard / Interview Talking Points

* **Why copy `pyproject.toml` before `COPY . .`?**
  Docker caches layers top-down. Copying only the dependency manifest before running `pip install` means code edits invalidate only the tiny final `COPY` layers, cutting rebuild times from minutes to under 2 seconds.
* **Why use `python:3.11-slim` instead of `alpine` for Python AI services?**
  `alpine` uses `musl libc`, which breaks standard `manylinux` prebuilt wheels (`pydantic-core`, `orjson`, `httptools`) and forces compiling C/Rust extensions from scratch — often producing *larger*, slower-building images than Debian `slim`.
* **Why multi-stage builds even when there is no PyTorch?**
  Even pure-Python APIs pull wheels and pip metadata during installation. A multi-stage build isolates installation inside `builder`, copies only `/opt/venv` into a clean `runtime` image, runs as a non-root user, and keeps the image minimal and fast to cold-start on Cloud Run.
* **How does the same image work locally on port 8000 and on GCP Cloud Run?**
  Secrets stay out of the image (`.dockerignore` blocks `.env`), the startup command binds `--host 0.0.0.0 --port ${PORT:-8000}`, and `resolve_qdrant_connection()` switches transparently between local `http://qdrant:6333` and `QDRANT_CLUSTER_ENDPOINT` via environment variables.
