# NEOMA RAG Service

> **Live Demo:** **[https://mohamed-ai-learning.onrender.com](https://mohamed-ai-learning.onrender.com)** *(Interactive Multilingual Playground `/` · OpenAPI Swagger [`/docs`](https://mohamed-ai-learning.onrender.com/docs) · Health [`/health`](https://mohamed-ai-learning.onrender.com/health) — note: Render Free cold-starts in ~30–50s after 15 min idle)*

A production-oriented, multilingual (**English, French, Arabic**, and other languages) **Agentic RAG microservice** grounded strictly in official **NEOMA Business School** web pages (`neoma-bs.fr` / `neoma-bs.com`) and public PDFs (CROUS fee tables, student handbooks, onboarding guides).

Built with **FastAPI (SSE streaming)**, **LangGraph (2-tier CRAG)**, **All-in-Qdrant Cloud** (dense + sparse BM25 + parent store + semantic cache), **Cohere `rerank-v4.0-pro`** (with automatic Cloudflare fallback), and a **zero-PyTorch, code-only Docker image** (`~115 MB` compressed).

> Want the full step-by-step build diary, retrieval ablations, red-team logs, and model justification? See **[`ENGINEERING_LOG.md`](ENGINEERING_LOG.md)**.

---

## Architecture Overview

![LangGraph Agentic Router & 2-Tier CRAG Flow](docs/diagrams/langgraph-crag-flow.svg)

---

## Features Implemented

### 1. Multilingual Grounded Q&A (`EN` + `FR` + `AR` + Others)
- **Strict Language Lock:** Automatically detects the user's language (`EN`, `FR`, `AR`, and other scripts) and responds in that exact language while preserving official NEOMA figures and source URLs.
- **Zero-Extra-Hop Cross-Lingual Search:** Non-EN/FR queries (e.g., Arabic) are classified and translated into `1 EN + 1 FR` canonical search queries inside a single `classify_intent` call so dense vectors, BM25 keywords, and cross-encoder reranking run at full precision over the bilingual corpus.
- **Honest Zero-Hallucination Refusals:** Out-of-scope questions and unanswerable near-misses (e.g., future 2029–2030 fees or non-existent campuses) refuse cleanly in the user's language with `sources: []` and zero fabricated numbers.

### 2. All-in-Qdrant Hybrid Retrieval & Multilingual Reranking
- **Single Source of Truth in Qdrant Cloud:** Dense embeddings (`@cf/baai/bge-m3`, `1024d` Cosine; `Cohere embed-v4.0` also supported), Okapi BM25 sparse vectors (`Modifier.IDF`, zero PyTorch), `2,410` parent sections (`neoma_parents`), strict semantic cache (`neoma_query_cache`), and live `corpus_version` all live in Qdrant Cloud — **zero corpus files baked into Docker**.
- **Metadata Filtering & Parent-Child Expansion:** Searches small `~186`-token breadcrumb child chunks (`0.65` dense + `0.35` BM25 + Qdrant `lang`/`campus`/`academic_year` filter pass) and expands hits to complete parent sections so multi-row PDF fee and CROUS tables stay intact.
- **Multilingual Cross-Encoder + Resilient Fallback:** Reranks top-15 candidates using **Cohere `rerank-v4.0-pro`** (`title — section + chunk`, 100+ languages) wrapped in `FallbackReranker`, silently failing over to **Cloudflare `@cf/baai/bge-reranker-base`** if Trial rate/monthly limits or outages occur.
- **Zero-Downtime Embedding Degradation (BM25 + Cohere Fallback):** Fast-fails on Cloudflare daily-quota lock (`code 4006`) in `< 200 ms` and degrades cleanly to **Qdrant Sparse BM25 + Cohere `rerank-v4.0-pro`** (skipping cache without crashing), so even Arabic and multi-turn queries stay live during an embedding outage.

### 3. Agentic LangGraph Router, Multi-Turn Memory, 2-Tier CRAG & Semantic Cache
- **Multi-Turn Conversation Memory & Coreference Rewriting:** Conditional `contextualize_question` node runs *before* `check_cache` when prior turns exist (`0` overhead on Turn 1). Resolves follow-up pronouns and ellipsis in the user's exact language (e.g., `"What about its Paris campus?"` → `"Does the NEOMA Global BBA have a Paris campus?"`) so follow-ups benefit from both semantic cache hits and explicit per-turn CRAG grounding. Backed by a thread-safe LRU + TTL `InMemorySessionStore` (behind a swappable `SessionStore` Protocol) plus optional client-supplied `history` (cold-start resilient on Render Free) and `DELETE /sessions/{session_id}`.
- **Strict Semantic Cache (`>= 0.94` Cosine):** Checks Qdrant cache before routing with entity/digit/year/program/campus guards (including Arabic-Indic digit normalization) and live `corpus_version` auto-invalidation (`0` LLM tokens on paraphrase hits).
- **2-Tier Corrective RAG (CRAG):**
  - *Tier 1 (`0` tokens, `< 1 ms`):* Auto-fails `< 0.25` and auto-passes `>= 0.72` (escalating to Tier 2 on safety triggers like missing years, unknown cities, or PII).
  - *Tier 2 (LLM Judge):* Inspects top-4 sanitized excerpts (parent head + exact matched child chunk) with fail-closed JSON validation. Failed Pass-1 queries trigger one **`2 EN + 2 FR` query expansion retry** before refusing cleanly.
- **Zero-Token Fast Paths:** EN/FR/AR greetings (`small_talk`) and direct injections short-circuit with `0` retrieval and `0` primary LLM tokens.

### 4. Security, Streaming API & Interactive Playground
- **3-Layer Prompt-Injection Defense:** Context delimiter escaping (`</context>`, `<system>`) + sentence-level indirect injection redaction, direct EN/FR/AR jailbreak blocking, and hardened data-only prompt framing (`6/6` severe live red-team attacks defended).
- **FastAPI SSE Streaming & Web UI:** `POST /chat` (real-time Server-Sent Events emitting `stage`, `token`, and `done` events, or JSON via `stream: false`, with `session_id` & `history` support), `DELETE /sessions/{session_id}`, `GET /health`, `GET /metrics/daily`, OpenAPI `/docs`, and a built-in Playground UI at `/` with Markdown rendering, RTL Arabic support, categorized sample tabs, a **New Chat** session reset button, and live **Contextualized from chat history** badges.
- **Observability:** Native **LangSmith** tracing (`run_id` correlation) plus local per-request JSONL trace logs and daily UTC token/latency rollups.

### 5. DevOps, CI/CD & Automated Corpus Freshness
- **Code-Only Zero-PyTorch Docker Image:** Multi-stage `python:3.11-slim` build running as non-root `appuser` (`~115 MB` compressed, binds `${PORT:-8000}`).
- **GitHub Actions CI/CD ([`neoma-rag-ci.yml`](../.github/workflows/neoma-rag-ci.yml)):** Automated Ruff linting, Python `3.11` & `3.13` unit test matrix (`102/102` offline tests), Docker build + live container smoke test (`/health`, `/`, `/chat`), and GHCR image push.
- **Scheduled Keep-Alive & Incremental Re-Crawl ([`neoma-rag-schedule.yml`](../.github/workflows/neoma-rag-schedule.yml)):**
  - Every 4 days (`0 9 */4 * *`): Qdrant Cloud Free Tier keep-alive + optional Render `/health` ping via [`scripts/keepalive_qdrant.py`](scripts/keepalive_qdrant.py).
  - Weekly Sunday (`0 3 * * 0`): Incremental sitemap/PDF re-crawl (`<lastmod>` + `content_hash` skip via `actions/cache@v4`) + All-in-Qdrant sync with zero Docker rebuild.
  - Manual **Run workflow** trigger on GitHub Actions (`mode`: `recrawl`, `keepalive`, or `both`; optional `max_pages` & `prune_stale`).

---

## How to Launch the App

### Prerequisites
- **Python 3.11+** (for local dev) **or** **Docker Desktop** (for containerized run)
- Free API keys (zero credit card required): **Qdrant Cloud**, **Cloudflare Workers AI**, **Gemini AI Studio**, **Cohere Trial** *(optional: OpenRouter, LangSmith)*

### 1. Configure Environment Variables
```powershell
cd neoma-rag-service
Copy-Item .env.example .env
```
Open [`.env`](.env.example) and fill in your credentials (`QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `PRIMARY_CHAT_API_KEY`, `RERANKER_API_KEY`, and optional `FAST_ROUTER_API_KEY` / `LANGSMITH_API_KEY`). Every model slug, provider base URL, weight, and threshold is configured strictly via `.env`.

### 2. Option A — Run Locally (Python + Uvicorn)
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

# Launch FastAPI + Interactive Playground (http://127.0.0.1:8000/)
.\scripts\run_api.ps1
```
*(Or manually: `$env:PYTHONPATH="src"; .\.venv\Scripts\uvicorn.exe api.main:app --host 127.0.0.1 --port 8000`)*

### 3. Option B — Run with Docker Compose (Production Parity)
```powershell
cd neoma-rag-service
docker compose up -d --build
docker compose ps
```
Open:
- **Interactive Web Playground:** `http://127.0.0.1:8000/`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`
- **Health & Daily Metrics:** `http://127.0.0.1:8000/health` and `http://127.0.0.1:8000/metrics/daily`

### 4. Option C — Deploy Live on Render Free (Zero Credit Card — Live!)
A ready-to-use Render Blueprint is included at [`render.yaml`](render.yaml) (currently deployed live at **[https://mohamed-ai-learning.onrender.com](https://mohamed-ai-learning.onrender.com)**):
1. Sign in to [render.com](https://render.com) with GitHub → **New → Web Service** (or **New → Blueprint**).
2. Set **Root Directory** = `neoma-rag-service`, **Runtime** = `Docker` (`./Dockerfile`), **Instance Type** = `Free`, **Health Check Path** = `/health`.
3. Add your secret env vars (`sync: false` keys in [`render.yaml`](render.yaml)) under **Render → Environment** and click **Deploy**.
4. *(Optional)* In GitHub → **Settings → Secrets and variables → Actions**, add `QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN` (Secrets) and `RENDER_SERVICE_URL` (Variable) to activate the scheduled keep-alive and weekly/manual re-crawl workflow.

---

## Quick API Usage & Quality Checks

### Call `/chat` via `curl`
```powershell
# Streaming SSE (use -N for unbuffered tokens)
curl -N -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"Quels sont les frais de scolarité du Global BBA ?\",\"stream\":true}"

# Non-streaming JSON with multi-turn session_id
curl -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"Tell me about the NEOMA Global BBA.\",\"session_id\":\"demo-1\",\"stream\":false}"

curl -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What about its Paris campus?\",\"session_id\":\"demo-1\",\"stream\":false}"
```

### Tests, Evaluations & Maintenance Commands
```powershell
# Unified offline quality gate (Ruff lint + 102 unit tests)
.\.venv\Scripts\python.exe scripts/check.py --skip-eval

# Live evaluations (Gold 30-Q EN/FR, Arabic 5-Q, Blind 50-Q Test A/B, Red-Team 6-attack)
.\.venv\Scripts\python.exe scripts/check.py
.\.venv\Scripts\python.exe -m eval.runner --mode graph --questions eval/questions_arabic.csv --name arabic_check
.\.venv\Scripts\python.exe -m eval.run_blind_eval --csv eval/questions_blind_test_b_seed99.csv --name blind_check
.\.venv\Scripts\python.exe -m eval.red_team_injection

# Qdrant Cloud keep-alive check & manual local corpus refresh
.\.venv\Scripts\python.exe scripts/keepalive_qdrant.py
.\.venv\Scripts\python.exe -m crawler.run --refresh-sitemap
.\.venv\Scripts\python.exe -m crawler.run --slice public_pdfs
.\.venv\Scripts\python.exe -m ingestion.cleaner --all
.\.venv\Scripts\python.exe -m ingestion.pdf_parser --all
.\.venv\Scripts\python.exe -m ingestion.metadata
.\.venv\Scripts\python.exe -m ingestion.chunker
.\.venv\Scripts\python.exe -m ingestion.indexer
```

---

## Evaluated Accuracy & Cost Summary

| Benchmark Suite | Automated Score | Human-Verified Real Score | Hallucinations |
| :--- | :---: | :---: | :---: |
| **Gold 30-Q (`EN` + `FR`)** | **`30/30 (100%)`** | **`100%`** | **`0/6`** |
| **Arabic 5-Q (`AR` cross-lingual)** | **`5/5 (100%)`** | **`100%`** | **`0/1`** |
| **Prompt-Injection Red-Team (6 attacks)** | **`6/6 (100%)`** | **`100%`** | **`0` leaks** |
| **Held-Out Blind Test B (`50` unseen Qs) — Cloudflare Stack** | `39/50 (78.0%)` | **`44/50 (88.0%)`** | **`0/10`** |
| **Held-Out Blind Test B (`50` unseen Qs) — Full Cohere (`embed-v4.0` + `rerank-v4.0-pro`)** | **`44/50 (88.0%)`** | **`49/50 (98.0%)`** (`100%` FR & AR) | **`0/10`** |

- **Current Operating Cost:** **`$0 / month`** across Render Free, Qdrant Cloud Free (`~40 MB / 1 GB`), Cloudflare Free (`10k` Neurons/day), Cohere Trial (`1,000` calls/month), Gemini Free, GitHub Actions, and LangSmith Free.
- **Estimated Production Scale Cost (`10,000` queries/month):** **`~$9–31 / month`** (Render Starter `~$7`, Gemini Flash Lite `~$2–4`, optional paid Cohere Rerank `~$20`, Qdrant Cloud `$0`). Full breakdown and ablation evidence are in [`ENGINEERING_LOG.md`](ENGINEERING_LOG.md).

---

## Out of Scope & Future Improvements

Intentional scope boundaries kept this service lightweight, zero-cost, and fast to ship. Given production budget and time, the highest-ROI next improvements would be:

1. **Dedicated Paid Multilingual Embeddings + Reranker (Zero Free-Tier Caps):**
   - Free tiers impose a `1,000` calls/month cap on Cohere Trial (`10 req/min`) and a sticky 24-hour lockout if Cloudflare Workers AI ever crosses `10,000` Neurons/day. Moving to a paid Cohere key (`embed-v4.0` + `rerank-v4.0-pro`, already validated at **98% real accuracy / 100% FR & AR** on unseen Test B) or a GPU-hosted `bge-reranker-v2-m3` removes rate/quota ceilings completely.
2. **Distributed Multi-Replica Session Persistence (Redis / Postgres):**
   - Multi-turn conversation memory and coreference rewriting are built with a thread-safe LRU/TTL `InMemorySessionStore` + cold-start-resilient client `history`. Scaling horizontally across multiple backend replicas would swap in a Redis or Postgres implementation behind the existing `SessionStore` Protocol ([`src/graph/memory.py`](src/graph/memory.py)) with zero route or graph changes.
3. **OCR / Vision Parsing for Scanned PDFs & Complex Brochures:**
   - PyMuPDF handles text-layer PDFs and native Markdown tables accurately, but skips scanned/image-only PDFs (`< 100` extracted chars). Plugging in a Vision-LLM or OCR stage (e.g., Mistral OCR, Gemini Vision, or PaddleOCR) at ingestion time would unlock image-based brochures and graphic tuition tables.
4. **Always-On Hosting, API Auth & Per-IP Rate Limiting:**
   - Render Free spins down after `15` minutes of inactivity (`~30–50s` cold start), and `/chat` is currently open for portfolio testing. Production hardening would add an always-on container (Render Starter / Cloud Run `min-instances=1`), API key/JWT authentication, per-IP rate limiting (SlowAPI + Redis), and CORS allowlisting.
5. **User Feedback Loop & Automated LLM-as-a-Judge CI Regression Gate:**
   - Adding thumbs-up/down + citation feedback buttons in the Playground UI synced directly to LangSmith datasets, paired with an automated nightly/PR faithfulness & groundedness evaluation gate, would catch retrieval drift as NEOMA updates pages each academic year.
6. **Multi-Tenant / Multi-School Catalog Support:**
   - Parameterizing `sources.yaml` per institution and enforcing a mandatory `tenant_id` Qdrant payload filter across chunks, parents, and semantic cache would turn this single-school microservice into a reusable multi-school admissions assistant (e.g., across an entire partner-university catalog) with strict data isolation.
