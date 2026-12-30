# NEOMA Business School — Multilingual Agentic RAG Service

<p align="left">
  <a href="https://mohamed-ai-learning.onrender.com"><img src="https://img.shields.io/badge/Live%20Demo-Render-0f766e?style=flat-square" alt="Live Demo"></a>
  <img src="https://img.shields.io/badge/Python-3.11%20%7C%203.13-162645?style=flat-square" alt="Python 3.11 | 3.13">
  <img src="https://img.shields.io/badge/FastAPI-Live%20SSE-009688?style=flat-square" alt="FastAPI SSE">
  <img src="https://img.shields.io/badge/LangGraph-2--Tier%20CRAG-d4622a?style=flat-square" alt="LangGraph CRAG">
  <img src="https://img.shields.io/badge/Qdrant-All--in--Qdrant%20Cloud-dc244c?style=flat-square" alt="Qdrant Cloud">
  <img src="https://img.shields.io/badge/Docker-115%20MB%20Zero--PyTorch-2496ed?style=flat-square" alt="115 MB Docker">
  <img src="https://img.shields.io/badge/Tests-105%2F105%20Passing-16a34a?style=flat-square" alt="105/105 Tests">
</p>

> **Live Demo:** **[https://mohamed-ai-learning.onrender.com](https://mohamed-ai-learning.onrender.com)** *(Interactive Multilingual Playground `/` · OpenAPI [`/docs`](https://mohamed-ai-learning.onrender.com/docs) · Health [`/health`](https://mohamed-ai-learning.onrender.com/health) · Daily Metrics [`/metrics/daily`](https://mohamed-ai-learning.onrender.com/metrics/daily) — note: Render Free cold-starts in ~30–50s after 15 min idle).*

A production-oriented, multilingual (**English, French, Arabic**, and other languages) **Agentic RAG microservice** grounded strictly in official **NEOMA Business School** web pages (`neoma-bs.fr`, `neoma-bs.com`) and linked public PDFs (CROUS scholarship tables, tuition guides, student handbooks).

Built for **zero hallucinations**, **zero PyTorch Docker bloat (`115 MB`)**, **true real-time LLM token streaming (SSE)**, and **`$0/month` cloud operation** — achieving **100% (`30/30`)** on the gold benchmark, **98% (`49/50`)** on a held-out unseen 50-question blind test (`0` hallucinations), and **6/6** severe live prompt-injection red-team attacks defended.

> Looking for full experimental logs, benchmark tables, and engineering trade-offs? See [`ENGINEERING_LOG.md`](ENGINEERING_LOG.md) or [`../NEOMA-RAG-Architecture-and-Findings.pdf`](../NEOMA-RAG-Architecture-and-Findings.pdf).

---

## How a User Query Flows

Every request passes through a deterministic **LangGraph StateGraph** with pure conditional routing, cache-first shortcuts, hybrid + cross-encoder retrieval, a 2-tier CRAG hallucination gate, and at most one bilingual expansion retry (`max_retries = 1`):

![End-to-End LangGraph Query Lifecycle](docs/diagrams/langgraph-crag-flow.svg)

### 2-Tier CRAG Gate & Self-Correction Loop

- **Tier 1 (`0` LLM tokens, `< 1 ms`):** Auto-fails `< 0.25` and auto-passes `>= 0.72` — *unless* a deterministic safety trigger fires (missing 4-digit year like `2029`, non-NEOMA French city, or private PII).
- **Tier 2 (Utility LLM Judge):** Inspects top 4 sanitized excerpts (parent head + exact matched child chunk) with fail-closed JSON validation.

![CRAG 2-Tier Grading Bands & Safety Escalation](docs/diagrams/step19-crag-bands.svg)

- **Bilingual Expansion Retry (`2 EN + 2 FR`):** On Pass-1 failure, `expand_query` generates 4 bilingual rewrites, batch-embeds all 4 in **1 HTTP POST** (`_safe_batch_embed`), runs **4 separate Qdrant Hybrid searches (`5 × 4` = `0` LLM tokens)**, merges into `<= 15` unique parents, and reranks **once** before re-grading:

![Pass-2 Multi-Query Retrieval & Basket Merge](docs/diagrams/step19-pass2-multi-query.svg)

---

## Data Ingestion & Parent-Child Pipeline

All `241` official NEOMA documents (`230` server-rendered HTML pages + `11` public PDFs with `15` intact fee/CROUS tables) are parsed with GDPR PII stripping and stored directly in **Qdrant Cloud** (`2,410` intact parent sections + `3,528` compact `~186`-token breadcrumb child chunks — **zero data baked into Docker**):

![Compliant Ingestion & Heading-Aware Parent-Child Flow](docs/diagrams/ingestion-parent-child.svg)

---

## Technology Stack

Every model slug, vector dimension, threshold, and API base URL is externalized via `.env` behind SOLID `Protocol` interfaces over plain `httpx` (**zero PyTorch**):

| Layer | Technology / Provider | Role & Resilience |
| :--- | :--- | :--- |
| **API & Streaming** | **FastAPI** + Uvicorn + Server-Sent Events (SSE) | Live token streaming (`stage → token → done`), JSON mode, OpenAPI `/docs`, built-in RTL Playground UI (`/`) |
| **Orchestration** | **LangGraph** (`StateGraph`) | Conditional intent routing, pre-cache coreference rewriting, 2-tier CRAG gate, `max_retries = 1` loop breaker |
| **Vector DB & Data Plane** | **Qdrant Cloud** (`All-in-Qdrant`) | Named dense (`1024d` Cosine) + sparse Okapi `bm25` (`Modifier.IDF`), `neoma_parents`, 4-gate `neoma_query_cache`, live `corpus_version` |
| **Embeddings** | **Cloudflare Workers AI** (`@cf/baai/bge-m3`) | `1024d` multilingual unit vectors (`37 ms/q`, ~9.3M free tok/day); degrades cleanly to Qdrant Sparse BM25 (`0.70` cap) on `code 4006` |
| **Cross-Encoder Reranker** | **Cohere** (`rerank-v4.0-pro`) → Cloudflare fallback | Multilingual `15 → 5` precision reranking (`FallbackReranker` → Cloudflare `bge-reranker-base` with `55% / 15%` confidence gate) |
| **Grounded Chat & Router** | **Google Gemini** (`gemini-flash-lite-latest`) → CF Mistral / OpenRouter | Native `:streamGenerateContent?alt=sse` streaming + automatic `429`/5xx failover via `FallbackChat` |
| **Ingestion & PDFs** | **BeautifulSoup** (`<main>` DOM) + **PyMuPDF** (`find_tables()`) | 100% heading preservation + intact Markdown fee/CROUS tables + GDPR advisor-card stripping |
| **Security & Observability** | Custom 3-Layer Guard + **LangSmith** + JSONL | Direct `0`-token jailbreak blocker, XML delimiter escaping + sentence redaction, fail-closed CRAG, LangSmith traces & `/metrics/daily` |
| **DevOps & Hosting** | **Docker** (`115 MB`) + **GitHub Actions** + **Render** | Multi-stage non-root container, CI (`ruff` + `pytest` Py 3.11/3.13 + Docker smoke), 4-day keep-alive & weekly incremental recrawl cron |

---

## Key Capabilities

- **Multilingual Grounded Q&A (`EN` · `FR` · `AR` + Others):** Auto-detects language and responds in the user's exact language with official source URLs. Non-EN/FR queries translate to `1 EN + 1 FR` in a single router call with zero extra hops.
- **Hybrid Linear Fusion + Multilingual Reranking:** Combines zero-anchored `0.65 Dense + 0.35 (BM25 / max_BM25)` with metadata filtering (`lang`, `campus`, `academic_year`), Cohere `rerank-v4.0-pro`, and Parent-Child expansion.
- **True Real-Time Token Streaming (SSE):** Streams deltas directly from Gemini (`:streamGenerateContent?alt=sse`) and OpenAI-compatible fallbacks (`stream: true`) through `langgraph.config.get_config()` into FastAPI SSE and the live Playground UI.
- **Strict 4-Gate Semantic Cache & Multi-Turn Memory:** Enforces `>= 0.94` Cosine + same `lang` + live `corpus_version` (`60s` TTL) + 7-day TTL + exact digit/entity guard tokens (`Level 4 ≠ 5`, Arabic-Indic `٢٠٢٦ → 2026`). Multi-turn memory pairs server RAM (`InMemorySessionStore`) with client `history` to survive Render Free cold starts at `$0`.
- **3-Layer Prompt-Injection Defense:** Zero-token direct blocker (`< 1 ms`), context XML delimiter escaping + sentence-level EN/FR/AR redaction, and `<context data_only="true">` prompt framing with fail-closed Tier-2 JSON (`6/6` live red-team attacks defended).

---

## Benchmarks & Operating Cost

| Benchmark Suite | Automated Score | Human-Verified Real Score | Hallucinations |
| :--- | :---: | :---: | :---: |
| **Gold 30-Q (`EN` + `FR`, `--no-cache`)** | **`30/30 (100%)`** | **`100%`** | **`0/6`** |
| **Arabic 5-Q (`AR` cross-lingual)** | **`5/5 (100%)`** | **`100%`** | **`0/1`** |
| **Prompt-Injection Red-Team (`6` severe attacks)** | **`6/6 (100%)`** | **`100%`** | **`0` leaks** |
| **Unseen Blind Test B (`50` Qs) — Cloudflare Stack** | `39/50 (78.0%)` | **`44/50 (88.0%)`** | **`0/10`** |
| **Unseen Blind Test B (`50` Qs) — Cohere v4 Stack** | **`44/50 (88.0%)`** | **`49/50 (98.0%)`** (`100%` FR & AR) | **`0/10`** |

- **Current Operating Cost:** **`$0 / month`** (Render Free, Qdrant Cloud Free `~40 MB / 1 GB`, Cloudflare Free, Cohere Trial, Gemini Free, GitHub Actions, LangSmith Free).
- **Estimated Scale Cost (`10,000` queries/month):** **`~$9–31 / month`** (always-on Starter hosting `~$7`, Gemini Flash Lite `~$2–4`, optional paid Cohere Rerank `~$20`, Qdrant Cloud `$0`).

---

## Project Structure

```text
neoma-rag-service/
├── src/
│   ├── api/            # FastAPI app factory, SSE /chat, /health, /metrics/daily, Playground UI
│   ├── crawler/        # Polite robots.txt-compliant async crawler & offline public PDF harvester
│   ├── graph/          # LangGraph StateGraph, nodes (cache, router, CRAG, expand, stream), memory
│   ├── ingestion/      # BeautifulSoup <main> cleaner, PyMuPDF table parser, Parent-Child chunker, Qdrant sync
│   ├── models/         # httpx Chat/Embedding factories, FallbackChat, LangSmith & JSONL observability
│   └── retrieval/      # Dense, Okapi BM25, Hybrid linear fusion, Cohere/CF Reranker, 4-gate cache, security
├── tests/              # 105 offline pytest unit & API tests (zero external quota burn)
├── eval/               # Gold 30-Q, Arabic 5-Q, Blind 50-Q Test A/B, & live red-team harnesses
├── scripts/            # check.py (lint + test + eval gate), run_api.ps1, keepalive_qdrant.py
├── docs/diagrams/      # Vector SVG architecture & retrieval flowcharts
├── Dockerfile          # Multi-stage 115 MB zero-PyTorch code-only image
├── docker-compose.yaml # Local container parity
└── render.yaml         # Render Blueprint for one-click cloud deploy
```

---

## Quick Start

### 1. Configure Environment
```powershell
cd neoma-rag-service
Copy-Item .env.example .env
```
Populate your free-tier keys in `.env` (`QDRANT_CLUSTER_ENDPOINT`, `QDRANT_API_KEY`, `CLOUDFLARE_ACCOUNT_ID`, `CLOUDFLARE_API_TOKEN`, `PRIMARY_CHAT_API_KEY`, `RERANKER_API_KEY`, and optional `FAST_ROUTER_API_KEY` / `LANGSMITH_API_KEY`).

### 2. Run Locally (Python) or via Docker
```powershell
# Option A: Local Python + Uvicorn (http://127.0.0.1:8000/)
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\scripts\run_api.ps1

# Option B: Docker Compose (production parity)
docker compose up -d --build
```

### 3. API & CLI Examples
```powershell
# Live SSE token streaming (POST /chat)
curl -N -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"Quels sont les frais de scolarité du Global BBA ?\",\"stream\":true}"

# Multi-turn JSON request with session_id
curl -X POST http://127.0.0.1:8000/chat `
  -H "Content-Type: application/json" `
  -d "{\"question\":\"What about its Paris campus?\",\"session_id\":\"demo-1\",\"stream\":false}"

# CLI with live terminal token streaming
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m graph.workflow "What are the MiM tuition fees?" --stream
```

### 4. Quality Gate & Evaluations
```powershell
# Offline quality gate (Ruff lint + 105 unit tests in ~4s)
.\.venv\Scripts\python.exe scripts/check.py --skip-eval

# Live evaluation harnesses (Gold 30-Q, Arabic 5-Q, Blind 50-Q, 6-attack Red-Team)
.\.venv\Scripts\python.exe scripts/check.py
.\.venv\Scripts\python.exe -m eval.runner --mode graph --questions eval/questions_arabic.csv --name arabic_check
.\.venv\Scripts\python.exe -m eval.run_blind_eval --csv eval/questions_blind_test_b_seed99.csv --name blind_check
.\.venv\Scripts\python.exe -m eval.red_team_injection
```

---

## Production Scale-Up Roadmap

Intentional scope boundaries kept this service lean and `$0/month`. Next highest-ROI upgrades for 10,000+ student scale:

1. **Always-On Hosting & API Protection:** Move to always-on containers (Render Starter / GCP Cloud Run) with API key/JWT auth and per-IP rate limiting (`slowapi`).
2. **Distributed Multi-Replica Sessions:** Swap `InMemorySessionStore` → Redis/Postgres behind the existing `SessionStore` Protocol ([`src/graph/memory.py`](src/graph/memory.py)) + browser `sessionStorage`.
3. **Paid Multilingual Reranker & Embeddings:** Remove free-tier Trial caps (`1,000` calls/mo Cohere, `10k` Neurons/day Cloudflare) and retire the Cloudflare-only `15%` low-confidence blend switch.
4. **Deeper Observability & Feedback Loop:** Add `@traceable(run_type="llm")` nested prompt/cost spans + Playground `👍/👎` feedback synced to LangSmith Datasets and automated faithfulness checks.
5. **Retrieval & Ingestion Polish:** Sort/interleave Pass-2 `pool[:15]` before slicing, prune old cache `corpus_version` rows on recrawl, and add Vision/OCR ingestion for scanned image-only PDFs.
