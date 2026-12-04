# Study Walkthrough: Steps 11–18 (Retrieval, Caching, Chat Fallbacks & Evals)

A simple, in-order reading guide to review everything built between **Step 11** and **Step 18**, how the files connect at runtime, and the Python syntax patterns used across them.

---

## 1. Execution Sequence (One Question From Start to Finish)

When you run `python -m retrieval.rag_chain "Your question"`, one request flows through the codebase in this exact order:

```text
  User Question (FR or EN)
          │
          ▼
  [1] retrieval/rag_chain.py   ──▶ detect_query_language() -> "FR" or "EN"
          │                        embed_query() ONCE via models/embeddings.py (1024d)
          ▼
  [2] retrieval/cache.py       ──▶ Strict Qdrant Semantic Cache (`neoma_query_cache`)
          │                        4 gates: cosine >= 0.94 + digit/entity guard + corpus hash + TTL
          ├── HIT  ──▶ Return cached RAGAnswer immediately (0 LLM tokens!)
          └── MISS
                │
                ▼
  [3] retrieval/advanced.py    ──▶ Main Retrieval Orchestrator (Steps 15–17)
          │   ├── retrieval/filters.py   -> extract lang, campus, academic_year -> Qdrant Filter
          │   ├── retrieval/hybrid.py    -> 0.65 Qdrant Dense + 0.35 retrieval/bm25.py (FR+EN)
          │   ├── Qdrant filtered pass   -> guarantees same-language twins enter top-15
          │   ├── retrieval/reranker.py  -> Cloudflare cross-encoder scores top-15 jointly
          │   ├── Confidence-gated blend -> 55% reranker if max >= 0.50 else 15% (keeps 7/7 XLing)
          │   ├── Soft twin tiebreaker   -> +0.04 same-lang (FR TEMA 2026 beats stale EN 2025)
          │   └── retrieval/dense.py     -> ParentStore expands top-5 children -> full parents.jsonl
          ▼
  [4] retrieval/rag_chain.py   ──▶ Wrap top-5 full parents in <context> + FR/EN reply lock
          │
          ▼
  [5] models/chat.py           ──▶ FallbackChat: Primary (Gemini) -> Fallback (Cloudflare Mistral)
          │                        -> Fast Router (OpenRouter free) + logs data/logs/token_usage.jsonl
          ▼
  [6] retrieval/cache.py       ──▶ Store answer + source URLs under original query vector
          │
          ▼
  Final Grounded Answer + Official NEOMA URLs
```

---

## 2. Recommended File-by-File Reading Order

Read the files in this order — each one builds directly on the previous one.

### Layer A — Shared Contracts & Baseline Retrieval (Step 11)
1. **[`retrieval/base.py`](retrieval/base.py)** *(55 lines — start here)*
   - Defines the two core data containers (`RetrievedChunk`, `RetrievalTrace`) and the `Retriever` interface (`Protocol`).
   - Notice `RetrievedChunk.context_text`: returns `parent_text` when available, else falls back to `child_text`.
2. **[`retrieval/cache.py`](retrieval/cache.py)** *(275 lines — strict zero-cost semantic cache)*
   - Look at `extract_guard_tokens()`: pulls digits/years (`4`, `2026`) and NEOMA acronyms/campuses (`bba`, `pge`, `reims`) so `"Level 4"` never collides with `"Level 5"` even at `1.00` cosine.
   - Look at `SemanticQueryCache.lookup()` and `.store()`: uses a second Qdrant collection (`neoma_query_cache`) filtered by `corpus_version` (SHA-256 of `chunks.jsonl`).
3. **[`retrieval/dense.py`](retrieval/dense.py)** *(260 lines — baseline 4-step Parent-Child retriever)*
   - Look at `ParentStore.from_jsonl()`: loads all `2,410` parents into a plain Python `dict` for O(1) lookup (`~0.07 ms`).
   - Look at `DenseRetriever.retrieve_from_vector()` and `run_retrieval_pipeline()`: prints Steps 1–4 live (`embed -> oversampled child search -> parent dedup/expand -> format [Source i]`).

### Layer B — Hybrid Search, Reranker & Metadata Filters (Steps 15–17)
4. **[`retrieval/bm25.py`](retrieval/bm25.py)** *(125 lines — French + English lexical search)*
   - Look at `tokenize_bilingual()`: strips French accents via `unicodedata.normalize("NFKD", ...)`, splits apostrophes (`l'aide -> aide`), drops FR+EN stopwords, and keeps acronyms (`bba`, `pge`, `crous`) intact.
   - Look at `BM25Index.search()`: walks an inverted posting list (`term -> [(doc_idx, tf)]`) instead of scanning all `3,528` chunks.
5. **[`retrieval/hybrid.py`](retrieval/hybrid.py)** *(215 lines — `0.65` Dense + `0.35` BM25)*
   - Look at `_max_scale()`: divides BM25 by `max_bm25` (zero-anchored) instead of Min-Max over top-25 so strong Dense cosine hits are never crushed to `0.0`.
   - Look at `HybridRetriever.retrieve_from_vector()`: unions Dense + BM25 candidates by `chunk_id`, applies `HYBRID_DENSE_WEIGHT` / `HYBRID_BM25_WEIGHT` from `.env`, then expands unique parents.
6. **[`retrieval/filters.py`](retrieval/filters.py)** *(135 lines — metadata extraction & Qdrant Filter)*
   - Look at `extract_query_filters()`: infers `lang`, single `campus`, normalized `academic_year` (`2026/2027 -> 2026-27`), and `program_hint`.
   - Look at `build_qdrant_filter()`: turns those into a Qdrant `models.Filter` over our 8 keyword indexes.
7. **[`retrieval/reranker.py`](retrieval/reranker.py)** *(140 lines — cross-encoder reranker)*
   - Look at `CloudflareReranker.rerank()`: sends `(query, child_text[:1200])` pairs to Cloudflare `@cf/baai/bge-reranker-base` and re-sorts candidates by joint cross-encoder score (`~0.015` Neurons/query).
   - Look at `create_reranker()`: reads model and base URL strictly from `.env`.
8. **[`retrieval/advanced.py`](retrieval/advanced.py)** *(260 lines — full production retriever)*
   - Look at `_blend_hybrid_and_rerank()`: confidence gate (`55%` reranker when `max >= 0.50`, `15%` when cross-lingual FR->EN scores are low).
   - Look at `_apply_metadata_tiebreaker()`: gentle `+0.04` same-language bonus so FR `TEMA 2026` beats stale EN `TEMA 2025` without hurting `7/7` cross-lingual queries.

### Layer C — Chat Model Layer, Full Chain & Evals (Steps 11–14 & 18)
9. **[`models/chat.py`](models/chat.py)** *(350 lines — Step 12 Factory + Fallbacks)*
   - Look at `GeminiChat` (native REST + skips `thought: true` parts) and `OpenAICompatibleChat` (one adapter reused for Cloudflare, OpenRouter, and Mistral).
   - Look at `FallbackChat.generate()`: loops over `PRIMARY_CHAT -> FALLBACK_CHAT -> FAST_ROUTER`, catches `ChatProviderError` (e.g. `429`), records every attempt, and logs tokens to `data/logs/token_usage.jsonl`.
   - Look at `_resolve_provider_base_url()` and `create_chat_model()`: zero hardcoded URLs or model slugs.
10. **[`retrieval/rag_chain.py`](retrieval/rag_chain.py)** *(275 lines — top-level RAG controller)*
    - Look at `detect_query_language()` + `build_user_prompt()`: wraps retrieved parents in `<context>` tags (prompt-injection framing) and locks reply + refusal language to `FR` or `EN`.
    - Look at `RAGChain.ask()`: embeds once, checks strict cache, runs the chosen retriever (`dense`, `hybrid`, or `advanced`), calls `FallbackChat`, and caches the grounded result.
11. **[`eval/questions.csv`](eval/questions.csv)** + **[`eval/runner.py`](eval/runner.py)** *(Steps 13–14 & 18)*
    - `questions.csv`: 30 fixed test cases (`24` answerable across EN/FR/cross-lingual/PDFs + `6` unanswerable).
    - `runner.py`: runs all 30 with `use_cache=False`, checks Hit@1, Hit@5, MRR@5, language match, refusal, and writes reports to `eval/results/` (`baseline_dense.json`, `hybrid_v2.json`, `advanced_v2.json`).

### Supporting Tests (Great for Seeing Expected Behavior Offline)
- [`tests/test_cache.py`](tests/test_cache.py) — strict cache gates & collision blocking
- [`tests/test_retrieval.py`](tests/test_retrieval.py) — Parent-Child deduplication & expansion
- [`tests/test_rag_chain.py`](tests/test_rag_chain.py) — `MockTransport` for Gemini, `429` fallback, token logging, end-to-end cache hit
- [`tests/test_hybrid.py`](tests/test_hybrid.py) — FR accent folding, language detection, `0.65/0.35` acronym boost
- [`tests/test_advanced.py`](tests/test_advanced.py) — metadata filters, reranker reorder, FR TEMA vs. EN CAF cross-lingual
- [`tests/test_eval.py`](tests/test_eval.py) — CSV validation, refusal & language scoring

---

## 3. Quick Python Syntax Cheat Sheet (JS/Express -> Python)

These 6 Python idioms appear repeatedly across the files above:

| Python Pattern | What It Means (JS / TypeScript Equivalent) | Where We Used It |
| :--- | :--- | :--- |
| `@dataclass(frozen=True)` | Immutable typed DTO (`readonly` interface + constructor) | `RetrievedChunk`, `ChatResponse`, `RAGAnswer`, `QueryFilters` |
| `replace(obj, score=0.9)` | Shallow immutable copy (`{ ...obj, score: 0.9 }`) | `reranker.py`, `advanced.py` |
| `class Retriever(Protocol):` | Structural TypeScript `interface` — any class with matching methods fits without inheriting | `base.py`, `chat.py`, `reranker.py`, `rag_chain.py` |
| `def ask(self, q, *, top_k=5):` | Everything after `*` MUST be passed by name (`ask(q, top_k=5)`), like `{ topK = 5 }` options | `cache.py`, `rag_chain.py`, `runner.py` |
| `with httpx.Client() as client:` | Automatic cleanup block (`try { ... } finally { client.close() }`) | `chat.py`, `embeddings.py`, `reranker.py` |
| `frozenset({...})` & `defaultdict(list)` | Immutable `Set` (faster `in` lookups) & `Map` that auto-initializes missing keys to `[]` | `bm25.py`, `cache.py`, `filters.py` |

---

## 4. Hands-On Commands to Inspect Each Layer Live

Run these from inside `neoma-rag-service\`:

```powershell
# 1. Watch Step 11 Parent-Child dense retrieval (Steps 1-4 printed live)
.\.venv\Scripts\python.exe -m retrieval.dense "What are the tuition fees for Master in Management?"

# 2. Watch Step 15 Hybrid (0.65 Dense + 0.35 FR/EN BM25)
.\.venv\Scripts\python.exe -m retrieval.hybrid "Quels sont les frais de scolarité et les campus du Global BBA à NEOMA ?"

# 3. Watch Steps 16-17 Advanced (Hybrid + Qdrant Filters + Cloudflare Reranker + Parents)
.\.venv\Scripts\python.exe -m retrieval.advanced "Quel est le classement Eduniversal 2026 du programme TEMA ?"

# 4. Ask the full RAG chain (with strict cache + citations)
.\.venv\Scripts\python.exe -m retrieval.rag_chain "What are the tuition fees for Global BBA?"

# 5. Test Step 12 live fallback (skips Gemini -> answers via Cloudflare Mistral Small 3.1)
.\.venv\Scripts\python.exe -m retrieval.rag_chain --disable-primary --no-cache "Where is NEOMA Paris campus?"

# 6. Run all 50 offline unit tests + lint check
.\.venv\Scripts\ruff.exe check . ; .\.venv\Scripts\pytest.exe -q
```
