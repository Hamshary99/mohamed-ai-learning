# NEOMA RAG Service — Study Notes: `_safe_batch_embed`, Query Expansion, Reranking & CRAG Scoring

A practical, example-driven reference covering how multi-query embedding, `2 EN + 2 FR` expansion, cross-encoder reranking, and 2-tier CRAG grading actually work in your codebase ([nodes.py](src/graph/nodes.py), [advanced.py](src/retrieval/advanced.py), [hybrid.py](src/retrieval/hybrid.py), [embeddings.py](src/models/embeddings.py), [reranker.py](src/retrieval/reranker.py)).

---

## 0. Big-Picture Pipeline (Where Everything Fits)

The most important mental model to lock in:

> **Reranking happens INSIDE `retrieve` (before CRAG).**  
> **CRAG (`grade_relevance`) reads the score that the reranker helped compute, and decides whether to `generate`, `expand_query` (Pass 2), or `refuse`.**

![Step 19 Big-Picture Execution Pipeline](docs/diagrams/step19-pipeline-overview.svg)

---

## 1. How `_safe_batch_embed` Works

**Location:** [nodes.py](src/graph/nodes.py#L469-L481)

```python
def _safe_batch_embed(texts: list[str]) -> list[list[float]]:
    if embed_degraded:
        return [[] for _ in texts]
    embed_batch_q = getattr(
        self.retriever.embedder, "embed_queries", self.retriever.embedder.embed_documents
    )
    try:
        return embed_batch_q(texts)
    except (RuntimeError, httpx.HTTPError) as exc:
        logging.getLogger(__name__).warning(
            "Batch embedding failed in retrieve (%s); using BM25 + reranker.", exc
        )
        return [[] for _ in texts]
```

### Why it exists (3 jobs in 12 lines)

1. **Batching (1 HTTP call instead of 2 or 4):**
   - When `retrieve` has multiple queries (`[en_q, fr_q]` on Arabic Pass 1, or `["en1", "en2", "fr1", "fr2"]` on Pass 2), embedding them one-by-one would pay 4× network round-trips.
   - Instead, `_safe_batch_embed` sends **all strings in a single HTTP POST** and returns a matching list of unit-length vectors (`list[list[float]]`).
2. **Provider compatibility (`getattr` trick):**
   - **Cohere** ([`CohereEmbeddings.embed_queries`](src/models/embeddings.py#L290-L292)) requires `"input_type": "search_query"` for queries vs. `"search_document"` for chunks. So `getattr` finds and calls `embed_queries(texts)`.
   - **Cloudflare `bge-m3`** ([`CloudflareEmbeddings.embed_documents`](src/models/embeddings.py#L121-L129)) does not distinguish query vs. document input types, so it has no `embed_queries` method. `getattr` falls back to `embed_documents(texts)`, sending `{"text": ["en1", "en2", "fr1", "fr2"]}` in **1 POST** (`4 <= batch_size=32`) and returning 4 L2-normalized `1024`-d vectors.
3. **Graceful fallback to BM25 (never crashes the request):**
   - If `check_cache` already failed to embed (`embed_degraded = True`), `_safe_batch_embed` **skips the API completely** so you don't waste seconds retrying a dead/rate-limited provider.
   - If the batch HTTP call fails with `RuntimeError` (e.g., HTTP `429` daily Neurons limit) or `httpx.HTTPError`, it catches the error and returns **empty vectors of the exact same length**: `[[], [], [], []]`.

### Concrete Example: Happy Path vs. Degraded Path

Suppose Pass 2 has 4 expanded queries:
```python
expanded_queries = [
    "NEOMA Global BBA Reims tuition fees",
    "Global BBA annual cost campuses",
    "frais de scolarité Global BBA NEOMA",
    "tarif annuel Global BBA campus Reims",
]
```

| Mode | What `_safe_batch_embed` returns | What happens in [`HybridRetriever`](src/retrieval/hybrid.py#L126-L174) |
| :--- | :--- | :--- |
| **Normal (API healthy)** | `[[0.02, -0.04, ...], [...], [...], [...]]` (4 × `1024`-d unit vectors in 1 POST) | Runs **both** Dense Cosine (`0.65`) + Sparse BM25 (`0.35`) for each of the 4 queries. |
| **Degraded (Cloudflare `429` / outage)** | `[[], [], [], []]` (4 empty lists so `zip(..., strict=True)` still aligns 1:1) | `if query_vector:` is `False` → **skips Dense**, still runs **Sparse BM25** on all 4 EN/FR queries, and computes `fused_score = 0.70 * bm25_norm`. |

> **💡 Tip:** Why is the degraded BM25-only score multiplied by **`0.70`** ([hybrid.py](src/retrieval/hybrid.py#L173))?  
> Because your CRAG Tier-1 auto-pass threshold is **`0.72`**. Capping degraded BM25 at `0.70` guarantees that a degraded keyword-only match **can never blindly auto-pass CRAG** — it must be confirmed by the cross-encoder reranker and/or CRAG Tier-2 LLM judge!

---

## 2. How `2 EN + 2 FR` Query Expansion & Pass-2 Merging Work

**Locations:** [`expand_query`](src/graph/nodes.py#L609-L638) and [`retrieve` Pass 2](src/graph/nodes.py#L525-L548)

### The Core Idea (Plain English)
When Pass 1 fails CRAG, **`expand_query` does NOT combine 4 queries into 1 mega-query.**  
Why? Gluing 2 English + 2 French sentences into one string creates a **blurry average embedding** and weakens BM25 keyword matches.

Instead, your system uses **Multi-Query Retrieval** — think of it as **casting 4 separate fishing nets into Qdrant and pouring every unique catch into one basket**:

- **How many queries are generated?** `4` (`en1`, `en2`, `fr1`, `fr2`).
- **Which one gets picked?** **None of them alone — all 4 are searched in a loop.**
- **How many Qdrant searches happen?** **`4` separate Hybrid searches** (one per query in the `for` loop).
- **How many docs per query (`5 × 4`, not `15 × 4`)?** Each of the 4 queries fetches **`top_k = 5`** parent docs → up to **`4 × 5 = 20`** new docs (plus the **`5`** already kept from Pass 1).
- **How many reranker calls happen?** Only **`1`** — after all 4 searches are merged, deduplicated, and capped at **`15`** unique docs.

![Pass 2 Multi-Query Retrieval & Basket Merge](docs/diagrams/step19-pass2-multi-query.svg)

### The Exact Loop in [nodes.py](src/graph/nodes.py#L528-L545) (Annotated)

```python
# 1. Embed all 4 rewritten queries in ONE API call -> 4 vectors
vectors = _safe_batch_embed(expanded_queries)

# 2. Start the basket with the 5 docs from Pass 1 so we don't lose them
pool = list(state.get("retrieved_chunks") or [])
seen_parents = {ch.parent_id or ch.chunk_id for ch in pool}

# 3. Run 4 SEPARATE Qdrant Hybrid searches, fetching top_k=5 docs each (the 5x4 loop!)
for sub_q, sub_vec in zip(expanded_queries, vectors, strict=True):
    sub_trace = self.retriever.hybrid.retrieve_from_vector(
        sub_q, sub_vec, embed_ms=0.0, top_k=top_k  # top_k = 5
    )
    for ch in sub_trace.results:
        key = ch.parent_id or ch.chunk_id
        if key not in seen_parents:  # skip duplicates caught by earlier queries
            seen_parents.add(key)
            pool.append(ch)

# 4. Cap the basket at 15 unique docs before reranking
pool = pool[: self.retriever.rerank_candidates]  # 15

# 5. Rerank ONCE against ONE anchor query (original EN/FR question, or EN translation for AR)
rerank_query = translated_queries[0] if translated_queries else question
reranked = self.retriever.reranker.rerank(rerank_query, pool, top_k=len(pool))
chunks = _blend_hybrid_and_rerank(pool, reranked)[:top_k]  # final top 5
```

### Worked Example: Watching the Basket Grow Step by Step

Suppose the user asks: *"Can international students get rent help in Reims?"*

| Step | Query Searched in Qdrant | Top 5 Docs Returned | Duplicates Skipped | New Docs Added | Basket (`pool`) Size |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Start** | *(Kept from Pass 1)* | `Campus Map`, `Tuition`, `Admissions`, `Student Life`, `Visa Step 1` | — | `5` | **`5`** |
| **Loop 1 (`en1`)** | `"CAF housing allowance international students NEOMA Reims"` | `CAF Guide EN`, `Housing EN`, `Student Life`, `Reims Guide`, `Onboarding 3` | `1` (`Student Life`) | `+4` | **`9`** |
| **Loop 2 (`en2`)** | `"rent financial aid APL ALS NEOMA onboarding"` | `CAF Guide EN`, `APL PDF`, `Student Budget`, `Housing EN`, `Financial Aid` | `2` (`CAF Guide EN`, `Housing EN`) | `+3` | **`12`** |
| **Loop 3 (`fr1`)** | `"aide au logement CAF étudiants internationaux NEOMA Reims"` | `Aide CAF FR`, `CAF Guide EN`, `Logement Reims FR`, `CROUS FR`, `Vie Étudiante` | `1` (`CAF Guide EN`) | `+4` | **`16`** |
| **Loop 4 (`fr2`)** | `"APL ALS financement logement campus Reims NEOMA"` | `Aide CAF FR`, `Bourses & Aides FR`, `CROUS FR`, `Logement Reims FR`, `Budget FR` | `3` | `+2` | **`18`** |
| **Cap (`[:15]`)** | — | Keep first `15` unique docs from `pool` | — | drops `3` | **`15`** |
| **Rerank (1×)** | Original question (or EN translation if Arabic) | Cross-encoder scores all `15` → confidence blend → keep top `5` | — | — | **`5`** |

*(Under the hood, each of the 4 Qdrant hybrid searches scans `candidate_k = 30` child vectors + `30` BM25 matches internally before returning its `top_k = 5` parent sections.)*

### Do the `5 × 4` Searches Multiply Our LLM Token Cost?
**No — the `5 × 4` Qdrant searches spend `0` LLM tokens!**

Qdrant is a **database**, not an LLM. Running 4 hybrid searches (`5` docs each) only performs vector math + BM25 lookup + fetching stored text from Qdrant. Your answering LLM (`PRIMARY_CHAT`) **never sees 20 (or 15) docs** — it only ever receives the **final top `5`** (or **`0` tokens** if CRAG refuses).

| Step in Pass 2 | Service Called | Token / Quota Cost | Why It Stays Cheap |
| :--- | :--- | :--- | :--- |
| **1. `expand_query`** | `router_model` (utility LLM) | **~150–200 tokens** (1 tiny call) | Just the 1-line question in → 4 short strings out. |
| **2. `_safe_batch_embed(4)`** | Cloudflare `bge-m3` | **~40–60 embed tokens** (1 POST) | 4 short sentences out of ~9.3M free tokens/day. |
| **3. `5 × 4` Qdrant loop** | Qdrant DB (4 searches) | **`0` LLM tokens** | Pure vector + BM25 DB lookup (adds ~100–300 ms latency, not LLM tokens). |
| **4. Reranker** | Cohere `rerank-v4.0-pro` | **1 rerank API call** (on `<= 15` child chunks) | Runs **once** after merging & capping to `15`, not 4 times. |
| **5. `grade_relevance` (Pass 2)** | Tier 1 or `router_model` | **`0` tokens** (if `>= 0.72` / `< 0.25`) or **1** Tier-2 call | Only reads top `4` capped snippets, never all `15` or `20`. |
| **6. `generate` or `refuse`** | `PRIMARY_CHAT` (Gemini) | **Normal 5-chunk prompt** (or **`0` tokens** if refused) | Even after expanding, `generate` only ever gets the **final `5` chunks**. |

> **⚠️ Subtle Code Quirk to Remember ([nodes.py](src/graph/nodes.py#L529-L540)):**  
> Look at the **Cap (`[:15]`)** row above. Pass 2 slices `pool[:15]` in **insertion order without sorting by score first** (unlike Pass 1 non-EN/FR at [line 516](src/graph/nodes.py#L516), which runs `pool.sort(key=lambda c: c.score, reverse=True)`).  
> That means if Pass 1 (`5`) + `en1` (`+5`) + `en2` (`+5`) already reach `15` unique docs, **`fr1` and `fr2`'s new French docs get cut off before the reranker ever sees them**. Sorting `pool` by `score` descending (or round-robin interleaving `#1` from each query first) before `pool[:15]` prevents starving the French rewrites.

---

## 3. How Reranking & Confidence-Gated Blending Work

**Locations:** [reranker.py](src/retrieval/reranker.py), [advanced.py](src/retrieval/advanced.py#L39-L86)

### Why use a Cross-Encoder Reranker after Hybrid Search?

> **📝 Terminology check:** We use a **Cross-Encoder** (a neural reranking model), **not** *cross-validation* (which is a training/eval k-fold technique).

- **Stage 1 (Bi-Encoder Embeddings + BM25):** Encodes the query and each chunk **separately** into vectors/tokens. Fast over 3,528 chunks, but misses subtle interactions (like *"tuition fee for Year 3 vs. Year 1"* or *"Reims vs. Rouen"*).
- **Stage 2 (Cross-Encoder Reranker — Cohere `rerank-v4.0-pro` with Cloudflare `bge-reranker-base` fallback):** Reads `(query, title + section + child_text)` **together** inside one transformer pass for only the top `15` candidates, giving a much sharper relevance score in `[0.0, 1.0]`.

### The 4-Stage Scoring Formula

![4-Stage Scoring & Confidence-Gated Reranker Blending](docs/diagrams/step19-rerank-blend-formula.svg)

- **Stage A — Hybrid Score ([hybrid.py](src/retrieval/hybrid.py#L160-L169)):** `S_hybrid = 0.65 × S_dense + 0.35 × (S_bm25 / max_bm25)` (or `0.70 × bm25_norm` when embeddings are degraded).
- **Stage B — Cross-Encoder Raw Score ([reranker.py](src/retrieval/reranker.py#L78-L132)):** Returns `S_rerank` in `[0.0, 1.0]` for every candidate in the `<= 15` pool.
- **Stage C — Confidence-Gated Blend ([`_blend_hybrid_and_rerank`](src/retrieval/advanced.py#L66-L86)):** Uses `w_rerank = 0.55` when `max(S_rerank) >= 0.50`, otherwise drops to `w_rerank = 0.15` so weak cross-lingual rerank scores cannot wreck good hybrid ranking.
- **Stage D — Metadata Tiebreaker (Pass 1 EN/FR only, [`_apply_metadata_tiebreaker`](src/retrieval/advanced.py#L39-L63)):** Small additive tiebreakers: `+0.04` matching language · `+0.03` matching `academic_year` · `+0.02` matching `campus`.

---

### Worked Numerical Examples of Confidence-Gated Blending

#### Example 1 — Confident Reranker (`max_rerank = 0.92 >= 0.50` → `55% / 45%` blend)
Query: *"Quels sont les frais de scolarité du Global BBA ?"*

| Chunk | `S_hybrid` | `S_rerank` | Blend (`0.45 × H + 0.55 × R`) | Metadata Bonus (`FR`) | Final Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Global BBA Fees (FR)** | `0.86` | **`0.92`** | `0.45(0.86) + 0.55(0.92) = 0.893` | `+0.04` | **`0.933`** (`#1`) |
| General Financing Page (FR) | `0.89` | `0.31` | `0.45(0.89) + 0.55(0.31) = 0.571` | `+0.04` | `0.611` (`#2`) |

Notice how Hybrid slightly preferred the generic Financing page (`0.89` vs `0.86`), and the confident reranker cleanly promoted the exact Global BBA page to **`#1` (`0.933`)**!

#### Example 2 — Unsure Cross-Lingual Reranker (`max_rerank = 0.23 < 0.50` → `15% / 85%` blend)
Query (French): *"Comment obtenir l'aide au logement CAF ?"* against an **English-only** onboarding page, using Cloudflare fallback `bge-reranker-base` (which struggles on FR→EN pairs):

| Chunk | `S_hybrid` | `S_rerank` | Blend (`0.85 × H + 0.15 × R`) | Final Score |
| :--- | :---: | :---: | :---: | :---: |
| **CAF Housing Guide (EN-only)** | **`0.76`** | `0.18` | `0.85(0.76) + 0.15(0.18) = 0.673` | **`0.673`** (`#1` preserved!) |
| Unrelated Campus News (EN) | `0.52` | `0.23` | `0.85(0.52) + 0.15(0.23) = 0.477` | `0.477` (`#2`) |

> **📝 Note:** Look what would have happened **without** the `15%` confidence gate: raw reranker scores (`0.23` vs `0.18`) would have both **flipped the order wrong** AND dropped the top score below `0.25`, causing a false CRAG auto-fail! With the `85% / 15%` gate, the strong hybrid order is preserved (`0.673`) and flows safely into CRAG Tier 2.

---

## 4. How CRAG Scoring & 2-Tier Grading Work

**Location:** [`grade_relevance`](src/graph/nodes.py#L558-L607) and [`_needs_llm_grade`](src/graph/nodes.py#L165-L181)

CRAG does **not** invent a separate vector score — it inspects **`top_score = chunks[0].score`** (the `#1` chunk's final blended score from `retrieve`) and routes into **3 bands**:

![CRAG 2-Tier Grading Bands & Safety Escalation](docs/diagrams/step19-crag-bands.svg)

| Band on `chunks[0].score` | Tier Used | LLM Cost | What Happens |
| :--- | :--- | :---: | :--- |
| **`< 0.25`** (or `0` chunks) | **Tier 1 (auto-fail)** | `0` tokens (`< 1 ms`) | Immediately sets `relevant = False` → triggers `expand_query` (if `retry_count == 0`) or `refuse` (if already retried). |
| **`0.25` to `< 0.72`** | **Tier 2 (LLM judge)** | 1 utility LLM call (`router_model`) | Sends top 4 sanitized excerpts to `router_model`, which returns `{"relevant": true|false, "reason": "..."}`. |
| **`>= 0.72`** *(no safety trigger)* | **Tier 1 (auto-pass)** | `0` tokens (`< 1 ms`) | Immediately sets `relevant = True` → straight to `generate` (skips Tier-2 LLM & skips expansion). |
| **`>= 0.72`** *(WITH safety trigger)* | **Escalated to Tier 2** | 1 utility LLM call | Even a `0.88` score is **forced** into Tier-2 LLM review so near-misses can't sneak through! |

### The 3 Deterministic Safety Triggers ([`_needs_llm_grade`](src/graph/nodes.py#L165-L181))
Even if `chunks[0].score >= 0.72`, CRAG escalates to the Tier-2 LLM judge whenever:
1. **Missing 4-digit year:** The query contains a year like `2029` (`\b20\d{2}\b`) that does **not** appear anywhere in the top 3 retrieved chunks. *(Catches `"2029-2030 MiM fees"` matching `"2025-2026 MiM fees"` at `0.85`!)*
2. **Non-NEOMA French city:** The query mentions `lyon`, `marseille`, `bordeaux`, `lille`, `toulouse`, `nantes`, or `nice`. *(Catches `"NEOMA Lyon campus"` matching Reims/Rouen/Paris pages!)*
3. **Sensitive PII:** The query asks for `personal phone`, `home address`, `private email`, `téléphone personnel`, etc.

### What Tier 2 Actually Reads ([`_format_grader_excerpt`](src/graph/nodes.py#L156-L162))
- Takes the top **`4`** chunks (`chunks[:4]`).
- For each chunk, sends:
  1. The first **`1,200` chars** of the full parent section (`ch.context_text[:1200]`), sanitized against prompt injection (`sanitize_context_text`).
  2. **Plus** `[Matched excerpt]: {ch.child_text}` if the exact matched child chunk sat deeper than char `1200` in a large parent (so deep facts in long PDF tables are never cropped out!).
- **Fail-closed JSON rule:** If the LLM outputs malformed/non-JSON text (e.g., due to an injection attempt or hiccup), CRAG sets `relevant = False` (`grader_invalid_json_fail_closed`) instead of letting garbage pass.

---

## 5. Four End-to-End Walkthrough Examples

### Scenario A — Clean High-Confidence Match (Fast Path)
- **Question:** `"Quels sont les frais de scolarité du Global BBA ?"`
- **Pass 1:** Hybrid + Reranker + `+0.04 FR` bonus → `chunks[0].score = 0.933`.
- **CRAG:** `0.933 >= 0.72` and `_needs_llm_grade()` is `False` → **Tier 1 auto-pass (`0.3 ms`, `0` LLM tokens)**.
- **Result:** Straight to `generate` → cited French answer (`14 500 €`) + cached in Qdrant. **No expansion, no Pass 2.**

### Scenario B — High-Score Near-Miss Trap (Safety Trigger + Retry + Refusal)
- **Question:** `"What are the 2029-2030 MiM tuition fees?"`
- **Pass 1:** Matches the `2025-2026 MiM tuition` page with a high blended score `0.84`.
- **CRAG (Pass 1):** `0.84 >= 0.72`, **BUT** `"2029"` is missing from `chunks[:3]` → `_needs_llm_grade()` returns `True` → **escalates to Tier 2** → judge sees only 2025–2026 fees → returns `{"relevant": false}`.
- **Retry (`retry_count = 0 < 1`):** `expand_query` generates `2 EN + 2 FR` rewrites → Pass 2 runs `_safe_batch_embed(4)` → searches all 4 (`top_k=5` each) → merges & caps to 15 → reranks once against original question → returns top 5.
- **CRAG (Pass 2):** `"2029"` is still absent → Tier 2 again returns `{"relevant": false}`.
- **Exhausted (`retry_count = 1`):** Routes to `refuse` → honest refusal, **`sources=[]`**, `0` primary LLM tokens, **not cached**.

### Scenario C — Weak Phrasing Rescued by Expansion
- **Question:** `"Does NEOMA have a night bus from downtown?"`
- **Pass 1:** Exact terms aren't in the English pages; top chunk scores `0.48`.
- **CRAG (Pass 1):** `0.48` is in `0.25–0.72` → **Tier 2 judge** checks top 4 excerpts → sees no night-bus info → returns `{"relevant": false}`.
- **Retry:** `expand_query` creates French rewrites containing `"bus de nuit"` / `"transports nocturnes NEOMA Reims Rouen"` → Pass 2 finds the French student guide chunk via BM25 + dense → reranks all ≤15 chunks → French transit chunk jumps to `#1` with score `0.78`.
- **CRAG (Pass 2):** `0.78 >= 0.72` (no safety triggers) → **Tier 1 auto-pass** → `generate` answers in English using the French source with its official URL!

### Scenario D — Arabic Query (Multi-Language Pass 1)
- **Question:** `"ما هي منحة CROUS للمستوى الرابع في برنامج PGE؟"`
- **`classify_intent`:** Detects `AR` → in **one** router call classifies `neoma_question` AND translates into **1 EN + 1 FR** (`translated_queries = [en_q, fr_q]`).
- **`retrieve` (Pass 1):** Calls `_safe_batch_embed([en_q, fr_q])` (1 POST) → searches both (`per_query_k = 10` each) → deduplicates & sorts by score → caps to `15` → reranks **once** against `en_q` (`translated_queries[0]`) → blends (`55% / 15%`) → top `5`.
- **CRAG → `generate`:** Passes → `PRIMARY_CHAT` reads the EN/FR sources and writes the final grounded answer in **Arabic** with the official PDF URL.

---

## 6. One-Minute Cheat Sheet

| Stage | How many API calls? | How many chunks? | Key Threshold / Rule |
| :--- | :---: | :---: | :--- |
| **`_safe_batch_embed`** | `1` batched POST (or `0` if `embed_degraded`) | `2` (AR Pass 1) or `4` (Pass 2) queries | On error → returns `[[]]` so BM25 takes over (`0.70 * bm25_norm`). |
| **`expand_query`** | `1` `router_model` call | Produces `2 EN + 2 FR` (`4` queries) | Only runs if Pass 1 fails CRAG (`max_retries = 1`). |
| **Pass 2 `retrieve`** | `1` embed + `4` hybrid Qdrant searches + `1` rerank | `5` (Pass 1) + `4 × 5` → dedup → cap **`15`** → top **`5`** | Reranks **once** against `translated_queries[0]` or original `question`. |
| **Reranker Blend** | `1` cross-encoder call per pass | `15` → `5` | `55%` reranker if `max_rerank >= 0.50`; `15%` if `< 0.50`. |
| **CRAG `grade_relevance`** | `0` calls (Tier 1) or `1` `router_model` call (Tier 2) | Reads `chunks[0].score` (Tier 1) or top `4` excerpts (Tier 2) | `< 0.25` fail · `0.25–0.72` Tier 2 · `>= 0.72` pass (unless year/city/PII trigger). |
