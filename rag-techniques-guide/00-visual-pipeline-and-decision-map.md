# Visual Map: End-to-End RAG Pipeline, Sequence, and Decision Tree

> Source of truth: [rag-techniques-guide](./README.md) (Parts 01–06)

A clean visual reference built for instant readability in any Markdown viewer: one bird's-eye overview, four bite-sized stage diagrams, a step-by-step runtime flow, and a 5-gate decision map.

---

## 0. Bird's-Eye View: The 6-Station RAG Backbone

```text
  OFFLINE                         ONLINE (PER USER QUERY)
┌──────────────┐   ┌──────────┐   ┌────────────────┐   ┌──────────────┐
│ 1. Ingest    │──▶│ 2. Route │──▶│ 3. Hybrid      │──▶│ 4. Re-Rank   │
│ Clean & Index│   │ Gatekeep │   │ Dense + BM25   │   │ Cross-Encoder│
└──────────────┘   └──────────┘   └───────▲────────┘   └──────┬───────┘
                                          │                   │
                                    Retry │ (max 3)           ▼
                                          │            ┌──────────────┐
                                          └────────────│ 5. Quality   │
                                                       │ Gate (CRAG)  │
                                                       └──────┬───────┘
                                                              │ High conf.
                                                              ▼
                                                       ┌──────────────┐
                                                       │ 6. Generate  │
                                                       │ Answer + Cite│
                                                       └──────────────┘
```

| Station | Goal | Typical Output | Deep Dive |
| :--- | :--- | :--- | :--- |
| **1. Ingest (Offline)** | Parse, clean, and chunk docs without breaking meaning | Vectors + BM25 + metadata | [Part 02](./02-pre-retrieval-and-ingestion.md) |
| **2. Route** | Skip DB on small talk; direct complex queries | Direct reply or search query | [Part 03](./03-intra-retrieval-search-and-queries.md) |
| **3. Hybrid Search** | Cast a wide net (semantic meaning + exact keywords) | Coarse Top 15–50 via RRF (`k=60`) | [Part 03](./03-intra-retrieval-search-and-queries.md) |
| **4. Re-Rank** | Score query + chunk side-by-side for precision | Sharp Top 3–5 chunks | [Part 04](./04-post-retrieval-reranking-and-filtering.md) |
| **5. Quality Gate** | Drop off-topic chunks; retry or refuse if unsure | Verified context or safe refusal | [Part 04](./04-post-retrieval-reranking-and-filtering.md) |
| **6. Generate** | Synthesize a grounded answer with citations | Cited answer (or agent/graph loop) | [Part 05](./05-advanced-reasoning-agentic-and-graph.md) |

---

## 1. Stage-by-Stage Architecture Breakdown

### Stage 1: Offline Ingestion & Indexing ([Part 02](./02-pre-retrieval-and-ingestion.md))

```text
┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────────┐
│ Raw Docs     │──▶│ Clean &      │──▶│ Chunk & Add  │──▶│ Indexes          │
│ (HTML, PDFs) │   │ Parse Tables │   │ Context      │   │ Vector + BM25    │
└──────────────┘   └──────────────┘   └──────────────┘   └──────────────────┘
```

| Step | Main Options | Practical Pick |
| :--- | :--- | :--- |
| **Clean & Parse** | `trafilatura` (HTML), `Docling` / `PyMuPDF` (PDFs) | Strip nav/footers; keep tables as Markdown |
| **Chunking** | Heading + Recursive, Semantic, Layout-Aware, BookIndex | Split by headings first, then recursively (~250–400 tokens) |
| **Context** | Overlap, Breadcrumbs, Parent-Child, Late Chunking, Contextual | **Parent-Child + Breadcrumb** gives high recall at 0 LLM tokens |

---

### Stage 2: Query Entry & Hybrid Retrieval ([Part 03](./03-intra-retrieval-search-and-queries.md))

```text
                                     ┌───▶ [ Small Talk ] ──▶ Direct Reply (0ms)
┌────────────┐   ┌───────────────┐   │
│ User Query │──▶│ Intent Router │───┤
└────────────┘   └───────────────┘   │     ┌─▶ Dense Search (Meaning) ─┐
                                     └───▶ │                           ├──▶ RRF Merge
                                           └─▶ BM25 / SPLADE (Exact)  ─┘   (Top 15–50)
                                        ▲
                            (Optional Query Transform:
                             Multi-Query / Sub-Q / HyDE)
```

| Component | Role | Key Detail |
| :--- | :--- | :--- |
| **Intent Router** | Skips DB on greetings / out-of-scope | Pure rule/classifier or tiny fast LLM |
| **Query Transform** | Fixes vague or multi-part questions *(optional)* | Multi-Query, Sub-Questions, or HyDE |
| **Hybrid + RRF** | Semantic recall + exact codes/acronyms | `RRF(d) = sum(1 / (60 + rank))` avoids score-scale mismatch |

---

### Stage 3: Post-Retrieval Refinement & Quality Gate ([Part 04](./04-post-retrieval-reranking-and-filtering.md))

```text
                                               ┌──▶ High ──────▶ Top 3–5 (+ Parent)
┌───────────────┐   ┌──────────────┐   ┌───────┴────┐
│ Coarse Pool   │──▶│ Re-Ranker    │──▶│ Quality    │──▶ Weak ──▶ Rewrite & Retry
│ (Top 15–50)   │   │ Cross-Encoder│   │ Gate (CRAG)│
└───────────────┘   └──────────────┘   └───────┬────┘
                                               └──▶ Off-Topic ─▶ Safe Refusal
```

> **Tip:** Watch out for the **512-token truncation trap** on small cross-encoders—match your reranker's context length to your chunk size (e.g., multilingual `bge-reranker-v2-m3` for longer FR/EN chunks).

---

### Stage 4: Reasoning & Generation Modes ([Part 05](./05-advanced-reasoning-agentic-and-graph.md))

```text
                                       ┌──▶ Direct ──────▶ Single-Pass LLM ──┐
┌──────────────┐   ┌──────────────┐    │                                     │
│ Verified     │──▶│ Complexity   ├────┼──▶ Multi-Step ──▶ LangGraph Loop ───┼──▶ Answer
│ Top 3–5      │   │ Mode         │    │                                     │    + Citations
└──────────────┘   └──────────────┘    └──▶ Corpus-Wide ─▶ GraphRAG/BookRAG ─┘
```

---

## 2. Runtime Execution Sequence (Step-by-Step)

```text
Step 1  User ───────────▶ Router          Send question
        ├─ Small talk? ──▶ User           Instant direct reply (0ms, no DB)
        └─ Knowledge?  ──▶ Hybrid Search  Forward query (+ optional rewrite)

Step 2  Hybrid Search ──▶ Re-Ranker       Dense + BM25 merged via RRF (Top 15–50)
Step 3  Re-Ranker ──────▶ Quality Gate    Joint query-chunk scoring (Top 3–5)

Step 4  Quality Gate
        ├─ High conf. ──▶ LLM ──▶ User    Grounded answer + source citations
        ├─ Weak info  ──▶ Hybrid Search   Rewrite query & retry (max 3)
        └─ Out-of-scope ▶ User            Safe refusal ("I don't know")
```

---

## 3. The 5-Gate Architecture Decision Map ([Part 06](./06-decision-framework-and-tradeoffs.md))

Follow top-to-bottom and **stop at the first gate that solves your problem**:

```text
  [ New RAG Task ]
         │
         ▼
  Gate 1: Answered by a single passage or table?
    ├─ Exact codes / fees / laws ──▶ Advanced RAG (Hybrid + RRF + Re-Ranker)
    ├─ General conceptual Q&A ─────▶ Baseline RAG (Dense Vector Search)
    └─ No ▼
  Gate 2: Needs 2–4 disjoint sections or complex PDFs?
    ├─ Complex PDFs / tables ──────▶ Layout Parsing + Parent-Child
    ├─ Multi-part question ────────▶ Sub-Question Decomposition + Hybrid
    └─ No ▼
  Gate 3: Needs conditional logic, retries, or external tools?
    ├─ Yes ────────────────────────▶ Agentic RAG (LangGraph + CRAG Gate)
    └─ No ▼
  Gate 4: Needs global trends across hundreds of docs?
    ├─ Corpus-wide themes ─────────▶ Microsoft GraphRAG (Leiden + Map-Reduce)
    └─ Long structured manual ─────▶ BookRAG (Tree + Graph + Skyline)
         │
         ▼
  Gate 5 (Wrapper): Mixed trivial + complex queries?
    └─ Yes ────────────────────────▶ Wrap entry with Adaptive RAG Router
```

### Quick Architecture Comparison Table

| Gate | Trigger | Pick This Architecture | Cost / Latency |
| :---: | :--- | :--- | :--- |
| **1** | Single passage with exact IDs, fees, or acronyms | **Advanced RAG** (Hybrid + RRF + Re-Ranker) | Low–Medium |
| **1b** | Single passage, purely conceptual | **Baseline RAG** (Dense Vector Search) | Lowest |
| **2** | 2–4 sections or complex PDF tables | **Layout-Aware + Parent-Child** or **Sub-Questions** | Medium |
| **3** | Relevance checks, retries, or tool calls | **Agentic RAG** (LangGraph + CRAG Gate) | Medium–High |
| **4** | Global trends across hundreds of docs | **GraphRAG** or **BookRAG** | Highest |
| **5** | Mix of simple lookups + hard questions | Wrap with **Adaptive RAG Router** | Optimized |

---

## Takeaway

Every strong RAG system follows the same 6-station backbone: **clean structured chunks offline → route → hybrid search (recall) → re-rank (precision) → quality gate → grounded generation (or retry/refuse)**. Start at the simplest gate that passes your eval set, and only add higher-gate complexity when your evaluation failures prove you need it.
