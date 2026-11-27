# Visual Map: End-to-End RAG Pipeline, Sequence, and Decision Tree

> Source of truth: [rag-techniques-guide](./README.md) (Parts 01–06)

This visual reference connects all six parts of the RAG guide into three diagrams for fast reading and memorization:
1. **The Full Architecture Flow** (Offline Ingestion -> Online Retrieval -> Post-Retrieval -> Reasoning)
2. **The Runtime Sequence** (Exact step-by-step order when a user asks a question)
3. **The 5-Gate Decision Tree** (How to pick the right RAG architecture for any problem)

---

## 1. The Complete End-to-End RAG Architecture Flow

```mermaid
flowchart TD
    subgraph S1["Stage 1: Offline Ingestion & Pre-Retrieval (Part 2)"]
        D["Raw Documents (PDFs, Manuals, Policies)"] --> P["Parse & Chunk\n(Fixed / Recursive / Semantic / Layout-Aware / BookIndex)"]
        P --> C["Preserve Context\n(Overlap / Contextual Retrieval / Late Chunking / Parent-Child)"]
        C --> DB[("Indexes\nVector DB + BM25 + Parent DocStore / Knowledge Graph")]
    end

    subgraph S2["Stage 2: Query Entry & Intra-Retrieval (Part 3)"]
        Q["User Query"] --> R{"Adaptive / Intent Router\n(Skip DB, Simple RAG, or Deep Reasoning?)"}
        R -- "Greeting / Off-Topic" --> DIRECT["Direct Reply (0ms, No DB)"]
        R -- "Knowledge Query" --> QT["Optional Query Transform\n(Multi-Query / Sub-Questions / HyDE)"]
        QT --> DENSE["Dense Vector Search\n(Meaning & Synonyms)"]
        QT --> SPARSE["Sparse Search: BM25 / SPLADE\n(Exact Codes & Acronyms)"]
        DB -.-> DENSE
        DB -.-> SPARSE
        DENSE --> RRF["Reciprocal Rank Fusion (RRF, k=60)\nMerge into Coarse Top-K (e.g., 15-50)"]
        SPARSE --> RRF
    end

    subgraph S3["Stage 3: Post-Retrieval Refinement (Part 4)"]
        RRF --> RR["Re-Ranking\n(Cross-Encoder / ColBERT / ARDS)"]
        RR --> GATE{"Quality Gate & Filtering\n(CRAG / Self-RAG / RECOMP)"}
        GATE -- "Low Confidence" --> FALLBACK["Discard Bad Chunks\n(Web Search Fallback or Safe Refusal)"]
        GATE -- "High Confidence" --> COMP["Keep Top 3-5 Chunks\n(Expand to Parent / Compress Noise)"]
    end

    subgraph S4["Stage 4: Reasoning & Generation (Part 5)"]
        COMP --> MODE{"Reasoning Pattern"}
        MODE -- "Single-Pass" --> GEN["Grounded LLM Synthesis\n(Answer + Citations)"]
        MODE -- "Multi-Step / Missing Info" --> AGENT["Agentic Loop (LangGraph)\nEvaluate -> Rewrite Query -> Re-Retrieve"]
        AGENT -. "Retry Loop (Max 3)" .-> QT
        AGENT --> GEN
        MODE -- "Global / Structured Doc" --> GRAPH["GraphRAG (Leiden Map-Reduce)\nor BookRAG (Foraging + PageRank + Skyline)"]
        GRAPH --> GEN
    end
```

---

## 2. Runtime Execution Sequence (What Happens Step-by-Step)

```mermaid
sequenceDiagram
    participant U as User
    participant R as 1. Router
    participant QT as 2. Query Transform
    participant H as 3. Hybrid Search (Dense + BM25)
    participant CE as 4. Re-Ranker (Cross-Encoder)
    participant G as 5. Quality Gate (CRAG / Eval)
    participant L as 6. LLM Generator

    U->>R: Sends Question
    alt Greeting or Out-of-Scope
        R-->>U: Immediate Direct Reply (0ms)
    else Knowledge Inquiry
        R->>QT: Forward Query
        Note over QT: Optional: Multi-Query, Sub-Questions, or HyDE
        QT->>H: Dispatch Parallel Searches
        Note over H: Dense + BM25 merged via RRF (Top 15-50)
        H->>CE: Send Coarse Candidate Pool
        Note over CE: Joint Query-Chunk Attention -> Top 3-5
        CE->>G: Send Scored Chunks
        alt Sufficient Evidence (High Confidence)
            G->>L: Pass Verified (or Parent-Expanded) Context
            L-->>U: Grounded Answer with Citations
        else Ambiguous or Weak Evidence (Agentic / CRAG)
            G-->>QT: Rewrite Query and Loop Back (up to Max Retries)
        else Out-of-Scope / No Valid Evidence
            G-->>U: Safe Refusal or External Web Fallback
        end
    end
```

---

## 3. The 5-Gate Architecture Decision Tree (Part 6)

Use this flow to choose the simplest architecture that solves the problem without under-engineering or over-engineering:

```mermaid
flowchart TD
    START["New RAG Task"] --> G1{"Gate 1: Answered by a single\nparagraph or discrete table?"}

    G1 -- "Yes: Needs exact codes / IDs / laws" --> A1["Advanced RAG\nHybrid (Dense + BM25 + RRF)\n+ Cross-Encoder Re-Ranking"]
    G1 -- "Yes: General conceptual Q&A" --> A2["Baseline RAG\nDense Vector Search"]
    G1 -- "No" --> G2{"Gate 2: Needs 2-4 disjoint\nsections combined?"}

    G2 -- "Yes: Complex PDFs / tables / columns" --> A3["Layout-Aware Parsing (MinerU)\n+ Small-to-Big / Parent-Document"]
    G2 -- "Yes: Multi-part unstructured text" --> A4["Sub-Question Decomposition\n+ Parallel Hybrid Search + RRF"]
    G2 -- "No" --> G3{"Gate 3: Needs conditional logic,\nmissing info checks, or external tools?"}

    G3 -- "Yes" --> A5["Agentic RAG (LangGraph)\nStateGraph + Pure Routers\n+ Self-Corrective Reflection Loop"]
    G3 -- "No" --> G4{"Gate 4: Global thematic trends\nacross hundreds of documents?"}

    G4 -- "Yes" --> A6["Microsoft GraphRAG\nLeiden Communities\n+ Map-Reduce Summarization"]
    G4 -- "No: Long structured manuals\nwith cross-chapter links" --> A7["BookRAG\nBookIndex (Tree + Graph)\n+ Foraging + Skyline Ranker"]

    A1 & A3 & A5 & A6 --> G5["Gate 5: Mixed Workload?\nWrap with Adaptive RAG Classifier at Entry"]
```

---

## 4. Memorization Anchor: The 6-Step Sequence

Memorize the entire RAG lifecycle as six ordered stations:

1. **Ingest & Represent (Offline):** Cleanly parse documents, chunk without breaking meaning, and decide whether to decouple search size from generation size (Parent-Child / Late Chunking).
2. **Route (Gatekeeper):** Classify the incoming query first so greetings or off-topic requests never waste retrieval compute, and complex queries go to deeper pipelines.
3. **Transform Query (Optional):** If user wording is vague or multi-part, reshape it before searching (Multi-Query, Sub-Question Decomposition, or HyDE).
4. **Retrieve & Fuse (Coarse Recall):** Run Dense (meaning) + Sparse BM25 (exact codes) in parallel and merge by rank with **RRF (`k=60`)** to gather a wide candidate net (top 15–50).
5. **Re-Rank & Gate (Precision Filter):** Score candidates side-by-side with a **Cross-Encoder** (or ColBERT/ARDS) down to the top 3–5, then apply a **quality gate (CRAG / threshold)** to drop noise or trigger a fallback.
6. **Reason & Synthesize (Generation):** Generate a strictly grounded answer with citations — or, if evidence is incomplete or corpus-wide, escalate to an **Agentic reflection loop**, **GraphRAG Map-Reduce**, or **BookRAG foraging**.

---

## What This Part Means (Plain-English Conclusion)

Every production RAG system follows the same backbone: **prepare good chunks offline -> route the query -> cast a wide hybrid net -> filter down to the sharpest evidence -> verify quality -> generate (or loop if unsure)**. Rather than memorizing dozens of isolated buzzwords, placing each technique onto this 6-step sequence makes it clear *where* it sits, *what failure* it fixes, and *which gate* tells you when it is actually worth the extra latency and cost.
