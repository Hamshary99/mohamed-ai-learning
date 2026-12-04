# Part 3: Intra-Retrieval Architectures — Search Paradigms and Query Orchestration

> Source of truth: [rag-architectures-and-tradeoffs-reference.md](../rag-architectures-and-tradeoffs-reference.md) (Section 3)

Retrieval strategy represents the core operational engine of any RAG pipeline. If the retrieval module fails to place relevant context into candidate pools, downstream language models cannot synthesize factually grounded responses. Modern production architectures combine distinct retrieval modalities to balance conceptual understanding with exact lexical precision.

---

## Search Mechanisms: Dense, Sparse, and Hybrid

### 1. Dense Vector Retrieval (Bi-Encoder Embeddings)
Dense retrieval maps queries and document chunks into a shared continuous high-dimensional vector space (typically 768 to 3,072 dimensions).

* **Mechanics**: A pre-trained transformer bi-encoder independently converts the query and text chunks into dense vectors. At inference time, an Approximate Nearest Neighbor (ANN) index (such as Hierarchical Navigable Small World, or HNSW) searches the database using vector distance metrics, primarily Cosine Similarity or Dot Product:
  $$\text{Cosine Similarity}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$$
* **Strengths**: Excels at semantic matching, paraphrasing, multilingual alignment, and understanding abstract conceptual intent.
* **Failure Modes**: Vulnerable to exact keyword mismatches, numerical data, financial line items, statutory codes, and domain-specific acronyms. For example, a query searching for a specific form number (e.g., *"Form SG-402 cancellation"*) can retrieve unrelated housing paragraphs because the dense embedding model treats the alphanumeric code as an obscure, low-salience token.

### 2. Sparse Lexical Retrieval (BM25 and SPLADE)
Sparse retrieval models represent text as high-dimensional, sparse vectors where each dimension corresponds to a specific vocabulary term.

* **BM25 Mechanics**: Best Matching 25 (BM25) calculates relevance by combining term frequency ($TF$) with inverse document frequency ($IDF$), penalized by document length normalization:
  $$\text{Score}_{\text{BM25}}(D, Q) = \sum_{i=1}^{N} IDF(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
  Where $|D|$ is document length, $\text{avgdl}$ is the average document length across the corpus, $k_1$ calibrates term frequency saturation, and $b$ controls length normalization penalties.
* **SPLADE Mechanics**: Sparse Lexical and Expansion Models (SPLADE) use a transformer encoder to predict lexical expansion terms beyond those explicitly present in the input text. By assigning learned weights to both existing words and contextually relevant synonyms, SPLADE bridges exact keyword matching with semantic expansion while retaining sparse index retrieval speed.
* **Strengths**: Infallible exact-term lookup, deterministic acronym recognition, and zero embedding drift on out-of-distribution jargon.
* **Failure Modes**: Total inability to generalize across vocabulary gaps. If a user asks *"How do I make my database faster?"*, BM25 misses highly relevant documents titled *"Optimizing query execution plans"* because zero keywords overlap.

### 3. Hybrid Search with Reciprocal Rank Fusion (The Production Default)
Hybrid retrieval executes dense vector search and sparse lexical search in parallel, merging their separate candidate lists into a unified ranking.

* **The Score Scale Incompatibility Trap**: BM25 relevance scores are unbounded positive numbers (frequently ranging from 4.0 to 45.0+ depending on corpus size), whereas cosine similarity outputs normalized floats bounded between -1.0 and 1.0. Directly summing or averaging raw scores allows the magnitude of the BM25 score to completely overpower the dense vector score.
* **Reciprocal Rank Fusion (RRF)**: RRF circumvents score scale incompatibility by evaluating candidates strictly on their ordinal rank positions rather than raw scores:
  $$RRF(d) = \sum_{m \in M} \frac{1}{k + r_m(d)}$$
  Where $M$ is the set of retrieval systems (dense and sparse), $r_m(d)$ is the rank position of document $d$ within system $m$, and $k$ is a smoothing constant conventionally set to 60.
* **Convex Combination Alternative**: When vector search engines support native Min-Max score normalization, weighted linear combination can be applied:
  $$S_{\text{hybrid}}(d) = \alpha \cdot S_{\text{dense}}(d) + (1 - \alpha) \cdot S_{\text{sparse}}(d)$$
  Where $\alpha \in [0.0, 1.0]$ is tuned to balance semantic versus keyword priority (commonly 0.6 dense and 0.4 sparse).

---

## Query Transformation and Expansion Techniques

Real-world user queries are frequently underspecified, colloquial, or grammatically disjointed from the phrasing utilized in authoritative technical documentation. Query transformation techniques remodel the query before invoking the retrieval index.

### 1. Multi-Query Expansion
An LLM analyzes the user prompt and generates three to five alternative phrasings representing different perspectives or specialized domain vocabularies.

* **Mechanics**: Each generated variation is submitted to the retrieval index independently. The resulting candidate lists are deduplicated and merged using Reciprocal Rank Fusion. This technique captures documents that align with different semantic formulations of the same underlying intent.

### 2. Sub-Question Decomposition
Complex multi-hop questions often require combining facts scattered across different documents.

* **Mechanics**: An LLM decomposes a compound query into discrete, single-hop sub-questions. For example, the query *"What is the difference in tuition refund policies between undergraduate students and graduate researchers on fellowship?"* is partitioned into:
  1. *"What is the tuition refund policy for undergraduate students?"*
  2. *"What is the tuition refund policy for graduate fellowship researchers?"*
  The system executes separate retrieval passes for each sub-question, collects the evidence chunks, and synthesizes the comparative answer.

### 3. Hypothetical Document Embeddings (HyDE)
HyDE bridges the semantic gap between a brief question and a comprehensive answer passage.

* **Mechanics**: Instead of embedding the user's question directly, an LLM is prompted to hallucinate a plausible, hypothetical answer to the query without external context. Although the hypothetical answer may contain factual errors, its linguistic style, vocabulary distribution, and grammatical structure closely mirror authentic answer passages. The system embeds this hypothetical document and executes vector search against the corpus, shifting the mathematical comparison from a *question-document similarity* space to a more aligned *document-document similarity* space.
* **Reverse HyDE**: Rather than generating answers at runtime, Reverse HyDE prompts an LLM during the offline ingestion phase to generate multiple hypothetical questions that each document chunk could answer. These synthetic questions are stored as searchable metadata vectors linked to the chunk.

---

## Retrieval Strategy Comparison and Trade-offs

| Retrieval & Search Strategy | Query-Time Latency | Compute & Token Cost | Keyword Matching Accuracy | Semantic Nuance Handling | Primary Operational Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Dense Vector Only** | Fast (50 ms – 150 ms) | Low (1 query embedding call) | Poor (Fails on IDs and acronyms) | Excellent | Semantic hallucination; misses exact alphanumeric codes |
| **Sparse BM25 Only** | Ultra-Fast (10 ms – 50 ms) | Zero LLM token cost | Perfect for exact terms | None (Zero conceptual awareness) | Vocabulary mismatch; misses synonyms and paraphrased intent |
| **Hybrid (Dense + BM25 + RRF)** | Fast (60 ms – 200 ms) | Low (1 embedding call + dual index query) | Excellent | Excellent | Requires maintaining dual indexes; tokenization discrepancies between models |
| **Multi-Query Expansion** | Moderate (400 ms – 1.0 s) | Moderate (1 LLM generation call) | High | Very High | Multiplies retrieval database load by $N$ concurrent queries |
| **Sub-Question Decomposition** | High (1.0 s – 3.0 s) | High (1 LLM decomposition + $N$ parallel queries) | Very High | Excellent on Multi-Hop | Slows down simple queries if applied indiscriminately |
| **HyDE** | Moderate to High (600 ms – 1.5 s) | Moderate (1 LLM hypothetical generation) | Moderate | High | If hypothetical generation is completely off-topic, retrieval drifts into irrelevant corpus regions |

---

## Execution Sequences: Intra-Retrieval Pipelines

### Execution Sequence: Hybrid Retrieval with Reciprocal Rank Fusion
1. **Query Ingestion**: Receive sanitized user search query string $Q$.
2. **Parallel Dispatch**:
   * **Thread A (Dense Path)**: Pass $Q$ to dense bi-encoder model; execute HNSW vector similarity search against ChromaDB/Pinecone to fetch top-$k$ candidates (e.g., $k=50$).
   * **Thread B (Sparse Path)**: Tokenize $Q$ using lexical analyzer; execute BM25 inverted index query to fetch top-$k$ candidates (e.g., $k=50$).
3. **Score Normalization and Rank Extraction**: Discard raw similarity scores; extract ordinal rank indices $r_{\text{dense}}(d)$ and $r_{\text{sparse}}(d)$ for every retrieved chunk.
4. **Reciprocal Rank Fusion**: Iterate through the union of candidate document IDs. Compute unified RRF score using constant $k=60$:
   $$RRF(d) = \frac{1}{60 + r_{\text{dense}}(d)} + \frac{1}{60 + r_{\text{sparse}}(d)}$$
5. **Candidate Truncation**: Sort documents in descending order of unified RRF score. Truncate the list to the top candidate pool (e.g., top 15 candidates) for downstream re-ranking.

### Execution Sequence: Hypothetical Document Embeddings (HyDE)
1. **Prompt Formulation**: Construct generation prompt instructing the LLM: *"Write a technical passage answering the following query: {Q}"*.
2. **Hypothetical Generation**: LLM generates synthetic candidate passage $P_{\text{hypo}}$.
3. **Synthetic Embedding**: Pass $P_{\text{hypo}}$ through the dense bi-encoder model to generate embedding vector $v_{\text{hypo}}$.
4. **Vector Similarity Search**: Interrogate the vector database using $v_{\text{hypo}}$ via cosine similarity search.
5. **Context Assembly**: Retrieve the nearest actual document chunks $D_1, \dots, D_k$ corresponding to the vector neighborhood of the hypothetical answer.
6. **Prompt Delivery**: Inject the genuine retrieved document chunks into the final generation prompt for authoritative response synthesis.

---

## Production Implementation Notes: Baseline RAG Retrieval Chain & Strict Semantic Cache

Before layering on LLM-driven query transformations (Multi-Query Expansion, HyDE), a reliable baseline retrieval chain needs two foundations: a **traceable Parent-Child retrieval path** and a **strict semantic cache** that cuts latency and LLM token spend without returning wrong lookalike answers.

### 1. The 4-Step Baseline Retrieval Chain (Small-to-Big)

```text
  User Query (FR or EN)
          │
          ▼
  [Step 1] Embed Query ──────────▶ 1024d unit vector (Cloudflare @cf/baai/bge-m3)
          │
          ├──▶ [Optional] Strict Semantic Cache Check (Qdrant `neoma_query_cache`)
          │        ├── HIT  (cosine >= 0.94 + same digits/entities + fresh corpus) ──▶ Return cached answer (0 LLM tokens)
          │        └── MISS ──┐
          │                   ▼
  [Step 2] Search Children ◀──┘   Oversample top_k * 2 small child chunks in Qdrant (Distance.COSINE)
          │
          ▼
  [Step 3] Expand to Parents      Deduplicate by parent_id; swap child text for full section from parents.jsonl (O(1))
          │
          ▼
  [Step 4] Format Context         Assemble numbered [Source i] blocks (URL, Lang, Program, Year) -> LLM Prompt
```

* **Step 1 — Query Embedding (`embed_query`):** Converts the raw question into a unit-length dense vector (`||v|| = 1.0`). Normalizing once lets Qdrant execute Cosine ranking at SIMD Dot-Product speed.
* **Step 2 — Oversampled Child Search (`search_children`):** Searches small ~250-token child chunks (sharp semantic focus) with `limit = top_k * 2`. Oversampling ensures that if two sibling children from the same section match, deduplicating them still leaves `top_k` distinct parent sections.
* **Step 3 — Parent Deduplication & Expansion (`expand_to_parents`):** Keeps the highest-scoring child per `parent_id` and replaces the short child snippet with its full parent section from an in-memory `parents.jsonl` dictionary (`~0.07 ms`). For example, an English query on NEOMA's Erasmus+ 2021-2027 strategy matched the French-only policy PDF at rank `#1` (`0.7838`) and expanded from a `963`-character child to the full `2,417`-character parent section.
* **Step 4 — Structured Context Assembly (`format_context`):** Prefixes every expanded parent with `[Source i] | URL | Lang | Program | Year` and returns a deduplicated URL list so the LLM can ground and cite every claim.

### 2. Strict Semantic Query Caching (Zero Extra Infrastructure)

Because every incoming query is already embedded for retrieval, a second lightweight Qdrant collection (`neoma_query_cache`) provides semantic caching for zero additional infrastructure cost. However, naive similarity-only caching is dangerous in factual domains: *"CROUS Level 4 exemption"* and *"CROUS Level 5 exemption"* can score very high cosine similarity despite having completely different answers.

To make semantic caching safe, four strict gates are enforced in sequence:

1. **Empirically Calibrated Cosine Threshold (`>= 0.94` for `bge-m3`):** Live calibration against `bge-m3` showed a near-identical paraphrase scored `0.9577` (rejected at `0.96`, accepted at `0.94`), while a single-digit swap (`Level 4` vs. `Level 5`) scored `0.9180` and a program swap (`PGE` vs. `Global BBA`) scored `0.8374`.
2. **Deterministic Digit & Entity Guard:** Extract all numbers, intake years (`2026`, `2027`), campuses (`reims`, `rouen`, `paris`), and program/domain acronyms (`bba`, `mim`, `pge`, `crous`, `caf`, `erasmus`). Reject any cache candidate whose extracted guard set does not match the incoming query — even at `1.00` cosine similarity.
3. **Corpus-Version Auto-Invalidation:** Tag every cached entry with a short SHA-256 fingerprint of `chunks.jsonl` (`corpus_version`). Whenever a re-crawl updates fees or deadlines, the fingerprint changes and old cached answers are ignored automatically.
4. **TTL & Evaluation Bypass:** Expire entries after a fixed TTL (e.g., 7 days) and disable the cache (`SEMANTIC_CACHE_ENABLED=false`) during evaluation runs so benchmarks always measure real retrieval and prompt changes.

### 3. Measured Hybrid Weight Sweet Spot (Bridge to Query Expansion)

On the 20-question bilingual benchmark (`7 EN`, `7 FR`, `6 cross-lingual`), sweeping linear fusion (`alpha * norm(Dense) + (1 - alpha) * norm(BM25)`) confirmed a clear trade-off curve:

* **Pure Dense (`1.00 / 0.00`):** `19/20` Hit@1 (`MRR@5 = 0.950`, `6/6` cross-lingual) — missed exact acronym `"Global BBA"` (`#6`) because generic terms (*"frais de scolarité"*, *"campus"*) dominated the sentence average.
* **Sweet Spot (`0.65 Dense / 0.35 BM25`):** `20/20` Hit@1, `20/20` Hit@5, `MRR@5 = 1.000`, `6/6` cross-lingual (`Global BBA` jumped `#6 -> #1`).
* **Too Much BM25 (`<= 0.35 Dense`):** Cross-lingual Hit@1 dropped (`6/6 -> 5/6`) because French and English queries share few exact lexical tokens.

**When to add Query Expansion next:** Once the baseline chain, hybrid `0.65 / 0.35` fusion, and evaluation suite are measured on the full corpus, **Multi-Query Expansion** or **Sub-Question Decomposition** becomes worthwhile specifically for vague or multi-part student queries (e.g., *"Compare Global BBA and MiM tuition and campuses"*), where a single vector cannot cover two distinct targets at once.

---

## What This Part Means (Plain-English Conclusion)

Intra-retrieval is the **search engine** of RAG. Pure vector search understands meaning but fails on exact codes and acronyms; pure keyword search (BM25) nails exact terms but misses synonyms. Combining both in **Hybrid Search with RRF** is the production default because it blends rank positions cleanly without score-scale distortion. When user questions are vague, multi-part, or phrased differently from the source documents, **Query Transformation** techniques (Multi-Query, Sub-Question Decomposition, and HyDE) reshape the query before searching — trading extra LLM latency for higher recall.
