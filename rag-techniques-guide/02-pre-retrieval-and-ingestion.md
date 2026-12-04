# Part 2: Pre-Retrieval and Ingestion Architectures — Chunking and Context Representation

> Source of truth: [rag-architectures-and-tradeoffs-reference.md](../rag-architectures-and-tradeoffs-reference.md) (Section 2) + extended ingestion patterns

Chunking constrains downstream RAG accuracy more than the embedding model itself. Naive slicing shatters context and scatters facts; structured ingestion preserves meaning, hierarchy, and tables before a single query runs.

---

## Ingestion Chunking Strategies (Uniform Reference)

### 1. Fixed-Size Chunking with Overlap
* **Mechanics:** Slices text strictly by static token/character counts (e.g., 500 tokens) with a 10%–20% sliding window overlap to retain boundary continuity.
* **Best Uses:** Quick baselines, uniform logs, or homogeneous plain text where formatting does not matter.
* **Pros:** Negligible CPU cost, deterministic chunk sizes, trivial to implement.
* **Cons:** Cuts mid-sentence, splits table headers from values, and strips qualifying context.

### 2. Recursive Character Text Splitting
* **Mechanics:** Splits text hierarchically using prioritized separators `["\n\n", "\n", ". ", " ", ""]` — trying paragraphs first, then lines, sentences, and spaces until chunks fit the target size (300–500 tokens).
* **Best Uses:** General prose, articles, and clean Markdown/HTML documents as a fast default splitter (or for carving child chunks inside larger sections).
* **Pros:** Very low CPU cost, keeps paragraphs and sentences intact, reliable general baseline.
* **Cons:** Blind to visual layouts, multi-column PDFs, and complex tables.

### 3. Semantic Chunking
* **Mechanics:** Splits text into sentences, embeds each sentence, computes adjacent cosine distance $\text{Distance}(s_i, s_{i+1}) = 1 - \cos(e(s_i), e(s_{i+1}))$, and places a chunk break wherever distance spikes past a percentile threshold (e.g., 90th–95th).
* **Best Uses:** Long narrative reports, essays, and research papers lacking explicit section headings.
* **Pros:** Keeps thematically unified discussions together (strong faithfulness gains over fixed slicing).
* **Cons:** Moderate embedding compute at ingestion; inconsistent chunk sizes (can create runaway huge chunks on uniform prose).

### 4. Document-Aware & Layout-Aware Parsing
* **Mechanics:** Uses visual/structural parsers (e.g., Docling, MinerU, PyMuPDF, or targeted DOM walkers) to detect headings ($H_1$–$H_3$), reading order, lists, and bounding-box tables, outputting structured Markdown/HTML before chunking.
* **Best Uses:** Brochures, fee schedules, legal contracts, SEC filings, and CMS web pages with tables and nested sections.
* **Pros:** Preserves tables, headings, and reading order; acts as the foundation that unlocks heading-aware chunking on PDFs and HTML alike.
* **Cons:** Higher compute/tuning effort (especially OCR/vision parsers); misclassified headings or columns can still leak noise.

### 5. Hierarchical Structure-Aware Indexing (BookIndex / BookRAG)
* **Mechanics:** Builds a heading-depth document tree ($H_1 \to H_2 \to H_3 \to$ leaf blocks) paired with an entity Knowledge Graph connected via bipartite Graph-Tree Links (GT-Links) and entity resolution.
* **Best Uses:** Long, heavily cross-referenced manuals, textbooks, and regulatory handbooks.
* **Pros:** State-of-the-art multi-hop navigation across distant chapters, tables, and figures.
* **Cons:** Very high ingestion compute/LLM cost and complex dual-store infrastructure (tree + graph + vectors).

### 6. Contextual Retrieval vs. Late Chunking
* **Mechanics:**
  * **Contextual Retrieval:** An LLM reads the whole document + each chunk at ingestion and prepends a 50–100 word situational summary before embedding. *(Free deterministic variant: prepend a metadata/heading breadcrumb.)*
  * **Late Chunking:** Passes the full document (up to 8,192+ tokens) through a long-context embedding model first, then mean-pools token embeddings within each chunk span: $e_{\text{chunk}} = \frac{1}{M}\sum_{j=1}^{M} v_j$.
* **Best Uses:** Corpora where short chunks lose meaning in isolation (e.g., policy clauses, fee bullets, multi-product specs).
* **Pros:** Retains whole-document awareness inside small chunks; Late Chunking achieves this with 0 LLM tokens.
* **Cons:** Contextual Retrieval incurs heavy upfront LLM token bills; Late Chunking locks you into specialized long-context models with token-level pooling.

### 7. Small-to-Big, Parent-Document & Sentence-Window Retrieval
* **Mechanics:** Decouples search size from LLM context size. Embeds small child chunks (~200–250 tokens) or sentences linked via `parent_id` to larger heading sections (~800–1,200 tokens) or $\pm N$ surrounding sentences; matches on children, returns parents to the LLM.
* **Best Uses:** Production knowledge bases, university/enterprise portals, and structured PDFs needing both pinpoint fact recall and surrounding policy context.
* **Pros:** Solves the precision-vs-context paradox at **0 LLM tokens**; works with any embedding model.
* **Cons:** Larger storage footprint (1.5x–2x for child vectors + parent store); risk of prompt bloat if several children expand to multiple large parents (deduplicate by `parent_id`).

### 8. Proposition Chunking (Dense X Retrieval)
* **Mechanics:** An LLM or propositionizer rewrites passages into standalone atomic single-fact sentences with all pronouns resolved (e.g., *"It costs €36k"* → *"NEOMA MiM tuition is €36,000"*).
* **Best Uses:** Factoid-dense compliance, legal, or policy QA where pronoun ambiguity ruins retrieval.
* **Pros:** Ultra-sharp vector matching; eliminates dangling-pronoun ambiguity.
* **Cons:** High upfront LLM token cost, 3x–5x more vectors, and risk of subtle rewording drift on official wording.

### 9. Agentic (LLM-Driven) Chunking
* **Mechanics:** Streams text to an LLM agent that maintains open topic buffers and decides whether each new sentence joins an existing chunk or starts a new titled chunk.
* **Best Uses:** Unstructured meeting transcripts, interview notes, and multi-topic support chats with no headings.
* **Pros:** Most human-like grouping on chaotic prose; can cluster scattered remarks on the same topic.
* **Cons:** Very high token cost, slow throughput, non-deterministic splits, and overkill on structured docs.

### 10. RAPTOR (Hierarchical Summary-Tree Indexing)
* **Mechanics:** Clusters leaf chunks (UMAP + GMM), summarizes each cluster with an LLM, and repeats recursively into a tree; queries search all tree levels at once (collapsed-tree retrieval).
* **Best Uses:** Books, research collections, and corpora needing both pinpoint lookups and macro-level summaries.
* **Pros:** Answers broad corpus-wide questions that flat chunking misses while retaining leaf detail.
* **Cons:** Expensive LLM summarization at ingestion; harder incremental updates when source docs change.

### 11. Neural Boundary Chunking (Learned Split Classifiers)
* **Mechanics:** A lightweight local transformer classifier (e.g., ModernBERT / Chonkie `NeuralChunker`) predicts topic-shift probabilities across tokens in one forward pass and splits above a threshold.
* **Best Uses:** Large volumes of plain prose, OCR dumps, or scraped articles lacking clean HTML/Markdown headings.
* **Pros:** Zero LLM API tokens, fast CPU inference, far more consistent chunk sizing than classic Semantic Chunking.
* **Cons:** Extra local model dependency; can suffer domain shift; redundant when clean headings already exist.

### 12. Doc2Query / Synthetic Question-Augmented Indexing
* **Mechanics:** Offline, a lightweight seq2seq model (`docT5query`) or small LLM generates 3–5 likely user questions per chunk and indexes them alongside (or pointing to) the chunk.
* **Best Uses:** Customer/student help centers where users ask colloquial questions against formal institutional text.
* **Pros:** Boosts both dense and BM25 recall on vague queries with zero extra query-time latency.
* **Cons:** Upfront generation cost and 1.5x–3x index growth; poor synthetic questions can skew retrieval.

### 13. Domain-Specific Chunking (AST Code Splitting & Table-Row Serialization)
* **Mechanics:**
  * **AST Code Splitting:** Parses source code (Tree-sitter) and splits cleanly along class/function boundaries.
  * **Table-Row Serialization:** Rewrites wide table rows into header-prefixed key-value sentences (e.g., *"PGE Year 2 — Level 4: €3,200 | Level 5: €6,400"*) alongside intact tables.
* **Best Uses:** Codebases/developer docs (AST) and wide fee, scholarship, or specification tables (Table-Row).
* **Pros:** Zero LLM tokens; preserves exact code scope and column-to-cell meaning in vector space.
* **Cons:** Requires format-specific parsing and clean upstream table extraction; slightly increases text size.

---

## Ingestion Strategy Comparison and Trade-offs

| Ingestion & Chunking Strategy | Compute & Cost | Storage Footprint | Retrieval Precision | Context Completeness | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Fixed-Size (500 tok / 50 ovlp)** | Negligible (CPU) | 1x | Moderate | Moderate–Low | Mid-sentence splits, broken tables |
| **2. Recursive Character Splitting** | Very Low (CPU) | 1x | Good | Good | Fails on complex PDFs & multi-column layouts |
| **3. Semantic Chunking** | Moderate (Sentence embeds) | 1.1x–1.3x | High | High | Uneven sizes; runaway chunks on uniform prose |
| **4. Layout-Aware Parsing** | Medium–High (DOM / Vision) | 1.2x + tables | Very High | Very High | Misclassified headers or reading-order errors |
| **5. BookIndex (Tree + KG)** | Very High (Vision + LLM KG) | High (Vec + Graph) | State-of-the-Art | State-of-the-Art | High ingestion latency & infra complexity |
| **6a. Contextual Retrieval** | Very High (LLM per chunk) | 1.2x–1.5x | Very High | Excellent | High upfront LLM token bill |
| **6b. Late Chunking** | Moderate (Long-ctx embed) | 1x | High | High | Requires specialized token-pooling models |
| **7. Small-to-Big / Parent-Child** | Low–Moderate (0 LLM tok) | 1.5x–2.0x | Very High | Excellent | Prompt bloat if duplicate parents aren't deduped |
| **8. Proposition Chunking** | Very High (LLM rewrite) | 3x–5x | Very High | Moderate | Token cost; rephrasing drift on strict policies |
| **9. Agentic Chunking** | Very High (LLM per block) | 1x | High | Very High | Slow, non-deterministic, overkill on structured docs |
| **10. RAPTOR (Summary Tree)** | Very High (Cluster + LLM) | 1.5x–2.5x | High (Multi-scale) | Excellent | Expensive incremental updates on doc edits |
| **11. Neural Boundary Chunking** | Low (Local classifier) | 1x | High | High | Domain shift on specialized layouts |
| **12. Doc2Query / Synthetic Qs** | Moderate–High (Offline gen) | 1.5x–3x | Very High (Colloquial) | High | Narrow/off-target questions biasing recall |
| **13. Domain (AST / Table-Row)** | Very Low (0 LLM tok) | 1.1x–1.4x | Very High (Code/Tables) | Very High | Needs clean upstream code/table parsing |

---

## Core Execution Sequences

### A. Recursive Character Chunking
1. Load clean text/Markdown and supply separators `["\n\n", "\n", ". ", " ", ""]`.
2. Split on the highest-priority separator until chunks fit target size; apply ~10%–15% overlap.
3. Attach metadata (`url`, headings, offsets) and commit vectors + payloads to the vector DB.

### B. Small-to-Big (Parent-Document) Pipeline
1. **Parents:** Split layout-aware Markdown along `#`/`##` headings (~800–1,000 tokens, tables atomic), assigning each a `parent_id`.
2. **Children:** Recursively split each parent into ~250-token children (~10% overlap), tagged with `parent_id` (+ optional deterministic metadata breadcrumb).
3. **Dual Store:** Index child embeddings in the vector DB; store full parents in a parent store keyed by `parent_id`.
4. **Query Time:** Match top-$k$ children → deduplicate their `parent_id`s → fetch and pass full parent sections to the LLM.

### C. Late Chunking Pipeline
1. Pass an unchunked long section (up to 8,192+ tokens) through a long-context transformer encoder to get cross-attended token hidden states.
2. Map target chunk spans (~300 tokens) onto the token sequence and mean-pool each span's token vectors: $e_{\text{chunk}} = \frac{1}{M}\sum_{j=1}^{M} v_j$.
3. Store the resulting globally contextualized chunk vectors in the vector DB.

---

## What This Part Means (Plain-English Conclusion)

How documents are parsed and sliced **before** any query runs sets the accuracy ceiling of your RAG system. Cheap baselines (**Fixed-Size**, **Recursive**) work on plain prose; **Layout-Aware Parsing** unlocks clean headings and tables on real HTML/PDFs; **Parent-Child + Breadcrumbs** delivers pinpoint recall with full LLM context at zero token cost; and heavier LLM/graph methods (**Contextual Retrieval**, **Proposition**, **RAPTOR**, **BookIndex**) are targeted upgrades when budget and corpus complexity justify them.
