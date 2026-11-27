# Part 2: Pre-Retrieval and Ingestion Architectures — Chunking and Context Representation

> Source of truth: [rag-architectures-and-tradeoffs-reference.md](../rag-architectures-and-tradeoffs-reference.md) (Section 2)

The choice of chunking strategy constrains downstream retrieval accuracy more than the selection of the underlying vector embedding model. Naive chunking partitions documents at arbitrary character boundaries, shattering semantic context and scattering related facts across separate chunks. Advanced pre-retrieval strategies restructure raw unstructured documents into high-fidelity representations that preserve local nuances and document-level topology.

---

## Ingestion Chunking Strategies: Mechanics and Nuances

### 1. Fixed-Size Chunking with Overlap
Fixed-size chunking divides text into segments of static token or character lengths, applying a sliding window overlap (typically 10% to 20%) to preserve boundary continuity.

* **Mechanics**: The parser counts tokens using a tokenizer (such as Byte-Pair Encoding) and slices the string at strict boundaries regardless of linguistic syntax. Overlap ensures that a sentence split between chunk $N$ and chunk $N+1$ retains some cross-boundary visibility.
* **Limitations**: Fixed slicing frequently severs mid-sentence thoughts, separates table headers from numerical cells, and strips isolated statements of their surrounding qualifying context.

### 2. Recursive Character Text Splitting
Recursive chunking respects the natural semantic structure of human writing by attempting to split text using a prioritized list of structural separators.

* **Mechanics**: The algorithm operates recursively over a hierarchical separator list, typically:
  ```python
  separators = ["\n\n", "\n", ". ", " ", ""]
  ```
  The splitter first attempts to partition text along double line breaks (paragraphs). If a resulting paragraph exceeds the maximum target chunk size (typically 300 to 500 tokens), it recurses to single line breaks, then sentence-ending periods, and finally spaces. This ensures that paragraphs and sentences remain intact as coherent atomic blocks whenever possible.

### 3. Semantic Chunking
Semantic chunking dynamically determines split locations based on semantic coherence rather than arbitrary token counts.

* **Mechanics**:
  1. The raw text is first segmented into individual sentences using sentence boundary detectors (such as spaCy or NLTK).
  2. Each sentence is embedded into a dense vector space using a fast embedding model.
  3. The algorithm calculates the cosine distance between adjacent sentence embedding vectors:
     $$\text{Distance}(s_i, s_{i+1}) = 1 - \cos(e(s_i), e(s_{i+1}))$$
  4. When the cosine distance spikes above a defined percentile threshold (e.g., the 90th or 95th percentile of distances across the document), the algorithm detects a topical shift and places a chunk boundary.
* **Impact**: Semantic chunking achieves faithfulness improvements up to 70% over naive fixed chunking on research papers and narrative reports because every chunk represents a unified thematic discussion.

### 4. Document-Aware and Layout-Aware Parsing
Complex enterprise documents (such as legal contracts, scientific papers, and financial SEC 10-K filings) convey meaning through multi-modal visual hierarchy: headings, nested sections, borderless tables, and sidebars.

* **Mechanics**: Layout-aware parsers (such as MinerU or Docling) discard raw optical character extraction in favor of vision-based layout analysis backbones. Document pages are segmented into typed blocks: Title, Text, Table, and Image. Bounding boxes and font sizes are analyzed to detect hierarchical heading levels ($H_1, H_2, H_3$), preserving document reading order and converting complex financial tables into structured Markdown or HTML tables.

### 5. Hierarchical Structure-Aware Indexing (The BookIndex Architecture)
Introduced in BookRAG, the BookIndex unifies two complementary representations: an explicit structural document tree and an entity-level knowledge graph.

* **Mechanics**:
  1. **Tree Construction**: Parsed layout blocks are assembled into a hierarchical tree based on section heading depth ($H_1 \to H_2 \to H_3$). Each leaf node represents a concrete layout primitive (text paragraph, table, or figure).
  2. **Graph Construction**: Fine-grained domain entities and relationships are extracted from leaf nodes. Coreferent entities across different chapters (such as acronyms and their full titles) are resolved and merged using gradient-based entity resolution, isolating candidate clusters where similarity scores drop sharply.
  3. **Graph-Tree Links (GT-Links)**: A bipartite mapping matrix links each knowledge graph entity to the specific tree nodes from which it was extracted, creating multi-modal information patches connected by semantic information scents.

### 6. Late Chunking vs. Contextual Retrieval
Both techniques address context loss, but they resolve it at fundamentally different computational stages:

* **Contextual Retrieval (Pre-Embedding Prompting)**: An LLM inspects the entire document alongside each individual chunk during ingestion. The model generates a concise 50-to-100-word situational summary explaining where the chunk sits within the broader document narrative (e.g., *"This chunk discusses contract termination penalties under Section 4 of the 2026 Housing Agreement"*). This context string is prepended directly to the chunk text before embedding and indexing. It dramatically improves retrieval precision but incurs significant upfront LLM token costs during ingestion.
* **Late Chunking (Post-Attention Embedding Pooling)**: Instead of chunking text prior to embedding, the entire document (or large multi-thousand-token section) is passed through a long-context transformer embedding model (such as modern bi-encoders supporting 8,192+ context windows). The self-attention mechanism computes token-level representations that incorporate bidirectional cross-attention across the entire document. Afterward, boundary chunks are delineated, and the embedding for each chunk is calculated by mean-pooling only the token embeddings residing within its boundary window. Every chunk retains holistic document context without generating extra text or incurring LLM API costs.

### 7. Small-to-Big, Parent-Document, and Sentence-Window Retrieval
This family of techniques decouples the text segment used for vector matching from the text segment supplied to the LLM generator.

* **The Core Paradox**: Small chunks (100 to 200 tokens) yield superior retrieval precision because their dense vector embeddings are concentrated on specific concepts without noise dilution. However, small chunks lack surrounding context, leaving the generative LLM unable to synthesize complete answers. Conversely, large chunks (1,000+ tokens) contain adequate context but produce diffused vector embeddings that fail top-$k$ similarity thresholds.
* **The Solution**:
  * **Sentence-Window Retrieval**: Embed individual sentences. When a sentence is retrieved, the pipeline dynamically fetches a sliding window of $N$ preceding and $N$ succeeding sentences from metadata to feed the LLM.
  * **Parent-Document Retrieval**: Split documents into small child chunks (e.g., 200 tokens) linked via metadata IDs to large parent blocks (e.g., 1,000 tokens or full sections). Vector search matches against child chunks, but the retrieval layer automatically substitutes and returns the corresponding parent blocks into the generation context.

---

## Ingestion Strategy Comparison and Trade-offs

| Ingestion & Chunking Strategy | Preprocessing Compute & Cost | Storage Footprint | Retrieval Precision | Context Completeness | Primary Failure Mode |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Fixed-Size (500 tokens / 50 overlap)** | Negligible (CPU string ops) | Baseline (1x vectors) | Moderate | Moderate to Low | Mid-sentence semantic splits, table fragmentation |
| **Recursive Character Splitting** | Very Low (CPU rule-based) | Baseline (1x vectors) | Good | Good | Fails on complex tabular layouts and multi-column PDFs |
| **Semantic Chunking** | Moderate (Batched sentence embeddings) | 1.1x – 1.3x vectors | High | High | Inconsistent chunk sizing; runaway chunk lengths on homogeneous prose |
| **Document-Aware / Layout Parsing** | High (OCR & layout vision models) | 1.2x vectors + structured tables | Very High | Very High | Layout model misclassification (e.g., headers parsed as text) |
| **BookIndex (Tree + KG)** | Very High (Vision parsing + LLM entity extraction) | High (Vector store + Graph DB + Tree metadata) | State-of-the-Art | State-of-the-Art | High upfront ingestion latency on massive multi-gigabyte corpora |
| **Contextual Retrieval** | Very High (LLM prompt per chunk at ingestion) | 1.2x – 1.5x (Enriched chunk text) | Very High | Excellent | Upfront token billing during database ingestion |
| **Late Chunking** | Moderate (Long-context embedding forward pass) | Baseline (1x vectors) | High | High | Requires specialized long-context embedding models with token-level pooling |
| **Small-to-Big / Parent-Document** | Low to Moderate (Dual hierarchy chunking) | 1.5x – 2.0x (Child vectors + Parent document storage) | Very High | Excellent | Context window bloat if multiple retrieved children map to the same parent |

---

## Execution Sequences: Ingestion and Pre-Retrieval Pipelines

### Execution Sequence: Recursive Character Chunking
1. **Document Ingestion**: Load raw text or markdown from file storage.
2. **Separator Iteration**: Supply candidate separator list `["\n\n", "\n", ". ", " ", ""]`.
3. **Recursive Slicing**: Check character length. If text length exceeds chunk target, split on the highest-priority separator present.
4. **Window Overlap Application**: Append trailing tokens from chunk $N-1$ to the start of chunk $N$ up to the defined overlap threshold.
5. **Metadata Attribution**: Attach source file name, page numbers, and character offsets to chunk metadata dictionaries.
6. **Vector Store Ingestion**: Batch encode chunks via dense bi-encoder and commit embeddings alongside text payloads to the vector database.

### Execution Sequence: Small-to-Big (Parent-Document) Ingestion & Retrieval
1. **Parent Parsing**: Split source document into large structural sections (e.g., 1,200 tokens), assigning each a unique `parent_id`.
2. **Child Partitioning**: Subdivide each parent section into smaller granular child chunks (e.g., 250 tokens), tagging each child with its corresponding `parent_id`.
3. **Dual Storage Allocation**:
   * Insert child chunk text and embeddings into the primary vector index for semantic similarity search.
   * Store parent chunks in an associated key-value document store (such as Redis or MongoDB) indexed by `parent_id`.
4. **Runtime Query Execution**: The incoming user query is embedded and matched against the child vector index, returning top-$k$ child candidates.
5. **Context Expansion**: The retrieval engine extracts the distinct set of `parent_id` tags from the retrieved children, queries the key-value store, and substitutes the comprehensive parent sections into the prompt context for the LLM generator.

### Execution Sequence: Late Chunking Pipeline
1. **Full-Document Ingestion**: Load a long contiguous section (up to the context boundary of a long-context embedding model, e.g., 8,192 tokens).
2. **Contextual Token Encoding**: Pass the full unchunked text through the transformer encoder. Extract token hidden-state vectors before the pooling layer.
3. **Cross-Attention Context Integration**: Because self-attention evaluates every token in relation to every other token across the document, individual token representations encode global contextual dependencies.
4. **Chunk Boundary Mapping**: Apply target chunk spans (e.g., 300-token text intervals) over the token sequence.
5. **Mean-Pooling Aggregation**: For each chunk span, compute the arithmetic mean over its constituent token embeddings:
   $$e_{\text{chunk}} = \frac{1}{M} \sum_{j=1}^{M} v_j$$
6. **Vector Commit**: Store the resulting chunk vectors in the database, retaining global document awareness within localized chunk embeddings.

---

## What This Part Means (Plain-English Conclusion)

How documents are sliced and represented **before** a single user query ever arrives determines the ceiling of RAG accuracy more than the embedding model itself. Simple slicing (Fixed-Size or Recursive) is cheap and fast, while advanced ingestion either preserves document structure (**Layout-Aware Parsing**, **BookIndex**), injects whole-document awareness into each chunk (**Contextual Retrieval**, **Late Chunking**), or separates **what is searched** (small, pinpoint child chunks) from **what the LLM reads** (large, context-rich parent sections).
