# Part 4: Post-Retrieval Architectures — Re-Ranking, Filtering, and Context Compression

> Source of truth: [rag-architectures-and-tradeoffs-reference.md](../rag-architectures-and-tradeoffs-reference.md) (Section 4)

Initial retrieval operates as a coarse recall filter, scanning thousands or millions of vectors to surface a candidate pool (typically 20 to 100 documents). However, feeding dozens of raw chunks directly into an LLM degrades generation accuracy due to the "lost in the middle" phenomenon: language models attend strongly to tokens at the beginning and end of their prompt context, while facts buried in the middle of long contexts are frequently overlooked. Post-retrieval architectures refine, re-order, and compress candidate pools into high-density context windows.

---

## Re-Ranking Paradigms: Cross-Encoders, Late Interaction, and Adaptive Gating

### 1. Cross-Encoder Re-Ranking
Cross-encoder re-ranking is the single highest-impact precision enhancement available in modern RAG pipelines, delivering 25% to 40% accuracy gains over baseline vector search.

* **Mechanics**: Unlike bi-encoders that process queries and documents independently into static vectors, a cross-encoder passes the query and a candidate document simultaneously through a single transformer network, separated by special tokens:
  $$\text{Input} = [\text{CLS}] \circ Q \circ [\text{SEP}] \circ D \circ [\text{EOS}]$$
  The model executes full, bidirectional token-level cross-attention across every query token and every document token simultaneously. The final hidden state of the $[\text{CLS}]$ token is passed through a classification head to output a scalar relevance score between 0.0 and 1.0.
* **Empirical Validation**: In comprehensive benchmark evaluations on corporate filings, baseline vector search achieved a Mean Reciprocal Rank (MRR@5) of 0.160 with a Recall@5 of 0.50. Implementing cross-encoder re-ranking with an optimal configuration of retrieving 10 initial candidates and selecting the top 5 ($k_{\text{initial}}=10, k_{\text{final}}=5$) elevated MRR@5 to 0.750 (a 59% absolute improvement) and achieved a perfect 1.00 recall.
* **The 512-Token Truncation Trap**: Standard lightweight cross-encoders (such as `cross-encoder/ms-marco-MiniLM-L-6-v2`) enforce a strict 512-token sequence limit. If a chunk contains 600 tokens, the model silently truncates the final 88 tokens; any critical facts residing in the second half of the chunk receive zero attention weight. Production systems with larger chunk windows must deploy long-context rerankers (such as Cohere Rerank 3.5 with a 4,096-token ceiling, or `bge-reranker-v2-m3` supporting large multilingual contexts).

### 2. ColBERT Late Interaction
ColBERT (Contextualized Late Interaction over BERT) bridges the speed advantage of bi-encoders with the precision of cross-encoders.

* **Mechanics**: ColBERT embeds queries and documents as sequences of token embeddings. At search time, it computes relevance using the MaxSim operator, which finds the maximum cosine similarity between each query token and all document tokens, summing these maxima across the query:
  $$S(Q, D) = \sum_{i \in Q} \max_{j \in D} \left( E(q_i) \cdot E(d_j) \right)$$
* **Performance Profile**: ColBERT executes in approximately 20 to 30 milliseconds (compared to 200 to 600 milliseconds for full cross-encoder inference), achieving cross-encoder-grade precision at near-vector search latencies.

### 3. Adaptive Reranking Decision Systems (ARDS)
Universal re-ranking is computationally expensive and can actually harm retrieval quality when initial retrieval confidence is already high or when reranker models are misaligned with domain language.

* **The ARDS Hypothesis**: Re-ranking is beneficial only when the initial retrieval set exhibits local ambiguity or low separation between top candidates.
* **Mechanics**: ARDS trains a lightweight binary classifier (such as an XGBoost model) evaluated prior to reranker invocation. It analyzes:
  1. **Local Retrieval Uncertainty Signals**: The similarity gap between the top-1 and top-2 retrieved candidates ($\Delta_{\text{sim}} = \text{score}_1 - \text{score}_2$), similarity entropy, and token overlap. When the top-1 document has a commanding lead over the rest of the pool, the retriever is confident, and reranking is skipped.
  2. **Global Topic Signals**: Topic-level cluster indicators (derived via BERTopic) that capture whether the query lies in a corpus region where rerankers historically improve or degrade precision.
* **Impact**: On CPU-constrained environments, ARDS reduces harmful reranks by 25%, matches or improves Recall@1 by 6%, and cuts total query execution latency from 6.04 seconds down to 0.28 seconds by bypassing the cross-encoder when confidence is high.

---

## Contextual Filtering and Self-Correction: CRAG and Self-RAG

### 1. Corrective RAG (CRAG)
Corrective RAG introduces automated quality-control gates between retrieval and generation to prevent "garbage-in, garbage-out" hallucinations.

* **Mechanics**:
  1. **Retrieval Evaluation**: A lightweight evaluator model (such as a fine-tuned T5 or small LLM) scores the relevance of the retrieved document chunks against the query.
  2. **Confidence Banding**:
     * **Correct (High Confidence)**: The chunks are relevant. The pipeline applies a *decompose-then-recompose* algorithm that breaks chunks into fine-grained atomic assertions, strips out irrelevant sentences, and reconstructs a compact, high-signal context.
     * **Incorrect (Low Confidence)**: All retrieved chunks fall below the relevance threshold. CRAG discards the internal context entirely and triggers a fallback query to external web search APIs or returns an honest refusal, preventing hallucinated answers.
     * **Ambiguous (Medium Confidence)**: Chunks contain partial or noisy data. CRAG merges the refined internal context with supplemental external web search results.

### 2. Self-RAG (Self-Reflective RAG)
Self-RAG trains a single language model to dynamically retrieve, critique, and generate content through specialized *reflection tokens*.

* **Mechanics**: During training, an offline critic model inserts four categories of reflection tokens into the dataset:
  * `[Retrieve]`: Predicts whether external retrieval is required (`yes`, `no`, `continue`).
  * `[ISREL]` (Is Relevant): Evaluates whether retrieved passages are relevant to the query.
  * `[ISSUP]` (Is Supported): Assesses whether the model's generated text is strictly supported by cited evidence passages.
  * `[ISUSE]` (Is Useful): Rates the overall usefulness and informativeness of the generated response on a 1-to-5 scale.
* **Inference Flow**: At query time, the model decides when to invoke retrieval. When multiple candidates are retrieved, it generates candidate output streams in parallel, scores each path using its internal reflection tokens, and prunes paths that fail factual support checks.

### 3. Contextual Compression (RECOMP)
RECOMP (Retrieval Compression) focuses on selective compact augmentation.

* **Mechanics**: Rather than dumping multi-thousand-word raw documents into the prompt, a specialized compression model extracts key factual sentences or generates dense extractive summaries of the retrieved chunks. If retrieved documents are judged completely irrelevant, the compressor outputs an empty string, shielding the generator from distracting context.

---

## Post-Retrieval Strategy Comparison and Trade-offs

| Optimization Technique | Added Latency | Compute & Infrastructure Overhead | Hallucination Reduction | Precision Ceiling | Primary Trade-off / Risk |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **No Re-ranking (Top-k Raw Vector)** | 0 ms | None | Low | Baseline | High noise; LLM hallucinates when top documents are irrelevant |
| **Cross-Encoder Re-Ranking** | 100 ms – 600 ms (CPU: 2s – 6s) | High (Joint transformer scoring per candidate) | High | Highest | 512-token truncation; high latency on large candidate pools ($k > 50$) |
| **ColBERT Late Interaction** | 20 ms – 50 ms | Moderate (Token embedding storage & MaxSim compute) | High | Very High | Requires specialized index storage and custom vector search engines |
| **Adaptive Reranking (ARDS)** | 10 ms – 30 ms (Feature eval) | Low (Lightweight XGBoost classifier) | High | Optimized | Classifier misprediction can skip a beneficial rerank on ambiguous queries |
| **Corrective RAG (CRAG)** | 500 ms – 1.5 s | Moderate to High (Evaluator LLM + Web fallback) | Very High | Very High | External web fallback introduces external API dependency and variable latency |
| **Self-RAG** | 800 ms – 2.5 s | High (Parallel candidate beam scoring) | Highest | Highest | Requires deploying specialized fine-tuned model checkpoints with custom tokens |
| **Contextual Compression (RECOMP)** | 200 ms – 800 ms | Moderate (Compressor model forward pass) | Moderate to High | High | Over-compression can discard subtle numerical nuances or regulatory conditions |

---

## Execution Sequences: Post-Retrieval Pipelines

### Execution Sequence: Two-Stage Retrieve-and-Rerank Pipeline
1. **Coarse Candidate Recall**: The first-stage retriever (hybrid dense + sparse) queries the database and fetches $k_{\text{initial}}$ candidates (e.g., $k_{\text{initial}}=20$).
2. **Pair Construction**: Construct query-document pairs $[(Q, D_1), (Q, D_2), \dots, (Q, D_{20})]$.
3. **Cross-Attention Scoring**: Batch feed the pairs into the cross-encoder model. The network computes fine-grained relevance logits via bidirectional self-attention.
4. **Candidate Sorting & Truncation**: Reorder the candidate pool in descending order of cross-encoder scores. Truncate the list to the top $k_{\text{final}}$ positions (e.g., $k_{\text{final}}=3$).
5. **Context Window Formatting**: Prepend metadata attribution headers (source file, section title, relevance score) to each of the top 3 chunks and assemble the final generation prompt.

### Execution Sequence: Corrective RAG (CRAG) Workflow
1. **Initial Vector Retrieval**: Retrieve top-$k$ document chunks from the internal vector store.
2. **Relevance Grading**: A lightweight evaluator inspects each chunk against query $Q$, outputting a confidence score $S_{\text{rel}} \in [0, 1]$.
3. **Confidence Routing**:
   * **If $S_{\text{rel}} > \tau_{\text{high}}$ (Correct)**: Retain internal chunks; segment into atomic sentences; filter out sentences with low individual relevance; assemble refined context.
   * **If $S_{\text{rel}} < \tau_{\text{low}}$ (Incorrect)**: Completely discard internal chunks; rewrite query into search keywords; query external web search API (or enterprise search); retrieve live web passages.
   * **If $\tau_{\text{low}} \le S_{\text{rel}} \le \tau_{\text{high}}$ (Ambiguous)**: Combine refined internal chunks with supplemental external search results.
4. **Final Prompt Synthesis**: Pass the certified context into the generator LLM to synthesize the final verified response.

---

## What This Part Means (Plain-English Conclusion)

Post-retrieval is the **quality-control and editing room** between search and the LLM. Because dumping 20 noisy chunks into a prompt causes the LLM to miss key facts ("lost in the middle") or hallucinate from bad matches, post-retrieval trims and upgrades the evidence first. **Cross-Encoders** (and faster alternatives like **ColBERT** or **ARDS**) re-score candidates so only the sharpest top chunks survive, while **CRAG**, **Self-RAG**, and **RECOMP** strip out irrelevant sentences, check factual support, or trigger fallbacks when internal documents do not actually contain the answer.
