# RAG Architectures and Trade-offs: Modular Study Guide

This folder breaks down the complete reference document ([rag-architectures-and-tradeoffs-reference.md](../rag-architectures-and-tradeoffs-reference.md)) into six focused, standalone parts. Every part preserves the original mechanics, trade-off tables, formulas, and execution sequences, and closes with a brief plain-English conclusion summarizing what the stage means in practice.

## Parts Overview

* **[Visual Showcase Deck (PDF)](./RAG-Architecture-Visual-Guide.pdf)** ([HTML source](./rag-visual-guide.html))
  6-page landscape presentation PDF featuring handcrafted vector graphs of the end-to-end RAG pipeline, runtime sequence, all 7 types of chunking, Hybrid RRF/Query Transform/CRAG mechanics, Agentic/GraphRAG/BookRAG patterns, and the 5-gate architecture decision tree.
0. **[Visual Map: End-to-End Pipeline, Sequence, and Decision Tree](./00-visual-pipeline-and-decision-map.md)**
   Mermaid flowcharts and sequence diagrams connecting all six parts into one visual memorization guide.
1. **[Part 1: Architectural Foundations and RAG Taxonomy](./01-architectural-foundations.md)**
   Parametric vs. non-parametric memory, auditability, RBAC, and the 6 core RAG paradigms (Naive, Advanced, Modular, Agentic, GraphRAG, Adaptive).
2. **[Part 2: Pre-Retrieval and Ingestion Architectures](./02-pre-retrieval-and-ingestion.md)**
   Chunking strategies (Fixed-Size, Recursive, Semantic, Layout-Aware, BookIndex), Late Chunking vs. Contextual Retrieval, Small-to-Big / Parent-Document / Sentence-Window retrieval, and ingestion execution sequences.
3. **[Part 3: Intra-Retrieval — Search Paradigms and Query Orchestration](./03-intra-retrieval-search-and-queries.md)**
   Dense vector search, Sparse lexical search (BM25, SPLADE), Hybrid Search with RRF and Convex Combination, and Query Transformation (Multi-Query, Sub-Question Decomposition, HyDE, Reverse HyDE).
4. **[Part 4: Post-Retrieval — Re-Ranking, Filtering, and Context Compression](./04-post-retrieval-reranking-and-filtering.md)**
   Cross-Encoder re-ranking, ColBERT Late Interaction, Adaptive Reranking (ARDS), Corrective RAG (CRAG), Self-RAG, and Contextual Compression (RECOMP).
5. **[Part 5: Advanced Reasoning — Agentic RAG, GraphRAG, and BookRAG](./05-advanced-reasoning-agentic-and-graph.md)**
   LangGraph state machines and self-corrective loops, Microsoft GraphRAG with Leiden community summarization, and BookRAG Information Foraging with Personalized PageRank and Skyline Pareto selection.
6. **[Part 6: Architectural Decision Framework and Trade-offs](./06-decision-framework-and-tradeoffs.md)**
   The 5-gate Production Decision Tree, Archetypal Scenario Decision Matrix, RAG vs. Fine-Tuning vs. Long-Context Windows, and the Component Selection Playbook.
