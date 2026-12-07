"""retrieval/hybrid.py - Step 15 Hybrid Retriever (0.65 Dense Qdrant + 0.35 Sparse BM25).

Wiring:
  Input:  user query (str) or pre-computed query_vector + top_k (default 5)
  Step 1: Embed query once -> 1024d unit vector (reused if passed from RAGChain cache check)
  Step 2: Run BOTH search branches against Qdrant Cloud (or offline test doubles):
          - Dense branch: Qdrant named 'dense' Cosine top-25 child chunks
          - BM25 branch:  Qdrant named 'bm25' sparse IDF top-25 child chunks
  Step 3: Keep true Dense Cosine scores in [0, 1] and max-scale BM25 (`bm25 / max_bm25`)
          so good Dense hits are never crushed to 0.0, then fuse with env weights:
          `score = HYBRID_DENSE_WEIGHT * dense_cosine + HYBRID_BM25_WEIGHT * norm_bm25`
  Step 4: Deduplicate fused children by parent_id, batch-expand from QdrantParentStore, format
  Output: RetrievalTrace (or list[RetrievedChunk] via Retriever Strategy protocol)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from ingestion.indexer import (
    DEFAULT_PARENTS_COLLECTION,
    DENSE_VECTOR_NAME,
    create_qdrant_client,
)
from models.embeddings import EmbeddingClient, create_embedding_client
from retrieval.base import RetrievalTrace, RetrievedChunk
from retrieval.bm25 import BM25Index, BM25Searcher, QdrantBM25Searcher
from retrieval.dense import ParentLookup, ParentStore, QdrantParentStore, format_context


def _max_scale(scores: dict[str, float]) -> dict[str, float]:
    """Zero-anchored scale to [0.0, 1.0] (v / max) so BM25 matches Cosine scale without
    crushing lower-ranked top-K candidates to zero like Min-Max does on a truncated pool.
    """
    if not scores:
        return {}
    hi = max(scores.values())
    if hi <= 1e-12:
        return {k: 0.0 for k in scores}
    return {k: max(0.0, v) / hi for k, v in scores.items()}


def _chunk_from_payload(
    payload: dict[str, Any],
    score: float,
    parent_store: ParentLookup | None = None,
    *,
    parent_text_override: str | None = None,
) -> RetrievedChunk:
    """Build a parent-expanded RetrievedChunk from a Qdrant payload or JSONL chunk row."""
    parent_id = str(payload.get("parent_id", ""))
    child_text = str(payload.get("text", ""))
    if parent_text_override is not None:
        parent_text: str | None = parent_text_override
    elif parent_store is not None and parent_id:
        parent_text = parent_store.get(parent_id)
    else:
        parent_text = None
    url = str(payload.get("url") or payload.get("doc_url") or "")
    return RetrievedChunk(
        chunk_id=str(payload.get("chunk_id", "")),
        parent_id=parent_id,
        url=url,
        score=round(score, 4),
        lang=str(payload.get("lang", "")),
        title=str(payload.get("title", "")),
        section=str(payload.get("section", "")),
        campus=list(payload.get("campus") or []),
        program=payload.get("program"),
        academic_year=payload.get("academic_year"),
        child_text=child_text,
        parent_text=parent_text,
    )


class HybridRetriever:
    """Weighted linear fusion of Qdrant Dense Cosine + FR/EN BM25 with Parent-Child expansion."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: EmbeddingClient,
        bm25_index: BM25Searcher,
        parent_store: ParentLookup,
        collection_name: str = "neoma_knowledge_base",
        dense_weight: float = 0.65,
        bm25_weight: float = 0.35,
        candidate_k: int = 25,
    ) -> None:
        """Bind Qdrant client, embedder, BM25 searcher, ParentLookup, and fusion weights."""
        if dense_weight < 0 or bm25_weight < 0 or (dense_weight + bm25_weight) <= 0:
            raise ValueError("Hybrid weights must be non-negative and sum to > 0.")
        total = dense_weight + bm25_weight
        self.client = client
        self.embedder = embedder
        self.bm25_index = bm25_index
        self.parent_store = parent_store
        self.collection_name = collection_name
        self.dense_weight = dense_weight / total
        self.bm25_weight = bm25_weight / total
        self.candidate_k = max(10, candidate_k)

    def embed_query(self, query: str) -> list[float]:
        """Step 1: Convert the user's question into a unit-length dense embedding vector."""
        return self.embedder.embed_query(query)

    def retrieve_from_vector(
        self,
        query: str,
        query_vector: list[float],
        embed_ms: float,
        top_k: int = 5,
    ) -> RetrievalTrace:
        """Run Dense + BM25 search, fuse with 0.65/0.35 weights, and batch-expand parents."""
        t_search = time.perf_counter()
        limit = max(self.candidate_k, top_k * 4)

        # Branch A (Dense): semantic + cross-lingual candidates from Qdrant (skipped if degraded).
        dense_points = (
            self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                limit=limit,
                with_payload=True,
            ).points
            if query_vector
            else []
        )

        # Branch B (Sparse BM25): exact-term & acronym candidates from Qdrant (or offline BM25).
        bm25_hits = self.bm25_index.search(query, limit=limit)
        search_ms = (time.perf_counter() - t_search) * 1000.0

        # Collect raw scores and metadata payloads keyed by chunk_id across both branches.
        t_expand = time.perf_counter()
        payloads_by_id: dict[str, dict[str, Any]] = {}
        dense_raw: dict[str, float] = {}
        bm25_raw: dict[str, float] = {}

        for pt in dense_points:
            payload = dict(pt.payload or {})
            cid = str(payload.get("chunk_id") or pt.id)
            payloads_by_id[cid] = payload
            dense_raw[cid] = float(pt.score)

        for score, chunk in bm25_hits:
            cid = str(chunk["chunk_id"])
            payloads_by_id.setdefault(cid, chunk)
            bm25_raw[cid] = float(score)

        # Keep real Cosine scores in [0, 1] and zero-anchor BM25 via max-scaling before fusion.
        bm25_norm = _max_scale(bm25_raw)

        fused_candidates: list[tuple[float, str]] = []
        for cid in payloads_by_id:
            if query_vector:
                dense_score = max(0.0, dense_raw.get(cid, 0.0))
                fused_score = (
                    self.dense_weight * dense_score
                    + self.bm25_weight * bm25_norm.get(cid, 0.0)
                )
            else:
                # Degraded BM25-only fallback (e.g. embedding quota exhausted): cap at 0.70 so
                # final confidence relies on cross-encoder reranking or CRAG Tier-2 verification.
                fused_score = 0.70 * bm25_norm.get(cid, 0.0)
            fused_candidates.append((fused_score, cid))
        fused_candidates.sort(key=lambda pair: pair[0], reverse=True)

        # Deduplicate fused children by parent_id, then batch-fetch all full parents in 1 call.
        seen_parents: set[str] = set()
        selected: list[tuple[dict[str, Any], float, str]] = []
        for score, cid in fused_candidates:
            payload = payloads_by_id[cid]
            parent_id = str(payload.get("parent_id", ""))
            dedup_key = parent_id or cid
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)
            selected.append((payload, score, parent_id))
            if len(selected) >= top_k:
                break

        parent_texts = self.parent_store.get_many([pid for _, _, pid in selected if pid])
        expanded = [
            _chunk_from_payload(
                payload,
                score,
                parent_text_override=parent_texts.get(parent_id) if parent_id else None,
            )
            for payload, score, parent_id in selected
        ]

        expand_ms = (time.perf_counter() - t_expand) * 1000.0
        formatted_context, unique_urls = format_context(expanded)

        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=len(query_vector),
            raw_children_count=len(payloads_by_id),
            unique_parents_count=len(expanded),
            embed_ms=round(embed_ms, 1),
            search_ms=round(search_ms, 1),
            expand_ms=round(expand_ms, 2),
            results=expanded,
            formatted_context=formatted_context,
            unique_urls=unique_urls,
        )

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> RetrievalTrace:
        """Embed query once, run hybrid fusion + parent expansion, and return full telemetry."""
        t0 = time.perf_counter()
        query_vector = self.embed_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        return self.retrieve_from_vector(query, query_vector, embed_ms, top_k=top_k)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retriever Strategy entrypoint returning top_k fused, parent-expanded chunks."""
        return self.retrieve_with_trace(query, top_k=top_k).results


def create_hybrid_retriever(
    chunks_path: Path | None = None,
    parents_path: Path | None = None,
    collection_name: str | None = None,
    parents_collection: str | None = None,
) -> HybridRetriever:
    """Factory wiring QdrantClient, Embedder, QdrantBM25Searcher & QdrantParentStore from .env."""
    load_dotenv()
    client = create_qdrant_client()
    embedder = create_embedding_client()
    resolved_collection = (
        collection_name or os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base")
    ).strip()
    resolved_parents = (
        parents_collection or os.getenv("QDRANT_PARENTS_COLLECTION", DEFAULT_PARENTS_COLLECTION)
    ).strip()
    bm25_searcher: BM25Searcher = (
        BM25Index.from_jsonl(chunks_path)
        if chunks_path is not None
        else QdrantBM25Searcher(client=client, collection_name=resolved_collection)
    )
    parent_store: ParentLookup = (
        ParentStore.from_jsonl(parents_path)
        if parents_path is not None
        else QdrantParentStore(client=client, collection_name=resolved_parents)
    )
    dense_w = float(os.getenv("HYBRID_DENSE_WEIGHT", "0.65"))
    bm25_w = float(os.getenv("HYBRID_BM25_WEIGHT", "0.35"))
    return HybridRetriever(
        client=client,
        embedder=embedder,
        bm25_index=bm25_searcher,
        parent_store=parent_store,
        collection_name=resolved_collection,
        dense_weight=dense_w,
        bm25_weight=bm25_w,
    )


def main() -> None:
    """CLI entrypoint to inspect hybrid (Dense + BM25) retrieval step-by-step."""
    parser = argparse.ArgumentParser(description="Inspect Step 15 Hybrid (Dense + BM25) retrieval.")
    parser.add_argument("query", type=str, help="User question in English or French.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    retriever = create_hybrid_retriever()
    trace = retriever.retrieve_with_trace(args.query, top_k=args.top_k)
    print(f"\nQuery: {trace.query}")
    print(
        f"Hybrid weights: dense={retriever.dense_weight:.2f} / bm25={retriever.bm25_weight:.2f} "
        f"| embed={trace.embed_ms}ms | search={trace.search_ms}ms | expand={trace.expand_ms}ms"
    )
    print("-" * 80)
    for idx, ch in enumerate(trace.results, start=1):
        print(
            f"  #{idx} fused={ch.score:.4f} [{ch.lang}] {ch.chunk_id} -> {ch.parent_id} | {ch.url}"
        )
    print("-" * 80)


if __name__ == "__main__":
    main()
