"""retrieval/advanced.py - Hybrid retrieval + Qdrant metadata filtering + cross-encoder reranking.

Pipeline:
  1. Extract query metadata (lang, campus, academic_year) via filters.py.
  2. Build a ~15-chunk candidate pool from two passes:
     - Unfiltered hybrid search (0.65 dense + 0.35 sparse BM25) for cross-lingual recall.
     - Metadata-filtered Qdrant dense search so same-language / matching-year chunks enter.
  3. Rerank the pool with the cross-encoder, blend with hybrid scores, apply metadata tiebreakers.
  4. Return the top_k parent-expanded chunks formatted with source URLs.
"""

from __future__ import annotations

import argparse
import logging
import os
import re
import time
from dataclasses import replace
from pathlib import Path

import httpx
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
from retrieval.filters import QueryFilters, build_qdrant_filter, extract_query_filters
from retrieval.hybrid import HybridRetriever, _chunk_from_payload
from retrieval.reranker import Reranker, create_reranker

_MULTI_ENTITY_QUERY_RE = re.compile(
    r"\b(?:all\s+(?:available\s+)?(?:neoma'?s?\s+)?(?:postgrad(?:uate)?|master|msc|mba)?"
    r"\s*program(?:me)?s|each\s+program(?:me)?|compare|comparison|versus|\bvs\.?\b|"
    r"tous\s+les\s+programmes|chaque\s+programme|comparer)\b",
    re.IGNORECASE,
)


def _apply_url_diversity(
    chunks: list[RetrievedChunk],
    top_k: int,
    *,
    max_per_url: int = 2,
) -> list[RetrievedChunk]:
    """Select top_k chunks capping duplicate URLs first, then backfill if needed."""
    cap = max(1, max_per_url)
    selected: list[RetrievedChunk] = []
    overflow: list[RetrievedChunk] = []
    url_counts: dict[str, int] = {}

    for ch in chunks:
        key = ch.url.strip().rstrip("/").lower()
        count = url_counts.get(key, 0)
        if count < cap:
            selected.append(ch)
            url_counts[key] = count + 1
            if len(selected) >= top_k:
                return selected
        else:
            overflow.append(ch)

    for ch in overflow:
        selected.append(ch)
        if len(selected) >= top_k:
            break
    return selected


def _infer_url_cap(query: str) -> int:
    """Use strict 1-per-URL breadth on multi-program queries, else allow up to 2 per URL."""
    if _MULTI_ENTITY_QUERY_RE.search(query):
        return 1
    # Explicit multi-program comma/and lists (e.g. "MSc Business Analytics, MSc Marketing, ...").
    if len(re.findall(r"\b(?:msc|mba|bba|mim|pge|dba|tema)\b", query, re.IGNORECASE)) >= 2:
        return 1
    return 2


def _apply_metadata_tiebreaker(
    chunks: list[RetrievedChunk],
    filters: QueryFilters,
    *,
    lang_bonus: float = 0.04,
    year_bonus: float = 0.03,
    campus_bonus: float = 0.02,
) -> list[RetrievedChunk]:
    """Add small score bonuses for exact lang, academic_year, and campus matches.

    Breaks FR/EN twin ties (e.g. FR vs. EN page of the same program) without overriding
    clearly higher-scoring cross-lingual results when no same-language page exists.
    """
    adjusted: list[RetrievedChunk] = []
    for ch in chunks:
        bonus = 0.0
        if ch.lang.lower() == filters.lang:
            bonus += lang_bonus
        if filters.academic_year and ch.academic_year == filters.academic_year:
            bonus += year_bonus
        if filters.campus and filters.campus in ch.campus:
            bonus += campus_bonus
        adjusted.append(replace(ch, score=round(ch.score + bonus, 4)))
    adjusted.sort(key=lambda c: c.score, reverse=True)
    return adjusted


def _blend_hybrid_and_rerank(
    candidates: list[RetrievedChunk],
    reranked: list[RetrievedChunk],
) -> list[RetrievedChunk]:
    """Blend hybrid and cross-encoder scores using a confidence gate on max rerank score.

    Uses 55% reranker when max score >= 0.50 (confident match), and drops to 15% when
    max score < 0.50 (low-confidence cross-lingual pairs) to preserve multilingual recall.
    """
    base_scores = {ch.chunk_id: ch.score for ch in candidates}
    max_rerank = max((ch.score for ch in reranked), default=0.0)
    w_rerank = 0.55 if max_rerank >= 0.50 else 0.15
    w_hybrid = 1.0 - w_rerank

    blended: list[RetrievedChunk] = []
    for ch in reranked:
        base = base_scores.get(ch.chunk_id, 0.0)
        score = round(w_hybrid * base + w_rerank * ch.score, 4)
        blended.append(replace(ch, score=score))
    blended.sort(key=lambda c: c.score, reverse=True)
    return blended


class AdvancedRetriever:
    """Combines hybrid search, Qdrant metadata filters, cross-encoder reranking, and parents."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: EmbeddingClient,
        bm25_index: BM25Searcher,
        parent_store: ParentLookup,
        reranker: Reranker | None = None,
        collection_name: str = "neoma_knowledge_base",
        dense_weight: float = 0.65,
        bm25_weight: float = 0.35,
        rerank_candidates: int = 15,
    ) -> None:
        """Initialize dependencies and internal HybridRetriever for first-stage recall."""
        self.client = client
        self.embedder = embedder
        self.parent_store = parent_store
        self.reranker = reranker
        self.collection_name = collection_name
        self.rerank_candidates = max(8, rerank_candidates)
        self.hybrid = HybridRetriever(
            client=client,
            embedder=embedder,
            bm25_index=bm25_index,
            parent_store=parent_store,
            collection_name=collection_name,
            dense_weight=dense_weight,
            bm25_weight=bm25_weight,
            candidate_k=max(25, self.rerank_candidates * 2),
        )

    def embed_query(self, query: str) -> list[float]:
        """Embed the raw query into a normalized dense vector."""
        return self.embedder.embed_query(query)

    def _filtered_qdrant_candidates(
        self,
        query_vector: list[float],
        filters: QueryFilters,
        limit: int,
        exclude_parent_ids: set[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Run a metadata-filtered Qdrant search (relaxes to lang-only if fewer than 3 hits)."""
        strict_filter = build_qdrant_filter(
            lang=filters.lang,
            campus=filters.campus,
            academic_year=filters.academic_year,
        )
        points = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            using=DENSE_VECTOR_NAME,
            query_filter=strict_filter,
            limit=limit,
            with_payload=True,
        ).points

        # Relax to lang-only when strict campus/year filters under-match (e.g. PDFs without year).
        if len(points) < 3 and (filters.campus or filters.academic_year):
            lang_filter = build_qdrant_filter(lang=filters.lang)
            extra = self.client.query_points(
                collection_name=self.collection_name,
                query=query_vector,
                using=DENSE_VECTOR_NAME,
                query_filter=lang_filter,
                limit=limit,
                with_payload=True,
            ).points
            seen_ids = {pt.id for pt in points}
            points = list(points) + [pt for pt in extra if pt.id not in seen_ids]

        skip_parents = exclude_parent_ids or set()
        fresh_points: list[tuple[dict[str, object], float, str]] = []
        seen_local: set[str] = set()
        for pt in points:
            payload = dict(pt.payload or {})
            pid = str(payload.get("parent_id", ""))
            dedup_key = pid or str(payload.get("chunk_id", pt.id))
            if dedup_key in skip_parents or dedup_key in seen_local:
                continue
            seen_local.add(dedup_key)
            fresh_points.append((payload, float(pt.score), pid))

        parent_texts = self.parent_store.get_many([pid for _, _, pid in fresh_points if pid])
        return [
            _chunk_from_payload(
                payload,
                score,
                parent_text_override=parent_texts.get(pid) if pid else None,
            )
            for payload, score, pid in fresh_points
        ]

    def retrieve_from_vector(
        self,
        query: str,
        query_vector: list[float],
        embed_ms: float,
        top_k: int = 5,
    ) -> RetrievalTrace:
        """Execute full retrieval pipeline using a pre-computed query vector."""
        filters = extract_query_filters(query)

        # 1. Gather unfiltered hybrid candidates (preserves cross-lingual recall).
        t_search = time.perf_counter()
        hybrid_trace = self.hybrid.retrieve_from_vector(
            query,
            query_vector,
            embed_ms=0.0,
            top_k=self.rerank_candidates,
        )

        # 2. Gather metadata-filtered Qdrant dense candidates (skipped when embedder is degraded).
        hybrid_parent_keys = {ch.parent_id or ch.chunk_id for ch in hybrid_trace.results}
        filtered_hits = (
            self._filtered_qdrant_candidates(
                query_vector,
                filters,
                limit=max(8, top_k * 2),
                exclude_parent_ids=hybrid_parent_keys,
            )
            if query_vector
            else []
        )

        # 3. Merge both pools and deduplicate by parent_id up to rerank_candidates.
        merged: list[RetrievedChunk] = []
        seen_parents: set[str] = set()
        for ch in list(hybrid_trace.results) + filtered_hits:
            dedup_key = ch.parent_id or ch.chunk_id
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)
            merged.append(ch)
            if len(merged) >= self.rerank_candidates:
                break
        search_ms = (time.perf_counter() - t_search) * 1000.0

        # 4. Cross-encoder rerank, confidence-gated score blend, metadata tiebreaker & URL cap.
        t_rerank = time.perf_counter()
        url_cap = _infer_url_cap(query)
        if self.reranker is not None and merged:
            reranked = self.reranker.rerank(query, merged, top_k=len(merged))
            blended = _blend_hybrid_and_rerank(merged, reranked)
            ranked = _apply_metadata_tiebreaker(blended, filters)
        else:
            ranked = _apply_metadata_tiebreaker(merged, filters)
        final_chunks = _apply_url_diversity(ranked, top_k, max_per_url=url_cap)
        expand_ms = (time.perf_counter() - t_rerank) * 1000.0

        # 5. Format top_k parent-expanded chunks into numbered context blocks + citation URLs.
        formatted_context, unique_urls = format_context(final_chunks)

        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=len(query_vector),
            raw_children_count=len(merged),
            unique_parents_count=len(final_chunks),
            embed_ms=round(embed_ms, 1),
            search_ms=round(search_ms, 1),
            expand_ms=round(expand_ms, 2),
            results=final_chunks,
            formatted_context=formatted_context,
            unique_urls=unique_urls,
        )

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> RetrievalTrace:
        """Embed the query (falling back to BM25+rerank on error) and return full trace."""
        t0 = time.perf_counter()
        try:
            query_vector = self.embed_query(query)
        except (RuntimeError, httpx.HTTPError) as exc:
            logging.getLogger(__name__).warning(
                "Embedder unavailable (%s); degrading cleanly to BM25 + reranker.", exc
            )
            query_vector = []
        embed_ms = (time.perf_counter() - t0) * 1000.0
        return self.retrieve_from_vector(query, query_vector, embed_ms, top_k=top_k)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retriever Strategy entrypoint returning top_k parent-expanded chunks."""
        return self.retrieve_with_trace(query, top_k=top_k).results


def create_advanced_retriever(
    chunks_path: Path | None = None,
    parents_path: Path | None = None,
    collection_name: str | None = None,
    parents_collection: str | None = None,
) -> AdvancedRetriever:
    """Factory that builds an All-in-Qdrant AdvancedRetriever from .env settings."""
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
    reranker = create_reranker()
    return AdvancedRetriever(
        client=client,
        embedder=embedder,
        bm25_index=bm25_searcher,
        parent_store=parent_store,
        reranker=reranker,
        collection_name=resolved_collection,
        dense_weight=float(os.getenv("HYBRID_DENSE_WEIGHT", "0.65")),
        bm25_weight=float(os.getenv("HYBRID_BM25_WEIGHT", "0.35")),
        rerank_candidates=int(os.getenv("RERANKER_CANDIDATES", "15")),
    )


def main() -> None:
    """CLI entrypoint to inspect Advanced (Hybrid + Filters + Reranker + Parents) retrieval."""
    parser = argparse.ArgumentParser(description="Inspect Steps 16-17 Advanced retrieval.")
    parser.add_argument("query", type=str, help="User question in English or French.")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()

    filters = extract_query_filters(args.query)
    retriever = create_advanced_retriever()
    trace = retriever.retrieve_with_trace(args.query, top_k=args.top_k)
    print(f"\nQuery: {trace.query}")
    print(f"Inferred filters: {filters}")
    print(
        f"Timing: embed={trace.embed_ms}ms | hybrid+filter={trace.search_ms}ms | "
        f"rerank+expand={trace.expand_ms}ms | pool={trace.raw_children_count}"
    )
    print("-" * 80)
    for idx, ch in enumerate(trace.results, start=1):
        print(
            f"  #{idx} score={ch.score:.4f} [{ch.lang}] {ch.chunk_id} -> {ch.parent_id} | {ch.url}"
        )
    print("-" * 80)


if __name__ == "__main__":
    main()
