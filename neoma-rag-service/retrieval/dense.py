"""retrieval/dense.py - Step 11 baseline Parent-Child dense retriever over Qdrant.

Wiring:
  Input:  raw user question (str) + top_k (default 5)
  Step 1: embed_query()      -> unit-length 1024d vector (Cloudflare @cf/baai/bge-m3)
  Step 2: search_children()  -> oversampled Qdrant Cosine search on 3,528 small child chunks
  Step 3: expand_to_parents()-> deduplicate by parent_id & swap in full sections from parents.jsonl
  Step 4: format_context()   -> numbered [Source i] blocks + deduplicated source URLs for the LLM
  Output: RetrievalTrace (or list[RetrievedChunk] via Retriever.retrieve)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from ingestion.indexer import create_qdrant_client
from models.embeddings import EmbeddingClient, create_embedding_client
from retrieval.base import RetrievalTrace, RetrievedChunk


class ParentStore:
    """In-memory O(1) lookup table mapping parent_id -> full section text from parents.jsonl."""

    def __init__(self, parents_by_id: dict[str, str]) -> None:
        self._parents = parents_by_id

    @classmethod
    def from_jsonl(cls, path: Path = Path("data/clean/parents.jsonl")) -> ParentStore:
        """Load all parent sections from parents.jsonl into memory."""
        parents: dict[str, str] = {}
        if not path.exists():
            return cls(parents)
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                row = json.loads(line)
                parents[str(row["parent_id"])] = str(row["text"])
        return cls(parents)

    def get(self, parent_id: str) -> str | None:
        """Return full parent Markdown text for a parent_id, or None if missing."""
        return self._parents.get(parent_id)

    def __len__(self) -> int:
        return len(self._parents)


def format_context(chunks: list[RetrievedChunk]) -> tuple[str, list[str]]:
    """Format expanded chunks into numbered LLM context blocks and collect unique source URLs."""
    blocks: list[str] = []
    unique_urls: list[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        if chunk.url and chunk.url not in unique_urls:
            unique_urls.append(chunk.url)
        header_parts = [f"[Source {idx}]", f"URL: {chunk.url}", f"Lang: {chunk.lang.upper()}"]
        if chunk.program:
            header_parts.append(f"Program: {chunk.program}")
        if chunk.academic_year:
            header_parts.append(f"Year: {chunk.academic_year}")
        header = " | ".join(header_parts)
        blocks.append(f"{header}\n{chunk.context_text}")

    return "\n\n---\n\n".join(blocks), unique_urls


class DenseRetriever:
    """Baseline Qdrant dense retriever with Small-to-Big parent expansion."""

    def __init__(
        self,
        client: QdrantClient,
        embedder: EmbeddingClient,
        parent_store: ParentStore,
        collection_name: str = "neoma_knowledge_base",
        oversample_factor: int = 2,
    ) -> None:
        """Bind Qdrant client, embedding client, and ParentStore for baseline dense retrieval."""
        self.client = client
        self.embedder = embedder
        self.parent_store = parent_store
        self.collection_name = collection_name
        self.oversample_factor = max(1, oversample_factor)

    def embed_query(self, query: str) -> list[float]:
        """Step 1: Convert the user's question into a unit-length embedding vector."""
        return self.embedder.embed_query(query)

    def search_children(self, query_vector: list[float], limit: int) -> list[Any]:
        """Step 2: Run Qdrant Cosine search over small child chunks (oversampled before dedup)."""
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    def expand_to_parents(self, points: list[Any], top_k: int) -> list[RetrievedChunk]:
        """Step 3: Deduplicate child hits by parent_id and expand each to its full parent text."""
        seen_parents: set[str] = set()
        results: list[RetrievedChunk] = []

        for pt in points:
            payload = pt.payload or {}
            parent_id = str(payload.get("parent_id", ""))
            dedup_key = parent_id or str(payload.get("chunk_id", pt.id))
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)

            child_text = str(payload.get("text", ""))
            parent_text = self.parent_store.get(parent_id) if parent_id else None

            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    parent_id=parent_id,
                    url=str(payload.get("url", "")),
                    score=round(float(pt.score), 4),
                    lang=str(payload.get("lang", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    campus=list(payload.get("campus") or []),
                    program=payload.get("program"),
                    academic_year=payload.get("academic_year"),
                    child_text=child_text,
                    parent_text=parent_text,
                )
            )
            if len(results) >= top_k:
                break

        return results

    def retrieve_from_vector(
        self,
        query: str,
        query_vector: list[float],
        embed_ms: float,
        top_k: int = 5,
    ) -> RetrievalTrace:
        """Run Steps 2–4 using an already-computed query vector (shared by RAGChain cache)."""
        # Step 2: Search Qdrant child chunks (oversample so parent dedup still returns top_k)
        t1 = time.perf_counter()
        raw_points = self.search_children(query_vector, limit=top_k * self.oversample_factor)
        search_ms = (time.perf_counter() - t1) * 1000.0

        # Step 3: Deduplicate child hits by parent_id & expand to full parent Markdown sections
        t2 = time.perf_counter()
        expanded = self.expand_to_parents(raw_points, top_k=top_k)
        expand_ms = (time.perf_counter() - t2) * 1000.0

        # Step 4: Assemble numbered LLM context blocks and deduplicated citation URLs
        formatted_context, unique_urls = format_context(expanded)

        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=len(query_vector),
            raw_children_count=len(raw_points),
            unique_parents_count=len(expanded),
            embed_ms=round(embed_ms, 1),
            search_ms=round(search_ms, 1),
            expand_ms=round(expand_ms, 2),
            results=expanded,
            formatted_context=formatted_context,
            unique_urls=unique_urls,
        )

    def retrieve_with_trace(self, query: str, top_k: int = 5) -> RetrievalTrace:
        """Run all 4 retrieval steps while recording per-step latency and intermediate counts."""
        t0 = time.perf_counter()
        query_vector = self.embed_query(query)
        embed_ms = (time.perf_counter() - t0) * 1000.0
        return self.retrieve_from_vector(query, query_vector, embed_ms, top_k=top_k)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retriever Strategy entrypoint returning top_k parent-expanded chunks."""
        return self.retrieve_with_trace(query, top_k=top_k).results


def create_dense_retriever(
    parents_path: Path = Path("data/clean/parents.jsonl"),
    collection_name: str | None = None,
) -> DenseRetriever:
    """Factory wiring QdrantClient, EmbeddingClient, and ParentStore from .env."""
    load_dotenv()
    client = create_qdrant_client()
    embedder = create_embedding_client()
    parent_store = ParentStore.from_jsonl(parents_path)
    resolved_collection = (
        collection_name or os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base")
    ).strip()
    return DenseRetriever(
        client=client,
        embedder=embedder,
        parent_store=parent_store,
        collection_name=resolved_collection,
    )


def run_retrieval_pipeline(
    query: str,
    retriever: DenseRetriever,
    top_k: int = 5,
    verbose: bool = True,
) -> RetrievalTrace:
    """End-to-end retrieval orchestrator called by main(), detailing every retrieval stage.

    Stages executed in order:
      1. Query Embedding:     Convert the user's raw question into a 1024d unit vector.
      2. Child Vector Search: Query Qdrant Cosine index (oversampled top_k * 2) for sharp matches.
      3. Parent Expansion:    Deduplicate hits by parent_id and swap small children for full parents
                              from data/clean/parents.jsonl so tables & rules stay intact.
      4. Context Assembly:    Build numbered [Source i] blocks + deduplicated URLs ready for LLM.
    """
    trace = retriever.retrieve_with_trace(query, top_k=top_k)
    if not verbose:
        return trace

    print(f"\nQuery: {trace.query}")
    print("-" * 80)
    print(
        f"[Step 1] Embed query       -> {trace.vector_dims}d unit vector "
        f"({retriever.embedder.model_name}) in {trace.embed_ms:.1f} ms"
    )
    print(
        f"[Step 2] Search children   -> {trace.raw_children_count} raw child hits "
        f"from Qdrant '{retriever.collection_name}' in {trace.search_ms:.1f} ms"
    )
    print(
        f"[Step 3] Expand to parents -> {trace.unique_parents_count} unique parents "
        f"(loaded {len(retriever.parent_store):,} from parents.jsonl) in {trace.expand_ms:.2f} ms"
    )
    for idx, ch in enumerate(trace.results, start=1):
        child_len = len(ch.child_text)
        parent_len = len(ch.context_text)
        print(
            f"   #{idx} score={ch.score:.4f} [{ch.lang}] {ch.chunk_id} -> {ch.parent_id} "
            f"({child_len} -> {parent_len} chars)"
        )
        print(
            f"      url={ch.url} | program={ch.program} | campus={ch.campus} | "
            f"year={ch.academic_year}"
        )
    print(
        f"[Step 4] Format context    -> {len(trace.formatted_context):,} chars across "
        f"{len(trace.unique_urls)} unique source URLs ready for LLM prompt"
    )
    for url in trace.unique_urls:
        print(f"   - {url}")
    print("-" * 80)
    return trace


def main() -> None:
    """CLI entrypoint to inspect all 4 Step 11 retrieval stages on any live NEOMA query."""
    parser = argparse.ArgumentParser(description="Inspect Step 11 Parent-Child dense retrieval.")
    parser.add_argument("query", type=str, help="User question in English or French.")
    parser.add_argument("--top-k", type=int, default=5, help="Number of unique parents to return.")
    parser.add_argument("--parents", type=Path, default=Path("data/clean/parents.jsonl"))
    args = parser.parse_args()

    retriever = create_dense_retriever(parents_path=args.parents)
    run_retrieval_pipeline(query=args.query, retriever=retriever, top_k=args.top_k, verbose=True)


if __name__ == "__main__":
    main()
