"""retrieval/dense.py - Step 11 Parent-Child dense retriever over Qdrant (live Qdrant or JSONL).

Wiring:
  Input:  raw user question (str) + top_k (default 5)
  Step 1: embed_query()      -> unit-length 1024d vector (Cloudflare @cf/baai/bge-m3)
  Step 2: search_children()  -> oversampled Qdrant Cosine search on named 'dense' child vectors
  Step 3: expand_to_parents()-> deduplicate by parent_id & batch-fetch full parents from Qdrant
  Step 4: format_context()   -> numbered [Source i] blocks + deduplicated source URLs for the LLM
  Output: RetrievalTrace (or list[RetrievedChunk] via Retriever.retrieve)
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from qdrant_client import QdrantClient

from ingestion.indexer import (
    DEFAULT_PARENTS_COLLECTION,
    DENSE_VECTOR_NAME,
    create_qdrant_client,
    parent_point_id,
)
from models.embeddings import EmbeddingClient, create_embedding_client
from retrieval.base import RetrievalTrace, RetrievedChunk


class ParentLookup(Protocol):
    """Strategy contract for Small-to-Big parent section lookup (live Qdrant or in-memory)."""

    def get(self, parent_id: str) -> str | None:
        """Return full parent Markdown text for one parent_id, or None if missing."""
        ...

    def get_many(self, parent_ids: list[str]) -> dict[str, str]:
        """Batch-fetch full parent Markdown texts for multiple parent_ids."""
        ...

    def __len__(self) -> int:
        """Return approximate number of stored parent sections."""
        ...


class ParentStore:
    """In-memory O(1) lookup table mapping parent_id -> full section text (tests & local JSONL)."""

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

    def get_many(self, parent_ids: list[str]) -> dict[str, str]:
        """Batch-fetch parent texts from the in-memory dictionary."""
        return {
            pid: self._parents[pid]
            for pid in parent_ids
            if pid and pid in self._parents
        }

    def __len__(self) -> int:
        return len(self._parents)


class QdrantParentStore:
    """Live Qdrant-backed parent store (1 batch retrieve per query, zero baked JSONL files)."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = DEFAULT_PARENTS_COLLECTION,
    ) -> None:
        self.client = client
        self.collection_name = collection_name

    def get_many(self, parent_ids: list[str]) -> dict[str, str]:
        """Fetch all requested parent sections in a single Qdrant batch retrieve call."""
        unique_ids = list(dict.fromkeys(pid for pid in parent_ids if pid))
        if not unique_ids:
            return {}
        point_ids = [parent_point_id(pid) for pid in unique_ids]
        records = self.client.retrieve(
            collection_name=self.collection_name,
            ids=point_ids,
            with_payload=["parent_id", "text"],
            with_vectors=False,
        )
        found: dict[str, str] = {}
        for rec in records:
            payload = rec.payload or {}
            pid = str(payload.get("parent_id", ""))
            text = payload.get("text")
            if pid and text:
                found[pid] = str(text)
        return found

    def get(self, parent_id: str) -> str | None:
        """Fetch a single parent section by parent_id from Qdrant."""
        if not parent_id:
            return None
        return self.get_many([parent_id]).get(parent_id)

    def __len__(self) -> int:
        """Return live count of points in the Qdrant parents collection (0 if unreachable)."""
        try:
            return int(self.client.count(collection_name=self.collection_name, exact=False).count)
        except Exception:  # noqa: BLE001
            return 0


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
        parent_store: ParentLookup,
        collection_name: str = "neoma_knowledge_base",
        oversample_factor: int = 2,
    ) -> None:
        """Bind Qdrant client, embedding client, and ParentLookup for baseline dense retrieval."""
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
            using=DENSE_VECTOR_NAME,
            limit=limit,
            with_payload=True,
        )
        return list(response.points)

    def expand_to_parents(self, points: list[Any], top_k: int) -> list[RetrievedChunk]:
        """Step 3: Deduplicate child hits by parent_id and batch-expand to full parent texts."""
        seen_parents: set[str] = set()
        selected: list[tuple[dict[str, Any], float, str]] = []

        for pt in points:
            payload = dict(pt.payload or {})
            parent_id = str(payload.get("parent_id", ""))
            dedup_key = parent_id or str(payload.get("chunk_id", pt.id))
            if dedup_key in seen_parents:
                continue
            seen_parents.add(dedup_key)
            selected.append((payload, float(pt.score), parent_id))
            if len(selected) >= top_k:
                break

        parent_texts = self.parent_store.get_many([pid for _, _, pid in selected if pid])

        results: list[RetrievedChunk] = []
        for payload, score, parent_id in selected:
            results.append(
                RetrievedChunk(
                    chunk_id=str(payload.get("chunk_id", "")),
                    parent_id=parent_id,
                    url=str(payload.get("url", "")),
                    score=round(score, 4),
                    lang=str(payload.get("lang", "")),
                    title=str(payload.get("title", "")),
                    section=str(payload.get("section", "")),
                    campus=list(payload.get("campus") or []),
                    program=payload.get("program"),
                    academic_year=payload.get("academic_year"),
                    child_text=str(payload.get("text", "")),
                    parent_text=parent_texts.get(parent_id) if parent_id else None,
                )
            )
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
    parents_path: Path | None = None,
    collection_name: str | None = None,
    parents_collection: str | None = None,
) -> DenseRetriever:
    """Factory wiring QdrantClient, EmbeddingClient, and live QdrantParentStore from .env."""
    load_dotenv()
    client = create_qdrant_client()
    embedder = create_embedding_client()
    resolved_collection = (
        collection_name or os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base")
    ).strip()
    resolved_parents = (
        parents_collection or os.getenv("QDRANT_PARENTS_COLLECTION", DEFAULT_PARENTS_COLLECTION)
    ).strip()
    parent_store: ParentLookup = (
        ParentStore.from_jsonl(parents_path)
        if parents_path is not None
        else QdrantParentStore(client=client, collection_name=resolved_parents)
    )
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
    """End-to-end retrieval orchestrator called by main(), detailing every retrieval stage."""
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
        f"in {trace.expand_ms:.2f} ms"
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
    parser.add_argument(
        "--parents",
        type=Path,
        default=None,
        help="Optional local parents.jsonl override (default: live Qdrant neoma_parents).",
    )
    args = parser.parse_args()

    retriever = create_dense_retriever(parents_path=args.parents)
    run_retrieval_pipeline(query=args.query, retriever=retriever, top_k=args.top_k, verbose=True)


if __name__ == "__main__":
    main()
