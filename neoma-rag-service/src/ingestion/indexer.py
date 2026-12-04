"""ingestion/indexer.py - Step 10 Qdrant vector indexer with incremental content_hash skip.

Wiring:
  Input:  data/clean/chunks.jsonl (3,528 child chunks with metadata)
  Action: ensure Cosine collection + payload indexes -> skip unchanged -> embed -> upsert
  Output: searchable Qdrant collection with all 9 required metadata fields + parent_id + text
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

from models.embeddings import EmbeddingClient, create_embedding_client

POINT_ID_NAMESPACE = uuid.UUID("7f3b5c42-9a1e-4d88-b610-3e4a8c1f2099")

INDEXED_KEYWORD_FIELDS = (
    "lang",
    "slice_id",
    "source_type",
    "doc_type",
    "program",
    "campus",
    "academic_year",
    "content_hash",
)


@dataclass(frozen=True)
class IndexStats:
    """Summary counters from one indexing run."""

    total_chunks: int
    indexed: int
    skipped_unchanged: int
    collection_count: int
    elapsed_seconds: float


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUIDv5 Qdrant point ID from a chunk_id so upserts stay idempotent."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


def build_chunk_payload(chunk: dict[str, Any]) -> dict[str, Any]:
    """Map a chunks.jsonl row to Qdrant payload containing all 9 required Chunk Metadata fields."""
    return {
        "chunk_id": chunk["chunk_id"],
        "parent_id": chunk["parent_id"],
        "url": chunk["doc_url"],
        "slice_id": chunk["slice_id"],
        "source_type": chunk["source_type"],
        "doc_type": chunk["doc_type"],
        "lang": chunk["lang"],
        "campus": chunk.get("campus") or [],
        "program": chunk.get("program"),
        "academic_year": chunk.get("academic_year"),
        "scraped_at": chunk["scraped_at"],
        "content_hash": chunk["content_hash"],
        "title": chunk.get("title", ""),
        "section": chunk.get("section", ""),
        "breadcrumb": chunk.get("breadcrumb", ""),
        "token_count": chunk.get("token_count", 0),
        "text": chunk["text"],
    }


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Read all child chunk records from a JSONL file."""
    chunks: list[dict[str, Any]] = []
    with chunks_path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                chunks.append(json.loads(line))
    return chunks


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    dimensions: int,
) -> None:
    """Create the Qdrant Cosine collection + payload indexes, validating dims if present."""
    if client.collection_exists(collection_name):
        info = client.get_collection(collection_name)
        vectors_cfg = info.config.params.vectors
        existing_size = getattr(vectors_cfg, "size", None)
        if existing_size is not None and existing_size != dimensions:
            raise ValueError(
                f"Collection {collection_name!r} has vector size {existing_size}, "
                f"cannot index {dimensions}-dim vectors (recreate collection to change models)."
            )
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=models.VectorParams(size=dimensions, distance=models.Distance.COSINE),
    )
    for field in INDEXED_KEYWORD_FIELDS:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def _existing_hashes(
    client: QdrantClient,
    collection_name: str,
    point_ids: list[str],
) -> dict[str, str]:
    """Fetch stored content_hash values for existing point IDs to skip unchanged chunks."""
    records = client.retrieve(
        collection_name=collection_name,
        ids=point_ids,
        with_payload=["content_hash"],
        with_vectors=False,
    )
    return {
        str(rec.id): str((rec.payload or {}).get("content_hash", ""))
        for rec in records
    }


def index_chunks(
    chunks: list[dict[str, Any]],
    embedder: EmbeddingClient,
    client: QdrantClient,
    collection_name: str,
    batch_size: int = 32,
    verbose: bool = True,
) -> IndexStats:
    """Embed and upsert only new or changed chunks into Qdrant, returning run metrics."""
    t0 = time.perf_counter()
    ensure_collection(client, collection_name, embedder.dimensions)

    indexed = 0
    skipped = 0
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [chunk_point_id(c["chunk_id"]) for c in batch]
        stored = _existing_hashes(client, collection_name, ids)

        to_embed: list[tuple[str, dict[str, Any]]] = []
        for pid, chunk in zip(ids, batch, strict=True):
            if stored.get(pid) == chunk["content_hash"]:
                skipped += 1
            else:
                to_embed.append((pid, chunk))

        if not to_embed:
            continue

        vectors = embedder.embed_documents([chunk["text"] for _, chunk in to_embed])
        points = [
            models.PointStruct(id=pid, vector=vec, payload=build_chunk_payload(chunk))
            for (pid, chunk), vec in zip(to_embed, vectors, strict=True)
        ]
        client.upsert(collection_name=collection_name, points=points, wait=True)
        indexed += len(points)

        if verbose and (indexed % 160 == 0 or start + batch_size >= total):
            done = start + len(batch)
            print(
                f"  [{done:>4}/{total}] indexed={indexed} skipped={skipped} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    count = client.count(collection_name=collection_name, exact=True).count
    return IndexStats(
        total_chunks=total,
        indexed=indexed,
        skipped_unchanged=skipped,
        collection_count=count,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


def resolve_qdrant_connection(
    url: str | None = None,
    api_key: str | None = None,
) -> tuple[str, str | None]:
    """Resolve Qdrant (url, api_key): prefer QDRANT_CLUSTER_ENDPOINT (cloud), else QDRANT_URL."""
    if url is not None:
        resolved_url = url.strip()
        resolved_key = (api_key or "").strip() or None
    else:
        cloud_url = os.getenv("QDRANT_CLUSTER_ENDPOINT", "").strip()
        local_url = os.getenv("QDRANT_URL", "").strip()
        if cloud_url:
            resolved_url = cloud_url
            raw_key = api_key if api_key is not None else os.getenv("QDRANT_API_KEY", "")
            resolved_key = raw_key.strip() or None
        elif local_url:
            resolved_url = local_url
            resolved_key = (api_key or "").strip() or None
        else:
            raise ValueError(
                "Set QDRANT_CLUSTER_ENDPOINT or QDRANT_URL in .env (or pass url explicitly)."
            )
    if not resolved_url:
        raise ValueError("Resolved Qdrant URL is empty.")
    return resolved_url, resolved_key


def create_qdrant_client(
    url: str | None = None,
    api_key: str | None = None,
) -> QdrantClient:
    """Build a QdrantClient preferring QDRANT_CLUSTER_ENDPOINT (cloud) over QDRANT_URL (local)."""
    load_dotenv()
    resolved_url, resolved_key = resolve_qdrant_connection(url=url, api_key=api_key)
    return QdrantClient(
        url=resolved_url,
        api_key=resolved_key,
        timeout=60.0,
        check_compatibility=False,
    )


def verify_query(
    client: QdrantClient,
    embedder: EmbeddingClient,
    collection_name: str,
    query: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """Run one smoke-test semantic search and return top hits with scores and metadata."""
    q_vec = embedder.embed_query(query)
    response = client.query_points(
        collection_name=collection_name,
        query=q_vec,
        limit=limit,
        with_payload=True,
    )
    hits: list[dict[str, Any]] = []
    for pt in response.points:
        payload = pt.payload or {}
        hits.append(
            {
                "score": round(pt.score, 4),
                "url": payload.get("url"),
                "lang": payload.get("lang"),
                "doc_type": payload.get("doc_type"),
                "campus": payload.get("campus"),
                "program": payload.get("program"),
                "academic_year": payload.get("academic_year"),
                "parent_id": payload.get("parent_id"),
                "snippet": str(payload.get("text", ""))[:140].replace("\n", " "),
            }
        )
    return hits


def main() -> None:
    """CLI entrypoint to index chunks.jsonl into Qdrant and optionally run a verification query."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Index NEOMA chunks into Qdrant.")
    parser.add_argument("--chunks", type=Path, default=Path("data/clean/chunks.jsonl"))
    parser.add_argument(
        "--collection",
        type=str,
        default=os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base"),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-query", type=str, default=None)
    args = parser.parse_args()

    embedder = create_embedding_client()
    client = create_qdrant_client()

    if args.verify_query:
        hits = verify_query(client, embedder, args.collection, args.verify_query)
        print(f"\nQuery: {args.verify_query}")
        for idx, hit in enumerate(hits, start=1):
            print(f"  #{idx} ({hit['score']}) [{hit['lang']}] {hit['url']}")
            print(
                f"      program={hit['program']} | campus={hit['campus']} | "
                f"year={hit['academic_year']} | parent={hit['parent_id']}"
            )
            print(f"      {hit['snippet']}...")
        return

    chunks = load_chunks(args.chunks)
    print(
        f"Indexing {len(chunks)} chunks -> Qdrant collection '{args.collection}' "
        f"using {embedder.provider} ({embedder.model_name}, {embedder.dimensions}d)"
    )
    stats = index_chunks(chunks, embedder, client, args.collection, batch_size=args.batch_size)
    print(
        f"\nDone: indexed={stats.indexed}, skipped={stats.skipped_unchanged}, "
        f"collection_count={stats.collection_count}/{stats.total_chunks} "
        f"in {stats.elapsed_seconds}s"
    )


if __name__ == "__main__":
    main()
