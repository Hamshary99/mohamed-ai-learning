"""ingestion/indexer.py - All-in-Qdrant indexer (Dense + Sparse BM25 chunks, Parents, Metadata).

Wiring:
  Input:  data/clean/parents.jsonl (2,410 full parent sections)
          data/clean/chunks.jsonl  (3,528 child chunks with metadata)
  Action: strict write order so live readers never see dangling parent_ids:
          1. Upsert vectorless `neoma_parents` collection (skip unchanged content_hash)
          2. Upsert `neoma_knowledge_base` with named `dense` (1024d Cosine) + `bm25` (sparse IDF)
          3. Publish deterministic `corpus_version` metadata point into `neoma_parents`
          4. Optionally prune stale parent/chunk IDs removed from the corpus
  Output: 100% live Qdrant Cloud knowledge base (zero baked JSONL files needed in Docker)
"""

from __future__ import annotations

import argparse
import hashlib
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
from retrieval.bm25 import (
    DEFAULT_BM25_AVGDL,
    SPARSE_VECTOR_NAME,
    encode_bm25_document,
    tokenize_bilingual,
)

DENSE_VECTOR_NAME = "dense"
DEFAULT_PARENTS_COLLECTION = "neoma_parents"

POINT_ID_NAMESPACE = uuid.UUID("7f3b5c42-9a1e-4d88-b610-3e4a8c1f2099")
PARENT_ID_NAMESPACE = uuid.UUID("a4d89e12-5b20-4c91-8e73-1f02b9c43011")
CORPUS_META_POINT_ID = "00000000-0000-4000-8000-000000000001"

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
    """Summary counters from one chunk indexing run."""

    total_chunks: int
    indexed: int
    skipped_unchanged: int
    collection_count: int
    elapsed_seconds: float


@dataclass(frozen=True)
class ParentIndexStats:
    """Summary counters from one parent collection sync."""

    total_parents: int
    indexed: int
    skipped_unchanged: int
    collection_count: int
    elapsed_seconds: float


@dataclass(frozen=True)
class CorpusSyncStats:
    """End-to-end All-in-Qdrant corpus sync telemetry."""

    parents: ParentIndexStats
    chunks: IndexStats
    corpus_version: str
    pruned_chunks: int = 0
    pruned_parents: int = 0


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUIDv5 Qdrant point ID from a chunk_id so upserts stay idempotent."""
    return str(uuid.uuid5(POINT_ID_NAMESPACE, chunk_id))


def parent_point_id(parent_id: str) -> str:
    """Derive a deterministic UUIDv5 Qdrant point ID from a parent_id."""
    return str(uuid.uuid5(PARENT_ID_NAMESPACE, parent_id))


def compute_corpus_fingerprint(chunks: list[dict[str, Any]]) -> str:
    """Compute a deterministic 16-char SHA-256 fingerprint over all (chunk_id, content_hash)."""
    if not chunks:
        return "empty"
    digest = hashlib.sha256()
    pairs = sorted((str(c["chunk_id"]), str(c.get("content_hash", ""))) for c in chunks)
    for cid, chash in pairs:
        digest.update(f"{cid}:{chash}\n".encode())
    return digest.hexdigest()[:16]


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


def build_parent_payload(parent: dict[str, Any]) -> dict[str, Any]:
    """Map a parents.jsonl row to a compact Qdrant parent payload."""
    return {
        "parent_id": str(parent["parent_id"]),
        "url": str(parent.get("doc_url") or parent.get("url") or ""),
        "title": str(parent.get("title", "")),
        "section": str(parent.get("section", "")),
        "lang": str(parent.get("lang", "")),
        "campus": list(parent.get("campus") or []),
        "program": parent.get("program"),
        "academic_year": parent.get("academic_year"),
        "content_hash": str(parent.get("content_hash", "")),
        "token_count": int(parent.get("token_count", 0)),
        "text": str(parent["text"]),
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read all non-empty JSON objects from a JSONL file."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Read all child chunk records from a JSONL file."""
    return load_jsonl(chunks_path)


def load_parents(parents_path: Path) -> list[dict[str, Any]]:
    """Read all parent section records from a JSONL file."""
    return load_jsonl(parents_path)


def _extract_dense_vector_size(vectors_cfg: Any) -> int | None:
    """Extract dense vector size from either named-dict or single-VectorParams Qdrant config."""
    if isinstance(vectors_cfg, dict):
        dense_cfg = vectors_cfg.get(DENSE_VECTOR_NAME)
        return getattr(dense_cfg, "size", None) if dense_cfg is not None else None
    return getattr(vectors_cfg, "size", None)


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    dimensions: int,
) -> None:
    """Create the Qdrant Dense + Sparse BM25 collection + payload indexes, validating dims."""
    if client.collection_exists(collection_name):
        info = client.get_collection(collection_name)
        existing_size = _extract_dense_vector_size(info.config.params.vectors)
        if existing_size is not None and existing_size != dimensions:
            raise ValueError(
                f"Collection {collection_name!r} has vector size {existing_size}, "
                f"cannot index {dimensions}-dim vectors (recreate collection to change models)."
            )
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=dimensions,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(
                modifier=models.Modifier.IDF,
            )
        },
    )
    for field in INDEXED_KEYWORD_FIELDS:
        client.create_payload_index(
            collection_name=collection_name,
            field_name=field,
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def ensure_parents_collection(
    client: QdrantClient,
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
) -> None:
    """Create the vectorless Qdrant collection storing full parent sections + corpus metadata."""
    if client.collection_exists(parents_collection):
        return
    client.create_collection(collection_name=parents_collection, vectors_config={})


def _existing_hashes(
    client: QdrantClient,
    collection_name: str,
    point_ids: list[str],
) -> dict[str, str]:
    """Fetch stored content_hash values for existing point IDs to skip unchanged records."""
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


def index_parents(
    parents: list[dict[str, Any]],
    client: QdrantClient,
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
    batch_size: int = 64,
    verbose: bool = True,
) -> ParentIndexStats:
    """Upsert new or changed parent sections into the vectorless Qdrant parents collection."""
    t0 = time.perf_counter()
    ensure_parents_collection(client, parents_collection)

    indexed = 0
    skipped = 0
    total = len(parents)

    for start in range(0, total, batch_size):
        batch = parents[start : start + batch_size]
        ids = [parent_point_id(str(p["parent_id"])) for p in batch]
        stored = _existing_hashes(client, parents_collection, ids)

        points: list[models.PointStruct] = []
        for pid, parent in zip(ids, batch, strict=True):
            incoming_hash = str(parent.get("content_hash", ""))
            if incoming_hash and stored.get(pid) == incoming_hash:
                skipped += 1
                continue
            points.append(
                models.PointStruct(id=pid, vector={}, payload=build_parent_payload(parent))
            )

        if points:
            client.upsert(collection_name=parents_collection, points=points, wait=True)
            indexed += len(points)

        if verbose and (indexed % 512 == 0 or start + batch_size >= total):
            done = start + len(batch)
            print(
                f"  [parents {done:>4}/{total}] indexed={indexed} skipped={skipped} "
                f"({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    count = client.count(collection_name=parents_collection, exact=True).count
    return ParentIndexStats(
        total_parents=total,
        indexed=indexed,
        skipped_unchanged=skipped,
        collection_count=count,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )


def _compute_avgdl(chunks: list[dict[str, Any]]) -> float:
    """Compute average bilingual token length across chunks for Okapi BM25 TF scaling."""
    if not chunks:
        return DEFAULT_BM25_AVGDL
    total_len = sum(len(tokenize_bilingual(str(c.get("text", "")))) for c in chunks)
    return max(total_len / len(chunks), 1.0)


def index_chunks(
    chunks: list[dict[str, Any]],
    embedder: EmbeddingClient | None,
    client: QdrantClient,
    collection_name: str,
    batch_size: int = 32,
    verbose: bool = True,
    precomputed_dense: dict[str, list[float]] | None = None,
    dimensions: int | None = None,
) -> IndexStats:
    """Embed (or reuse) dense vectors + compute sparse BM25 vectors and upsert changed chunks."""
    t0 = time.perf_counter()
    resolved_dims = dimensions or (embedder.dimensions if embedder is not None else 1024)
    ensure_collection(client, collection_name, resolved_dims)
    avgdl = _compute_avgdl(chunks)

    indexed = 0
    skipped = 0
    total = len(chunks)

    for start in range(0, total, batch_size):
        batch = chunks[start : start + batch_size]
        ids = [chunk_point_id(c["chunk_id"]) for c in batch]
        stored = _existing_hashes(client, collection_name, ids)

        to_upsert: list[tuple[str, dict[str, Any]]] = []
        for pid, chunk in zip(ids, batch, strict=True):
            if stored.get(pid) == chunk["content_hash"]:
                skipped += 1
            else:
                to_upsert.append((pid, chunk))

        if not to_upsert:
            continue

        # Reuse precomputed dense vectors when migrating without spending embedding quota.
        dense_by_pid: dict[str, list[float]] = {}
        need_embed: list[tuple[str, dict[str, Any]]] = []
        for pid, chunk in to_upsert:
            cached_vec = (precomputed_dense or {}).get(pid)
            if cached_vec is not None:
                dense_by_pid[pid] = cached_vec
            else:
                need_embed.append((pid, chunk))

        if need_embed:
            if embedder is None:
                raise ValueError("embedder is required for chunks without precomputed_dense.")
            vecs = embedder.embed_documents([chunk["text"] for _, chunk in need_embed])
            for (pid, _), vec in zip(need_embed, vecs, strict=True):
                dense_by_pid[pid] = vec

        points: list[models.PointStruct] = []
        for pid, chunk in to_upsert:
            s_idx, s_vals = encode_bm25_document(str(chunk["text"]), avgdl=avgdl)
            vector_map: dict[str, Any] = {DENSE_VECTOR_NAME: dense_by_pid[pid]}
            if s_idx:
                vector_map[SPARSE_VECTOR_NAME] = models.SparseVector(
                    indices=s_idx, values=s_vals
                )
            points.append(
                models.PointStruct(id=pid, vector=vector_map, payload=build_chunk_payload(chunk))
            )

        client.upsert(collection_name=collection_name, points=points, wait=True)
        indexed += len(points)

        if verbose and (indexed % 160 == 0 or start + batch_size >= total):
            done = start + len(batch)
            print(
                f"  [chunks  {done:>4}/{total}] indexed={indexed} skipped={skipped} "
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


def publish_corpus_version(
    client: QdrantClient,
    corpus_version: str,
    *,
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
    chunk_count: int = 0,
    parent_count: int = 0,
) -> None:
    """Publish the live corpus_version metadata record into Qdrant to invalidate stale caches."""
    ensure_parents_collection(client, parents_collection)
    client.upsert(
        collection_name=parents_collection,
        points=[
            models.PointStruct(
                id=CORPUS_META_POINT_ID,
                vector={},
                payload={
                    "_type": "corpus_meta",
                    "corpus_version": corpus_version,
                    "chunk_count": chunk_count,
                    "parent_count": parent_count,
                    "updated_at": time.time(),
                },
            )
        ],
        wait=True,
    )


def read_corpus_version(
    client: QdrantClient,
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
) -> str | None:
    """Read the active live corpus_version from Qdrant, returning None if absent/unreachable."""
    try:
        records = client.retrieve(
            collection_name=parents_collection,
            ids=[CORPUS_META_POINT_ID],
            with_payload=["corpus_version"],
            with_vectors=False,
        )
    except Exception:  # noqa: BLE001
        return None
    if not records:
        return None
    val = (records[0].payload or {}).get("corpus_version")
    return str(val) if val else None


def _prune_removed_points(
    client: QdrantClient,
    collection_name: str,
    valid_ids: set[str],
    *,
    preserve_ids: set[str] | None = None,
) -> int:
    """Delete Qdrant points whose IDs are no longer in the latest crawled corpus."""
    keep = valid_ids | (preserve_ids or set())
    stale_ids: list[str] = []
    offset: Any = None
    while True:
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=256,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for pt in points:
            pid = str(pt.id)
            if pid not in keep:
                stale_ids.append(pid)
        if next_offset is None:
            break
        offset = next_offset

    if stale_ids:
        client.delete(
            collection_name=collection_name,
            points_selector=models.PointIdsList(points=stale_ids),
            wait=True,
        )
    return len(stale_ids)


def sync_corpus_to_qdrant(
    *,
    parents: list[dict[str, Any]],
    chunks: list[dict[str, Any]],
    embedder: EmbeddingClient | None,
    client: QdrantClient,
    chunks_collection: str = "neoma_knowledge_base",
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
    batch_size: int = 32,
    prune_stale: bool = False,
    verbose: bool = True,
    precomputed_dense: dict[str, list[float]] | None = None,
    dimensions: int | None = None,
) -> CorpusSyncStats:
    """Sync parents + chunks + corpus_version in strict write order (zero dangling parents).

    Write order:
      1. Upsert `neoma_parents` FIRST (every incoming chunk's parent already exists).
      2. Upsert `neoma_knowledge_base` (named dense + sparse BM25) SECOND.
      3. Publish `corpus_version` LAST (live API instances auto-invalidate old cache entries).
      4. Optional prune removes deleted chunks first, then deleted parents.
    """
    parent_stats = index_parents(
        parents,
        client=client,
        parents_collection=parents_collection,
        batch_size=max(batch_size, 64),
        verbose=verbose,
    )
    chunk_stats = index_chunks(
        chunks,
        embedder=embedder,
        client=client,
        collection_name=chunks_collection,
        batch_size=batch_size,
        verbose=verbose,
        precomputed_dense=precomputed_dense,
        dimensions=dimensions,
    )
    corpus_version = compute_corpus_fingerprint(chunks)
    publish_corpus_version(
        client,
        corpus_version,
        parents_collection=parents_collection,
        chunk_count=len(chunks),
        parent_count=len(parents),
    )

    pruned_chunks = 0
    pruned_parents = 0
    if prune_stale:
        valid_chunk_ids = {chunk_point_id(str(c["chunk_id"])) for c in chunks}
        valid_parent_ids = {parent_point_id(str(p["parent_id"])) for p in parents}
        pruned_chunks = _prune_removed_points(client, chunks_collection, valid_chunk_ids)
        pruned_parents = _prune_removed_points(
            client,
            parents_collection,
            valid_parent_ids,
            preserve_ids={CORPUS_META_POINT_ID},
        )

    return CorpusSyncStats(
        parents=parent_stats,
        chunks=chunk_stats,
        corpus_version=corpus_version,
        pruned_chunks=pruned_chunks,
        pruned_parents=pruned_parents,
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
    """Run one smoke-test dense semantic search and return top hits with scores and metadata."""
    q_vec = embedder.embed_query(query)
    response = client.query_points(
        collection_name=collection_name,
        query=q_vec,
        using=DENSE_VECTOR_NAME,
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
    """CLI entrypoint to sync parents + dense/sparse chunks + corpus_version into Qdrant."""
    load_dotenv()
    parser = argparse.ArgumentParser(description="Sync NEOMA parents & chunks into Qdrant.")
    parser.add_argument("--chunks", type=Path, default=Path("data/clean/chunks.jsonl"))
    parser.add_argument("--parents", type=Path, default=Path("data/clean/parents.jsonl"))
    parser.add_argument(
        "--collection",
        type=str,
        default=os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base"),
    )
    parser.add_argument(
        "--parents-collection",
        type=str,
        default=os.getenv("QDRANT_PARENTS_COLLECTION", DEFAULT_PARENTS_COLLECTION),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--prune-stale", action="store_true")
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

    parents = load_parents(args.parents)
    chunks = load_chunks(args.chunks)
    print(
        f"Syncing {len(parents)} parents -> '{args.parents_collection}' & "
        f"{len(chunks)} chunks (dense + sparse BM25) -> '{args.collection}' "
        f"using {embedder.provider} ({embedder.model_name}, {embedder.dimensions}d)"
    )
    stats = sync_corpus_to_qdrant(
        parents=parents,
        chunks=chunks,
        embedder=embedder,
        client=client,
        chunks_collection=args.collection,
        parents_collection=args.parents_collection,
        batch_size=args.batch_size,
        prune_stale=args.prune_stale,
    )
    print(
        f"\nDone: parents={stats.parents.indexed} indexed / {stats.parents.skipped_unchanged} "
        f"skipped | chunks={stats.chunks.indexed} indexed / {stats.chunks.skipped_unchanged} "
        f"skipped | corpus_version={stats.corpus_version} | "
        f"pruned=({stats.pruned_chunks} chunks, {stats.pruned_parents} parents)"
    )


if __name__ == "__main__":
    main()
