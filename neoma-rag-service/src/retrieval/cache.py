"""retrieval/cache.py - Strict zero-cost semantic query cache backed by Qdrant.

Wiring:
  Input:  (query_text, query_vector, lang, corpus_version)
  Action: search `neoma_query_cache` with Cosine score >= 0.94 + corpus/TTL/entity-number guards
  Output: CachedAnswer (0 LLM tokens on HIT) or None (MISS -> run full RAG and store)
"""

from __future__ import annotations

import hashlib
import os
import re
import time
import unicodedata
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from qdrant_client import QdrantClient, models

CACHE_ID_NAMESPACE = uuid.UUID("9c12e4f0-6b3d-4a8e-91a2-5d8e7c3b1044")

# High-signal domain entities whose mismatch must NEVER share a cached answer.
GUARD_ENTITIES = frozenset(
    {
        "bba",
        "gbba",
        "mim",
        "pge",
        "msc",
        "phd",
        "mba",
        "emba",
        "cesem",
        "tema",
        "ms",
        "reims",
        "rouen",
        "paris",
        "virtual",
        "virtuel",
        "caf",
        "crous",
        "erasmus",
        "visa",
        "vls",
        "ofii",
        "ameli",
        "cv",
        "gmat",
        "toefl",
        "ielts",
        "tage",
        "alternance",
        "apprentissage",
    }
)


@dataclass(frozen=True)
class CachedAnswer:
    """One verified semantic cache hit returned instead of calling the chat LLM."""

    question: str
    answer: str
    sources: list[str]
    score: float
    lang: str | None
    corpus_version: str
    created_at: float


def _normalize_unicode_digits(text: str) -> str:
    """Convert non-ASCII decimal digits (e.g. Arabic-Indic '٢٠٢٦', '٤') into ASCII digits."""
    out: list[str] = []
    for ch in text:
        if ch.isdigit() and not ch.isascii():
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except ValueError:
                pass
        out.append(ch)
    return "".join(out)


def extract_guard_tokens(text: str) -> frozenset[str]:
    """Extract digits/years and key NEOMA entities so lookalike queries never collide."""
    normalized_digits = _normalize_unicode_digits(text)
    ascii_text = (
        unicodedata.normalize("NFKD", normalized_digits)
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    words = re.findall(r"[a-z0-9]+", ascii_text)
    guards: set[str] = set()
    for token in words:
        if any(ch.isdigit() for ch in token) or token in GUARD_ENTITIES:
            guards.add(token)
    return frozenset(guards)


def compute_corpus_version(chunks_path: Path = Path("data/clean/chunks.jsonl")) -> str:
    """Return a short SHA-256 fingerprint of chunks.jsonl to auto-invalidate cache on re-crawl."""
    if not chunks_path.exists():
        return "dev"
    digest = hashlib.sha256()
    with chunks_path.open("rb") as fh:
        for block in iter(lambda: fh.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()[:16]


class LiveCorpusVersion:
    """TTL-cached live corpus_version reader backed by Qdrant (auto-invalidates cache on sync)."""

    def __init__(
        self,
        client: QdrantClient,
        parents_collection: str = "neoma_parents",
        *,
        ttl_seconds: float = 60.0,
        fallback: str = "v1",
    ) -> None:
        self.client = client
        self.parents_collection = parents_collection
        self.ttl_seconds = ttl_seconds
        self.fallback = fallback
        self._cached_version: str | None = None
        self._fetched_at: float = 0.0

    def __call__(self, *, now: float | None = None) -> str:
        """Return live corpus_version from Qdrant, refreshing at most once per ttl_seconds."""
        from ingestion.indexer import read_corpus_version

        ts = now if now is not None else time.monotonic()
        if self._cached_version is not None and (ts - self._fetched_at) < self.ttl_seconds:
            return self._cached_version
        live = read_corpus_version(self.client, self.parents_collection)
        if live:
            self._cached_version = live
            self._fetched_at = ts
            return live
        return self._cached_version or self.fallback


def _cache_point_id(query_text: str, lang: str | None, corpus_version: str) -> str:
    """Derive a deterministic UUIDv5 point ID for a cached query entry."""
    key = f"{corpus_version}|{lang or ''}|{query_text.strip().lower()}"
    return str(uuid.uuid5(CACHE_ID_NAMESPACE, key))


class SemanticQueryCache:
    """Strict Qdrant-backed semantic cache with threshold, TTL, corpus, and entity guards."""

    def __init__(
        self,
        client: QdrantClient,
        collection_name: str = "neoma_query_cache",
        dimensions: int = 1024,
        threshold: float = 0.94,
        ttl_seconds: int = 604800,
        enabled: bool = True,
    ) -> None:
        """Initialize semantic cache settings and verify valid similarity threshold."""
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"threshold must be in (0, 1], got {threshold}")
        self.client = client
        self.collection_name = collection_name
        self.dimensions = dimensions
        self.threshold = threshold
        self.ttl_seconds = ttl_seconds
        self.enabled = enabled
        self._initialized = False

    def ensure_collection(self) -> None:
        """Create the Cosine cache collection + corpus/lang payload indexes if missing."""
        if self._initialized:
            return
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            existing_size = getattr(info.config.params.vectors, "size", None)
            if existing_size is not None and existing_size != self.dimensions:
                raise ValueError(
                    f"Cache collection {self.collection_name!r} has vector size {existing_size}, "
                    f"expected {self.dimensions}."
                )
            self._initialized = True
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=models.VectorParams(
                size=self.dimensions,
                distance=models.Distance.COSINE,
            ),
        )
        for field in ("corpus_version", "lang"):
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name=field,
                field_schema=models.PayloadSchemaType.KEYWORD,
            )
        self._initialized = True

    def lookup(
        self,
        query_text: str,
        query_vector: list[float],
        *,
        lang: str | None = None,
        corpus_version: str = "v1",
        now: float | None = None,
    ) -> CachedAnswer | None:
        """Return a CachedAnswer only if similarity, corpus, TTL, and entity/number guards pass."""
        if not self.enabled:
            return None
        self.ensure_collection()

        must_filters: list[Any] = [
            models.FieldCondition(
                key="corpus_version",
                match=models.MatchValue(value=corpus_version),
            )
        ]
        if lang:
            must_filters.append(
                models.FieldCondition(key="lang", match=models.MatchValue(value=lang))
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=models.Filter(must=must_filters),
            score_threshold=self.threshold,
            limit=3,
            with_payload=True,
        )
        if not response.points:
            return None

        current_time = now if now is not None else time.time()
        incoming_guards = extract_guard_tokens(query_text)

        for pt in response.points:
            payload = pt.payload or {}
            created_at = float(payload.get("created_at", 0.0))
            if self.ttl_seconds > 0 and (current_time - created_at) > self.ttl_seconds:
                continue

            cached_q = str(payload.get("question", ""))
            if extract_guard_tokens(cached_q) != incoming_guards:
                continue

            return CachedAnswer(
                question=cached_q,
                answer=str(payload.get("answer", "")),
                sources=list(payload.get("sources") or []),
                score=round(float(pt.score), 4),
                lang=payload.get("lang"),
                corpus_version=str(payload.get("corpus_version", corpus_version)),
                created_at=created_at,
            )
        return None

    def store(
        self,
        query_text: str,
        query_vector: list[float],
        answer: str,
        sources: list[str],
        *,
        lang: str | None = None,
        corpus_version: str = "v1",
        now: float | None = None,
    ) -> None:
        """Upsert a grounded answer into Qdrant semantic cache keyed by query + corpus_version."""
        if not self.enabled:
            return
        self.ensure_collection()

        created_at = now if now is not None else time.time()
        pid = _cache_point_id(query_text, lang, corpus_version)
        payload = {
            "question": query_text,
            "answer": answer,
            "sources": list(sources),
            "lang": lang,
            "corpus_version": corpus_version,
            "created_at": created_at,
        }
        self.client.upsert(
            collection_name=self.collection_name,
            points=[models.PointStruct(id=pid, vector=query_vector, payload=payload)],
            wait=True,
        )

    def clear(self) -> None:
        """Delete the cache collection and reset initialization state."""
        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)
        self._initialized = False


def create_semantic_cache(
    client: QdrantClient,
    dimensions: int | None = None,
    enabled: bool | None = None,
) -> SemanticQueryCache:
    """Factory that creates SemanticQueryCache from environment variables with strict defaults."""
    load_dotenv()
    raw_enabled = os.getenv("SEMANTIC_CACHE_ENABLED", "true").strip().lower()
    is_enabled = enabled if enabled is not None else (raw_enabled in {"1", "true", "yes"})
    return SemanticQueryCache(
        client=client,
        collection_name=os.getenv("SEMANTIC_CACHE_COLLECTION", "neoma_query_cache").strip(),
        dimensions=dimensions or int(os.getenv("EMBEDDING_DIMENSIONS", "1024")),
        threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.94")),
        ttl_seconds=int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "604800")),
        enabled=is_enabled,
    )
