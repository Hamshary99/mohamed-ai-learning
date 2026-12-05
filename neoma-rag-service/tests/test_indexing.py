"""tests/test_indexing.py - Unit tests for Step 10 embeddings factory and Qdrant indexer."""

from __future__ import annotations

import math

import pytest
from qdrant_client import QdrantClient

from ingestion.indexer import (
    build_chunk_payload,
    ensure_collection,
    index_chunks,
    read_corpus_version,
    resolve_qdrant_connection,
    sync_corpus_to_qdrant,
    verify_query,
)
from models.embeddings import l2_normalize
from retrieval.cache import LiveCorpusVersion
from retrieval.dense import QdrantParentStore

REQUIRED_METADATA_FIELDS = {
    "url",
    "source_type",
    "doc_type",
    "lang",
    "campus",
    "program",
    "academic_year",
    "scraped_at",
    "content_hash",
}


class FakeEmbedder:
    """Deterministic offline embedder for testing indexing and search without network calls."""

    provider = "fake"
    model_name = "fake-4d"
    dimensions = 4

    def __init__(self) -> None:
        self.calls = 0

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        raw = [
            1.0 if "tuition" in low or "fee" in low else 0.1,
            1.0 if "reims" in low or "campus" in low else 0.1,
            1.0 if "visa" in low else 0.1,
            0.2,
        ]
        return l2_normalize(raw)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _sample_chunks() -> list[dict[str, object]]:
    return [
        {
            "chunk_id": "doc1_p000_c00",
            "parent_id": "doc1_p000",
            "doc_url": "https://neoma-bs.com/programmes/master-management",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "en",
            "title": "Master in Management",
            "section": "Tuition Fees",
            "campus": ["Reims", "Rouen"],
            "program": "Master in Management",
            "academic_year": "2026-27",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "hash_v1_aaa",
            "breadcrumb": "[Master in Management | EN | Reims, Rouen | 2026-27 | Tuition Fees]",
            "text": "Master in Management tuition fee is 18,000 EUR per year.",
            "token_count": 12,
        },
        {
            "chunk_id": "doc2_p000_c00",
            "parent_id": "doc2_p000",
            "doc_url": "https://neoma-bs.com/about-neoma/campuses/reims",
            "slice_id": "about_campuses",
            "source_type": "official_site",
            "doc_type": "campus_page",
            "lang": "en",
            "title": "Reims Campus",
            "section": "Overview",
            "campus": ["Reims"],
            "program": None,
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "hash_v1_bbb",
            "breadcrumb": "[Reims Campus | EN | Reims | Overview]",
            "text": "The Reims campus is connected by tramway between its two sites.",
            "token_count": 12,
        },
    ]


def test_l2_normalize_produces_unit_vector() -> None:
    """l2_normalize scales arbitrary non-zero vectors to length 1.0 and handles zeros safely."""
    unit = l2_normalize([3.0, 4.0])
    assert math.isclose(math.sqrt(sum(v * v for v in unit)), 1.0, rel_tol=1e-6)
    assert l2_normalize([0.0, 0.0]) == [0.0, 0.0]


def test_build_chunk_payload_has_all_required_metadata() -> None:
    """Every Qdrant payload must include all 9 Chunk Metadata fields plus parent_id and text."""
    payload = build_chunk_payload(_sample_chunks()[0])
    assert REQUIRED_METADATA_FIELDS.issubset(payload.keys())
    assert payload["parent_id"] == "doc1_p000"
    assert payload["url"] == "https://neoma-bs.com/programmes/master-management"


def test_index_chunks_incremental_skip_and_reembed_on_change() -> None:
    """Indexer skips unchanged hashes on re-run and re-embeds only changed chunks."""
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    chunks = _sample_chunks()

    first = index_chunks(chunks, embedder, client, "neoma_test", batch_size=2, verbose=False)
    assert first.indexed == 2
    assert first.skipped_unchanged == 0
    assert first.collection_count == 2
    assert embedder.calls == 1

    second = index_chunks(chunks, embedder, client, "neoma_test", batch_size=2, verbose=False)
    assert second.indexed == 0
    assert second.skipped_unchanged == 2
    assert second.collection_count == 2
    assert embedder.calls == 1

    chunks[0]["content_hash"] = "hash_v2_aaa"
    third = index_chunks(chunks, embedder, client, "neoma_test", batch_size=2, verbose=False)
    assert third.indexed == 1
    assert third.skipped_unchanged == 1
    assert third.collection_count == 2
    assert embedder.calls == 2


def test_ensure_collection_rejects_dimension_mismatch() -> None:
    """Mixing two embedding models with different dimensions in one collection must raise."""
    client = QdrantClient(":memory:")
    ensure_collection(client, "neoma_dims", dimensions=4)
    with pytest.raises(ValueError, match="vector size 4"):
        ensure_collection(client, "neoma_dims", dimensions=8)


def test_verify_query_returns_ranked_chunk_with_metadata() -> None:
    """Semantic search returns the matching chunk along with its URL and program metadata."""
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    index_chunks(_sample_chunks(), embedder, client, "neoma_search", verbose=False)

    hits = verify_query(client, embedder, "neoma_search", "What is the tuition fee?", limit=2)
    assert len(hits) == 2
    assert hits[0]["url"] == "https://neoma-bs.com/programmes/master-management"
    assert hits[0]["program"] == "Master in Management"
    assert hits[0]["academic_year"] == "2026-27"


def test_resolve_qdrant_connection_prefers_cloud_and_falls_back_to_local(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cloud endpoint uses QDRANT_API_KEY; local QDRANT_URL omits API key; empty raises."""
    monkeypatch.setenv("QDRANT_CLUSTER_ENDPOINT", "https://cluster.qdrant.io:6333")
    monkeypatch.setenv("QDRANT_API_KEY", "secret-key")
    monkeypatch.setenv("QDRANT_URL", "http://127.0.0.1:6333")
    assert resolve_qdrant_connection() == ("https://cluster.qdrant.io:6333", "secret-key")

    monkeypatch.setenv("QDRANT_CLUSTER_ENDPOINT", "")
    assert resolve_qdrant_connection() == ("http://127.0.0.1:6333", None)

    monkeypatch.setenv("QDRANT_URL", "")
    with pytest.raises(ValueError, match="QDRANT_CLUSTER_ENDPOINT"):
        resolve_qdrant_connection()


def test_sync_corpus_to_qdrant_parents_chunks_live_version_and_prune() -> None:
    """All-in-Qdrant sync writes parents -> dense+sparse chunks -> corpus_version and prunes."""
    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    chunks = _sample_chunks()
    parents = [
        {
            "parent_id": "doc1_p000",
            "doc_url": "https://neoma-bs.com/programmes/master-management",
            "title": "Master in Management",
            "section": "Tuition Fees",
            "lang": "en",
            "content_hash": "p_hash_1",
            "text": "FULL PARENT: Master in Management tuition fee is 18,000 EUR per year.",
        },
        {
            "parent_id": "doc2_p000",
            "doc_url": "https://neoma-bs.com/about-neoma/campuses/reims",
            "title": "Reims Campus",
            "section": "Overview",
            "lang": "en",
            "content_hash": "p_hash_2",
            "text": "FULL PARENT: Reims campus has two sites connected by tramway.",
        },
    ]

    first = sync_corpus_to_qdrant(
        parents=parents,
        chunks=chunks,
        embedder=embedder,
        client=client,
        chunks_collection="neoma_chunks_sync",
        parents_collection="neoma_parents_sync",
        verbose=False,
    )
    assert first.parents.indexed == 2
    assert first.chunks.indexed == 2
    assert read_corpus_version(client, "neoma_parents_sync") == first.corpus_version

    # QdrantParentStore batch-fetches full parent text with zero JSONL files.
    pstore = QdrantParentStore(client=client, collection_name="neoma_parents_sync")
    fetched = pstore.get_many(["doc1_p000", "doc2_p000"])
    assert "18,000 EUR" in fetched["doc1_p000"]
    assert "tramway" in fetched["doc2_p000"]

    # LiveCorpusVersion caches within TTL and refreshes after TTL expires when corpus changes.
    live_ver = LiveCorpusVersion(
        client=client,
        parents_collection="neoma_parents_sync",
        ttl_seconds=60.0,
    )
    assert live_ver(now=100.0) == first.corpus_version

    # Drop doc2 and re-sync with prune_stale=True -> version changes and stale records are removed.
    second = sync_corpus_to_qdrant(
        parents=[parents[0]],
        chunks=[chunks[0]],
        embedder=embedder,
        client=client,
        chunks_collection="neoma_chunks_sync",
        parents_collection="neoma_parents_sync",
        prune_stale=True,
        verbose=False,
    )
    assert second.corpus_version != first.corpus_version
    assert second.pruned_chunks == 1
    assert second.pruned_parents == 1
    assert live_ver(now=110.0) == first.corpus_version  # still inside 60s TTL
    assert live_ver(now=170.0) == second.corpus_version  # refreshed after TTL
    assert pstore.get("doc2_p000") is None
