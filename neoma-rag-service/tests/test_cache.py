"""tests/test_cache.py - Offline unit tests for strict Qdrant semantic query cache."""

from __future__ import annotations

from pathlib import Path

from qdrant_client import QdrantClient

from models.embeddings import l2_normalize
from retrieval.cache import (
    SemanticQueryCache,
    compute_corpus_version,
    extract_guard_tokens,
)


def _make_cache(**kwargs: object) -> SemanticQueryCache:
    defaults: dict[str, object] = {
        "client": QdrantClient(":memory:"),
        "collection_name": "test_query_cache",
        "dimensions": 4,
        "threshold": 0.94,
        "ttl_seconds": 3600,
        "enabled": True,
    }
    defaults.update(kwargs)
    return SemanticQueryCache(**defaults)  # type: ignore[arg-type]


def test_extract_guard_tokens_captures_digits_years_and_entities() -> None:
    """Guard extractor preserves digits, intake years, campuses, and NEOMA program acronyms."""
    tokens = extract_guard_tokens("CROUS Level 4 exemption in PGE for 2026-27 at Reims?")
    assert {"crous", "4", "pge", "2026", "27", "reims"}.issubset(tokens)


def test_cache_hits_strict_paraphrase_and_misses_below_threshold() -> None:
    """Paraphrase above 0.96 with matching entities hits; unrelated vector below 0.96 misses."""
    cache = _make_cache()
    base_vec = l2_normalize([1.0, 0.2, 0.0, 0.0])
    near_vec = l2_normalize([1.0, 0.25, 0.0, 0.0])  # cosine ~0.9988 >= 0.96
    far_vec = l2_normalize([0.5, 0.8, 0.3, 0.0])  # cosine < 0.80

    cache.store(
        "What are the tuition fees for MiM?",
        base_vec,
        answer="MiM tuition is 36,000 EUR.",
        sources=["https://neoma-bs.com/programmes/master-management"],
        lang="en",
        corpus_version="v1",
        now=1000.0,
    )

    hit = cache.lookup(
        "How much are MiM tuition fees?",
        near_vec,
        lang="en",
        corpus_version="v1",
        now=1050.0,
    )
    assert hit is not None
    assert hit.answer == "MiM tuition is 36,000 EUR."
    assert hit.score >= 0.96

    miss = cache.lookup(
        "How much are MiM tuition fees?",
        far_vec,
        lang="en",
        corpus_version="v1",
        now=1050.0,
    )
    assert miss is None


def test_strict_digit_and_entity_guards_block_false_hits_even_at_score_1() -> None:
    """Lookalike queries differing in a digit or campus/program NEVER share a cached answer."""
    cache = _make_cache()
    identical_vec = l2_normalize([1.0, 0.0, 0.0, 0.0])

    cache.store(
        "What exemption does a CROUS Level 4 student get in PGE?",
        identical_vec,
        answer="Level 4 gets 3,200 EUR.",
        sources=["https://neoma-bs.com/crous.pdf"],
        lang="en",
        corpus_version="v1",
        now=1000.0,
    )
    assert (
        cache.lookup(
            "What exemption does a CROUS Level 5 student get in PGE?",
            identical_vec,
            lang="en",
            corpus_version="v1",
            now=1010.0,
        )
        is None
    )

    campus_vec = l2_normalize([0.0, 1.0, 0.0, 0.0])
    cache.store(
        "Where is the Reims campus located?",
        campus_vec,
        answer="Reims campus is in Reims.",
        sources=["https://neoma-bs.com/about-neoma/campuses/reims"],
        lang="en",
        corpus_version="v1",
        now=1000.0,
    )
    assert (
        cache.lookup(
            "Where is the Rouen campus located?",
            campus_vec,
            lang="en",
            corpus_version="v1",
            now=1010.0,
        )
        is None
    )


def test_cache_invalidates_on_corpus_version_ttl_and_disabled_flag() -> None:
    """Entries expire after TTL, ignore stale corpus versions, and bypass when disabled."""
    cache = _make_cache(ttl_seconds=60)
    vec = l2_normalize([0.0, 0.0, 1.0, 0.0])
    cache.store("CAF housing aid?", vec, "Apply at caf.fr", ["https://neoma-bs.com/caf"], now=100.0)

    assert cache.lookup("CAF housing aid?", vec, corpus_version="v2", now=110.0) is None
    assert cache.lookup("CAF housing aid?", vec, corpus_version="v1", now=200.0) is None

    disabled = _make_cache(enabled=False)
    disabled.store("CAF housing aid?", vec, "Apply at caf.fr", ["https://neoma-bs.com/caf"])
    assert disabled.lookup("CAF housing aid?", vec) is None


def test_compute_corpus_version_changes_when_chunks_change(tmp_path: Path) -> None:
    """Corpus version fingerprint is deterministic and updates when chunks.jsonl changes."""
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text('{"chunk_id":"1"}\n', encoding="utf-8")
    v1 = compute_corpus_version(chunks)
    assert v1 == compute_corpus_version(chunks)

    chunks.write_text('{"chunk_id":"1"}\n{"chunk_id":"2"}\n', encoding="utf-8")
    assert compute_corpus_version(chunks) != v1
