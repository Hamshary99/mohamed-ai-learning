"""tests/test_retrieval.py - Offline unit tests for Step 11 Parent-Child dense retrieval."""

from __future__ import annotations

import json
from pathlib import Path

from qdrant_client import QdrantClient

from ingestion.indexer import index_chunks
from models.embeddings import l2_normalize
from retrieval.dense import DenseRetriever, ParentStore, run_retrieval_pipeline


class FakeEmbedder:
    """Deterministic offline 4D embedder for testing dense retrieval & parent expansion."""

    provider = "fake"
    model_name = "fake-4d"
    dimensions = 4

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        return l2_normalize(
            [
                1.0 if "tuition" in low or "fee" in low else 0.05,
                0.8 if "gap" in low or "admin" in low else 0.05,
                1.0 if "campus" in low or "reims" in low else 0.05,
                0.1,
            ]
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def _seed_qdrant_and_parents(tmp_path: Path) -> tuple[QdrantClient, FakeEmbedder, ParentStore]:
    """Create 2 children sharing parent_A plus 1 child under parent_B."""
    chunks = [
        {
            "chunk_id": "mim_p001_c00",
            "parent_id": "mim_p001",
            "doc_url": "https://neoma-bs.com/programmes/master-management",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "en",
            "title": "Master in Management",
            "section": "Tuition fees",
            "campus": ["Reims", "Rouen"],
            "program": "Master in Management",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h1",
            "breadcrumb": "[MiM | EN | Tuition fees]",
            "text": "Tuition fee is 36,000 EUR for Master in Management.",
            "token_count": 10,
        },
        {
            "chunk_id": "mim_p001_c01",
            "parent_id": "mim_p001",
            "doc_url": "https://neoma-bs.com/programmes/master-management",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "en",
            "title": "Master in Management",
            "section": "Tuition fees",
            "campus": ["Reims", "Rouen"],
            "program": "Master in Management",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h2",
            "breadcrumb": "[MiM | EN | Tuition fees]",
            "text": "Admin fee is 500 EUR per year plus gap semester fee.",
            "token_count": 11,
        },
        {
            "chunk_id": "reims_p000_c00",
            "parent_id": "reims_p000",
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
            "content_hash": "h3",
            "breadcrumb": "[Reims | EN | Overview]",
            "text": "Reims campus has two sites connected by tramway.",
            "token_count": 9,
        },
    ]

    parents_file = tmp_path / "parents.jsonl"
    parents_file.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "parent_id": "mim_p001",
                        "text": (
                            "FULL PARENT SECTION: Tuition fee is 36,000 EUR. "
                            "Admin fee is 500 EUR/yr. Gap semester fee is 1,350 EUR."
                        ),
                    }
                ),
                json.dumps(
                    {
                        "parent_id": "reims_p000",
                        "text": "FULL PARENT SECTION: Reims campus has two sites linked by tram.",
                    }
                ),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    client = QdrantClient(":memory:")
    embedder = FakeEmbedder()
    index_chunks(chunks, embedder, client, "neoma_test", verbose=False)
    return client, embedder, ParentStore.from_jsonl(parents_file)


def test_dense_retriever_deduplicates_children_and_expands_parents(tmp_path: Path) -> None:
    """Two child hits from the same parent collapse into one expanded full parent section."""
    client, embedder, parent_store = _seed_qdrant_and_parents(tmp_path)
    retriever = DenseRetriever(client, embedder, parent_store, collection_name="neoma_test")

    trace = run_retrieval_pipeline(
        "What are the tuition and admin fees?",
        retriever=retriever,
        top_k=2,
        verbose=False,
    )

    assert trace.raw_children_count == 3
    assert trace.unique_parents_count == 2
    assert trace.results[0].parent_id == "mim_p001"
    assert "FULL PARENT SECTION: Tuition fee is 36,000 EUR" in trace.results[0].context_text
    assert "Gap semester fee is 1,350 EUR" in trace.results[0].context_text
    assert trace.unique_urls == [
        "https://neoma-bs.com/programmes/master-management",
        "https://neoma-bs.com/about-neoma/campuses/reims",
    ]
    assert "[Source 1] | URL: https://neoma-bs.com/programmes/master-management" in (
        trace.formatted_context
    )
