"""tests/test_hybrid.py - Offline unit tests for Step 15 FR/EN BM25, Hybrid 0.65/0.35 & lang."""

from __future__ import annotations

from qdrant_client import QdrantClient

from ingestion.indexer import index_chunks, sync_corpus_to_qdrant
from models.embeddings import l2_normalize
from retrieval.bm25 import BM25Index, QdrantBM25Searcher, tokenize_bilingual
from retrieval.dense import ParentStore, QdrantParentStore
from retrieval.hybrid import HybridRetriever
from retrieval.rag_chain import detect_query_language


def test_tokenize_bilingual_folds_accents_splits_elisions_and_keeps_acronyms() -> None:
    """French accents, apostrophes, and stopwords clean up cleanly while acronyms stay intact."""
    toks = tokenize_bilingual("Quels sont les frais de scolarité et l'aide du Global BBA ?")
    assert "scolarite" in toks
    assert "aide" in toks
    assert "global" in toks
    assert "bba" in toks
    assert "les" not in toks
    assert "l" not in toks


def test_detect_query_language_handles_fr_en_and_cross_lingual_terms() -> None:
    """French questions containing English program/UI terms still detect cleanly as FR."""
    assert (
        detect_query_language(
            "Quand ouvrent les candidatures au logement (Housing Application) à NEOMA ?"
        )
        == "FR"
    )
    assert detect_query_language("Quel est le numéro du directeur Global BBA ?") == "FR"
    assert detect_query_language("What are the tuition fees for Global BBA?") == "EN"
    assert detect_query_language("What is NEOMA's Erasmus+ 2021-2027 strategy?") == "EN"


class _BiasedDenseEmbedder:
    """Simulates dense search preferring generic 'frais' over exact acronym 'Global BBA'."""

    provider = "fake"
    model_name = "fake-4d"
    dimensions = 4

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        if "financement" in low:
            return l2_normalize([0.98, 0.2, 0.0, 0.0])
        if "global bba" in low and "frais" in low:
            return l2_normalize([0.92, 0.35, 0.0, 0.0])
        if "housing" in low or "logement" in low:
            return l2_normalize([0.0, 0.0, 1.0, 0.0])
        return l2_normalize([0.97, 0.22, 0.0, 0.0])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vec(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vec(text)


def test_hybrid_065_035_lifts_exact_acronym_and_preserves_cross_lingual() -> None:
    """0.65 Dense + 0.35 BM25 beats pure dense on Global BBA while keeping cross-lingual hits."""
    chunks = [
        {
            "chunk_id": "fin_p0_c0",
            "parent_id": "fin_p0",
            "doc_url": "https://neoma-bs.fr/etudiants/accompagnement/financement-des-etudes",
            "slice_id": "students",
            "source_type": "official_site",
            "doc_type": "student_support",
            "lang": "fr",
            "title": "Financement",
            "section": "Bourses",
            "campus": [],
            "program": None,
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h1",
            "breadcrumb": "[Financement]",
            "text": "Financement des études : frais de scolarité, bourses CROUS et prêts.",
            "token_count": 12,
        },
        {
            "chunk_id": "bba_p0_c0",
            "parent_id": "bba_p0",
            "doc_url": "https://neoma-bs.fr/formations/global-bba",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "fr",
            "title": "Global BBA",
            "section": "Coût",
            "campus": ["Reims", "Rouen", "Paris"],
            "program": "Global BBA",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h2",
            "breadcrumb": "[Global BBA]",
            "text": "Global BBA frais de scolarité : 14 000 EUR par an à Reims, Rouen et Paris.",
            "token_count": 15,
        },
        {
            "chunk_id": "caf_p0_c0",
            "parent_id": "caf_p0",
            "doc_url": "https://neoma-bs.com/welcome-to-neoma/step-7-5-housing-allowance",
            "slice_id": "welcome_onboarding",
            "source_type": "official_site",
            "doc_type": "onboarding_page",
            "lang": "en",
            "title": "Housing allowance",
            "section": "CAF",
            "campus": [],
            "program": None,
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h3",
            "breadcrumb": "[Housing allowance]",
            "text": "Apply online for French housing allowance within your first month.",
            "token_count": 11,
        },
    ]

    client = QdrantClient(":memory:")
    embedder = _BiasedDenseEmbedder()
    index_chunks(chunks, embedder, client, "neoma_hybrid_test", verbose=False)
    bm25 = BM25Index(chunks)
    parents = ParentStore({"bba_p0": "FULL PARENT: Global BBA tuition is 14,000 EUR."})
    hybrid = HybridRetriever(
        client=client,
        embedder=embedder,
        bm25_index=bm25,
        parent_store=parents,
        collection_name="neoma_hybrid_test",
        dense_weight=0.65,
        bm25_weight=0.35,
    )

    # Exact acronym query: BM25 pushes Global BBA ahead of generic Financement.
    bba_hits = hybrid.retrieve("Quels sont les frais de scolarité du Global BBA ?", top_k=2)
    assert bba_hits[0].url == "https://neoma-bs.fr/formations/global-bba"
    assert "FULL PARENT: Global BBA" in bba_hits[0].context_text

    # Cross-lingual FR -> EN-only query (zero keyword overlap): Dense branch still hits #1.
    xling_hits = hybrid.retrieve("Comment demander l'aide au logement en France ?", top_k=2)
    assert xling_hits[0].url == "https://neoma-bs.com/welcome-to-neoma/step-7-5-housing-allowance"


def test_all_in_qdrant_sparse_bm25_and_parent_store_hybrid() -> None:
    """HybridRetriever using QdrantBM25Searcher + QdrantParentStore works with zero local JSONL."""
    chunks = [
        {
            "chunk_id": "fin_p0_c0",
            "parent_id": "fin_p0",
            "doc_url": "https://neoma-bs.fr/etudiants/accompagnement/financement-des-etudes",
            "slice_id": "students",
            "source_type": "official_site",
            "doc_type": "student_support",
            "lang": "fr",
            "title": "Financement",
            "section": "Bourses",
            "campus": [],
            "program": None,
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h1",
            "breadcrumb": "[Financement]",
            "text": "Financement des études : frais de scolarité, bourses CROUS et prêts.",
            "token_count": 12,
        },
        {
            "chunk_id": "bba_p0_c0",
            "parent_id": "bba_p0",
            "doc_url": "https://neoma-bs.fr/formations/global-bba",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "fr",
            "title": "Global BBA",
            "section": "Coût",
            "campus": ["Reims", "Rouen", "Paris"],
            "program": "Global BBA",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h2",
            "breadcrumb": "[Global BBA]",
            "text": "Global BBA frais de scolarité : 14 500 EUR par an à Reims, Rouen et Paris.",
            "token_count": 15,
        },
    ]
    parents = [
        {
            "parent_id": "fin_p0",
            "doc_url": "https://neoma-bs.fr/etudiants/accompagnement/financement-des-etudes",
            "content_hash": "ph1",
            "text": "FULL PARENT: Financement des études et bourses CROUS.",
        },
        {
            "parent_id": "bba_p0",
            "doc_url": "https://neoma-bs.fr/formations/global-bba",
            "content_hash": "ph2",
            "text": "FULL PARENT: Global BBA frais de scolarité 14 500 EUR par an.",
        },
    ]

    client = QdrantClient(":memory:")
    embedder = _BiasedDenseEmbedder()
    sync_corpus_to_qdrant(
        parents=parents,
        chunks=chunks,
        embedder=embedder,
        client=client,
        chunks_collection="neoma_qdrant_hybrid",
        parents_collection="neoma_qdrant_parents",
        verbose=False,
    )

    hybrid = HybridRetriever(
        client=client,
        embedder=embedder,
        bm25_index=QdrantBM25Searcher(client=client, collection_name="neoma_qdrant_hybrid"),
        parent_store=QdrantParentStore(client=client, collection_name="neoma_qdrant_parents"),
        collection_name="neoma_qdrant_hybrid",
        dense_weight=0.65,
        bm25_weight=0.35,
    )
    hits = hybrid.retrieve("Quels sont les frais de scolarité du Global BBA ?", top_k=2)
    assert hits[0].url == "https://neoma-bs.fr/formations/global-bba"
    assert "FULL PARENT: Global BBA" in hits[0].context_text
