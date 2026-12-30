"""tests/test_advanced.py - Offline tests for Step 16 Reranker & Step 17 Metadata Filters."""

from __future__ import annotations

import httpx
from qdrant_client import QdrantClient

from ingestion.indexer import index_chunks
from models.embeddings import l2_normalize
from retrieval.advanced import AdvancedRetriever
from retrieval.base import RetrievedChunk
from retrieval.bm25 import BM25Index
from retrieval.dense import ParentStore
from retrieval.filters import build_qdrant_filter, extract_query_filters
from retrieval.reranker import CloudflareReranker, CohereReranker, FallbackReranker


def test_extract_query_filters_and_qdrant_filter_construction() -> None:
    """Filter extractor infers FR/EN lang, single campus, academic year, and program hints."""
    f1 = extract_query_filters(
        "What tuition fee exemption does CROUS Level 4 get in PGE for 2026/2027 at Reims?"
    )
    assert f1.lang == "en"
    assert f1.campus == "Reims"
    assert f1.academic_year == "2026-27"
    assert f1.program_hint == "master-management"

    f2 = extract_query_filters(
        "Quel est le classement Eduniversal 2026 du programme TEMA à Paris et Rouen ?"
    )
    assert f2.lang == "fr"
    assert f2.campus is None  # Multi-campus mention should not pin a single campus
    assert f2.program_hint == "tema"

    qf = build_qdrant_filter(lang=f1.lang, campus=f1.campus, academic_year=f1.academic_year)
    assert qf is not None
    assert len(qf.must or []) == 3


def test_cloudflare_reranker_reorders_candidates_by_cross_encoder_score() -> None:
    """CloudflareReranker parses response scores and promotes the true match to rank #1."""
    transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200,
            json={
                "success": True,
                "result": {"response": [{"id": 1, "score": 0.991}, {"id": 0, "score": 0.04}]},
            },
        )
    )
    reranker = CloudflareReranker(
        account_id="acc",
        api_token="tok",
        model_name="@cf/baai/bge-reranker-base",
        base_url="https://mock.cf.test/v4",
        transport=transport,
    )
    candidates = [
        RetrievedChunk(
            "c0", "p0", "https://neoma-bs.com/other", 0.7, "en", "", "", [], None, None, "noise"
        ),
        RetrievedChunk(
            "c1",
            "p1",
            "https://neoma-bs.com/bba",
            0.65,
            "en",
            "",
            "",
            [],
            None,
            None,
            "Global BBA 14,000 EUR",
        ),
    ]
    out = reranker.rerank("Global BBA fees?", candidates, top_k=2)
    assert out[0].chunk_id == "c1"
    assert out[0].score == 0.991


def test_cohere_reranker_sends_title_and_reorders_by_relevance_score() -> None:
    """CohereReranker sends title+section+child_text to /v2/rerank and sorts descending."""
    captured: dict[str, object] = {}

    def _handler(request: httpx.Request) -> httpx.Response:
        import json

        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.9421},
                    {"index": 0, "relevance_score": 0.1120},
                ]
            },
        )

    reranker = CohereReranker(
        api_key="cohere-test-key",
        model_name="rerank-v4.0-pro",
        base_url="https://mock.cohere.test/v2",
        transport=httpx.MockTransport(_handler),
    )
    candidates = [
        RetrievedChunk(
            "c0",
            "p0",
            "https://neoma-bs.com/other",
            0.70,
            "en",
            "Campus News",
            "Events",
            [],
            None,
            None,
            "Welcome week events.",
        ),
        RetrievedChunk(
            "c1",
            "p1",
            "https://neoma-bs.fr/formations/global-bba",
            0.65,
            "fr",
            "Global BBA",
            "Frais de scolarité",
            [],
            "Global BBA",
            "2026-27",
            "Les frais de scolarité sont de 14 500 € par an.",
        ),
    ]
    out = reranker.rerank("Frais de scolarité Global BBA ?", candidates, top_k=2)
    assert captured["url"] == "https://mock.cohere.test/v2/rerank"
    assert captured["auth"] == "Bearer cohere-test-key"
    docs = captured["body"]["documents"]  # type: ignore[index]
    assert "Global BBA — Frais de scolarité" in docs[1]
    assert out[0].chunk_id == "c1"
    assert out[0].score == 0.9421


def test_fallback_reranker_fails_over_from_cohere_429_to_cloudflare() -> None:
    """When Cohere hits HTTP 429, FallbackReranker silently fails over to Cloudflare."""
    cohere_429 = CohereReranker(
        api_key="k",
        model_name="rerank-v4.0-pro",
        base_url="https://mock.cohere.test/v2",
        max_retries=1,
        transport=httpx.MockTransport(lambda _: httpx.Response(429, text="rate limit exceeded")),
    )
    cf_ok = CloudflareReranker(
        account_id="acc",
        api_token="tok",
        model_name="@cf/baai/bge-reranker-base",
        base_url="https://mock.cf.test/v4",
        transport=httpx.MockTransport(
            lambda _: httpx.Response(
                200,
                json={
                    "success": True,
                    "result": {"response": [{"id": 1, "score": 0.88}, {"id": 0, "score": 0.12}]},
                },
            )
        ),
    )
    chain = FallbackReranker([cohere_429, cf_ok])
    candidates = [
        RetrievedChunk("c0", "p0", "https://neoma.fr/a", 0.7, "en", "", "", [], None, None, "a"),
        RetrievedChunk("c1", "p1", "https://neoma.fr/b", 0.6, "en", "", "", [], None, None, "b"),
    ]
    out = chain.rerank("test query", candidates, top_k=2)
    assert out[0].chunk_id == "c1"
    assert out[0].score == 0.88
    assert chain.last_provider == "cloudflare"


class _TieEmbedder:
    provider = "fake"
    model_name = "fake-4d"
    dimensions = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        if "caf" in low or "housing" in low or "logement" in low:
            return l2_normalize([0.0, 1.0, 0.0, 0.0])
        return l2_normalize([1.0, 0.0, 0.0, 0.0])


class _TieReranker:
    provider = "fake-rerank"
    model_name = "fake"

    def rerank(
        self, query: str, candidates: list[RetrievedChunk], top_k: int = 5
    ) -> list[RetrievedChunk]:
        # Simulate query-aware cross-encoder where EN & FR TEMA twins tie on a TEMA query.
        want = "housing" if "caf" in query.lower() or "logement" in query.lower() else "tema"
        scored = []
        for ch in candidates:
            score = 0.95 if want in ch.url else 0.10
            scored.append(RetrievedChunk(**{**ch.__dict__, "score": score}))
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]


def test_advanced_retriever_fixes_fr_en_twin_while_preserving_cross_lingual() -> None:
    """FR query pins FR TEMA twin to #1, while FR query on EN-only CAF still hits #1."""
    chunks = [
        {
            "chunk_id": "tema_en_c0",
            "parent_id": "tema_en_p0",
            "doc_url": "https://neoma-bs.com/programmes/tema",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "en",
            "title": "TEMA",
            "section": "Ranking",
            "campus": ["Reims", "Rouen", "Paris"],
            "program": "TEMA",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h1",
            "breadcrumb": "[TEMA EN]",
            "text": "TEMA 1st rank Eduniversal 2025 on Reims, Rouen, Paris.",
            "token_count": 10,
        },
        {
            "chunk_id": "tema_fr_c0",
            "parent_id": "tema_fr_p0",
            "doc_url": "https://neoma-bs.fr/formations/tema",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "fr",
            "title": "TEMA",
            "section": "Classement",
            "campus": ["Reims", "Rouen", "Paris"],
            "program": "TEMA",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h2",
            "breadcrumb": "[TEMA FR]",
            "text": "TEMA 1ère place Eduniversal 2026 sur Reims, Rouen, Paris.",
            "token_count": 10,
        },
        {
            "chunk_id": "caf_en_c0",
            "parent_id": "caf_en_p0",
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
            "breadcrumb": "[CAF EN]",
            "text": "Apply online for CAF housing allowance within your first month.",
            "token_count": 11,
        },
    ]

    client = QdrantClient(":memory:")
    embedder = _TieEmbedder()
    index_chunks(chunks, embedder, client, "neoma_adv_test", verbose=False)
    adv = AdvancedRetriever(
        client=client,
        embedder=embedder,
        bm25_index=BM25Index(chunks),
        parent_store=ParentStore({"tema_fr_p0": "FULL FR PARENT: TEMA Eduniversal 2026."}),
        reranker=_TieReranker(),
        collection_name="neoma_adv_test",
    )

    fr_hits = adv.retrieve("Quel est le classement Eduniversal 2026 du programme TEMA ?", top_k=2)
    assert fr_hits[0].url == "https://neoma-bs.fr/formations/tema"
    assert "Eduniversal 2026" in fr_hits[0].context_text

    xling_hits = adv.retrieve("Comment demander l'aide au logement CAF ?", top_k=2)
    assert xling_hits[0].url == "https://neoma-bs.com/welcome-to-neoma/step-7-5-housing-allowance"


def test_advanced_retriever_degrades_to_bm25_plus_reranker_when_embedder_fails() -> None:
    """When embedder raises Cloudflare HTTP 429, retriever falls back cleanly to BM25 + reranker."""
    chunks = [
        {
            "chunk_id": "caf_c0",
            "parent_id": "caf_p0",
            "doc_url": "https://neoma-bs.com/welcome-to-neoma/step-7-5-housing-allowance",
            "slice_id": "welcome_onboarding",
            "source_type": "html",
            "doc_type": "onboarding",
            "lang": "en",
            "title": "Housing allowance",
            "section": "CAF",
            "campus": [],
            "program": None,
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h3",
            "breadcrumb": "[CAF EN]",
            "text": "Apply online for CAF housing allowance within your first month.",
            "token_count": 11,
        },
        {
            "chunk_id": "other_c0",
            "parent_id": "other_p0",
            "doc_url": "https://neoma-bs.com/programmes/tema",
            "slice_id": "programs",
            "source_type": "html",
            "doc_type": "program",
            "lang": "en",
            "title": "TEMA",
            "section": "Overview",
            "campus": ["Paris"],
            "program": "TEMA",
            "academic_year": None,
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h4",
            "breadcrumb": "[TEMA EN]",
            "text": "TEMA combines technology and management in Paris.",
            "token_count": 8,
        },
    ]

    class _QuotaDeadEmbedder:
        provider = "cloudflare"
        model_name = "@cf/baai/bge-m3"
        dimensions = 4

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise RuntimeError("Cloudflare HTTP 429: daily free allocation of 10,000 neurons")

        def embed_query(self, text: str) -> list[float]:
            raise RuntimeError("Cloudflare HTTP 429: daily free allocation of 10,000 neurons")

    client = QdrantClient(":memory:")
    index_chunks(chunks, _TieEmbedder(), client, "neoma_bm25_fb", verbose=False)
    adv = AdvancedRetriever(
        client=client,
        embedder=_QuotaDeadEmbedder(),
        bm25_index=BM25Index(chunks),
        parent_store=ParentStore({"caf_p0": "FULL CAF GUIDE: Apply online on caf.fr."}),
        reranker=_TieReranker(),
        collection_name="neoma_bm25_fb",
    )

    trace = adv.retrieve_with_trace("How do I apply for CAF housing allowance?", top_k=2)
    assert trace.vector_dims == 0
    assert trace.results[0].url == "https://neoma-bs.com/welcome-to-neoma/step-7-5-housing-allowance"
    assert "caf.fr" in trace.results[0].context_text


def test_url_diversity_caps_duplicate_urls_on_multi_program_queries_with_backfill() -> None:
    """Multi-program queries cap at 1 chunk per URL; single-program queries allow up to 2."""
    from retrieval.advanced import _apply_url_diversity, _infer_url_cap

    assert _infer_url_cap("What are the fees for each program in bullet points?") == 1
    assert _infer_url_cap("Compare MSc Business Analytics and MSc Marketing tuition") == 1
    assert _infer_url_cap("What are the tuition fees for Master in Management?") == 2

    def _c(cid: str, pid: str, slug: str, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            cid, pid, f"https://neoma-bs.com/programmes/{slug}", score, "en", "", "", [], None,
            None, slug,
        )

    chunks = [
        _c("c1", "p1", "ba", 0.90),
        _c("c2", "p2", "ba", 0.85),
        _c("c3", "p3", "fin", 0.80),
        _c("c4", "p4", "mkt", 0.75),
    ]
    diverse = _apply_url_diversity(chunks, top_k=3, max_per_url=1)
    assert [c.url for c in diverse] == [
        "https://neoma-bs.com/programmes/ba",
        "https://neoma-bs.com/programmes/fin",
        "https://neoma-bs.com/programmes/mkt",
    ]
    # Backfills overflow when fewer than top_k distinct URLs exist.
    backfilled = _apply_url_diversity(chunks, top_k=4, max_per_url=1)
    assert len(backfilled) == 4
    assert backfilled[3].chunk_id == "c2"
