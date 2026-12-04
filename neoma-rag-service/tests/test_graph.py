"""tests/test_graph.py - Offline unit tests for Step 19 LangGraph router, CRAG, and expander."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient

from graph.workflow import build_rag_graph, format_graph_result
from models.chat import ChatProviderError, ChatResponse
from retrieval.base import RetrievalTrace, RetrievedChunk
from retrieval.cache import SemanticQueryCache
from retrieval.dense import format_context


def _make_chunk(
    chunk_id: str,
    *,
    score: float,
    text: str,
    url: str = "https://neoma-bs.com/programmes/global-bba/",
    lang: str = "EN",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        parent_id=f"parent-{chunk_id}",
        url=url,
        score=score,
        lang=lang,
        title="NEOMA Global BBA",
        section="Tuition Fees",
        campus=["Reims", "Rouen", "Paris"],
        program="Global BBA",
        academic_year="2025-2026",
        child_text=text,
        parent_text=text,
    )


class FakeEmbedder:
    """Deterministic unit-vector embedder keyed by keyword buckets."""

    dimensions = 4

    def __init__(self) -> None:
        self.query_calls = 0
        self.batch_calls: list[list[str]] = []

    def _vec(self, text: str) -> list[float]:
        low = text.lower()
        if "bba" in low or "tuition" in low or "frais" in low:
            return [1.0, 0.0, 0.0, 0.0]
        if "weather" in low:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return self._vec(text)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.batch_calls.append(list(texts))
        return [self._vec(t) for t in texts]


class FakeHybrid:
    """Stub hybrid sub-retriever used during Pass 2 multi-query expansion."""

    def __init__(self, pass2_chunks: list[RetrievedChunk]) -> None:
        self.pass2_chunks = pass2_chunks
        self.calls: list[str] = []

    def retrieve_from_vector(
        self,
        query: str,
        query_vector: list[float],
        *,
        embed_ms: float = 0.0,
        top_k: int = 5,
    ) -> RetrievalTrace:
        self.calls.append(query)
        chunks = self.pass2_chunks[:top_k]
        formatted, urls = format_context(chunks)
        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=len(query_vector),
            raw_children_count=len(chunks),
            unique_parents_count=len(chunks),
            embed_ms=embed_ms,
            search_ms=1.0,
            expand_ms=0.5,
            results=chunks,
            formatted_context=formatted,
            unique_urls=urls,
        )


class FakeReranker:
    """Sort candidates by descending score so tests control final ranking deterministically."""

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        *,
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        ordered = sorted(candidates, key=lambda c: c.score, reverse=True)
        return ordered[:top_k]


class FakeRetriever:
    """Offline stand-in for AdvancedRetriever matching the interface used by GraphNodes."""

    def __init__(
        self,
        pass1_chunks: list[RetrievedChunk],
        pass2_chunks: list[RetrievedChunk] | None = None,
    ) -> None:
        self.embedder = FakeEmbedder()
        self.hybrid = FakeHybrid(pass2_chunks or [])
        self.reranker = FakeReranker()
        self.rerank_candidates = 15
        self.pass1_chunks = pass1_chunks
        self.pass1_calls = 0

    def embed_query(self, query: str) -> list[float]:
        return self.embedder.embed_query(query)

    def retrieve_from_vector(
        self,
        query: str,
        query_vector: list[float],
        *,
        embed_ms: float = 0.0,
        top_k: int = 5,
    ) -> RetrievalTrace:
        self.pass1_calls += 1
        chunks = self.pass1_chunks[:top_k]
        formatted, urls = format_context(chunks)
        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=len(query_vector),
            raw_children_count=len(chunks),
            unique_parents_count=len(chunks),
            embed_ms=embed_ms,
            search_ms=2.0,
            expand_ms=0.5,
            results=chunks,
            formatted_context=formatted,
            unique_urls=urls,
        )


@dataclass
class FakeChat:
    """Scripted chat model returning queued responses (or raising queued errors)."""

    responses: list[str | Exception]
    provider: str = "fake-provider"
    model: str = "fake-model"
    calls: list[tuple[str, str]] = field(default_factory=list)

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        self.calls.append((system_prompt, user_prompt))
        item = self.responses.pop(0) if self.responses else "{}"
        if isinstance(item, Exception):
            raise item
        return ChatResponse(
            text=item,
            provider=self.provider,
            model=self.model,
            prompt_tokens=40,
            completion_tokens=15,
            latency_ms=5.0,
            attempts=[f"{self.provider}/{self.model} OK"],
        )


def _memory_cache() -> SemanticQueryCache:
    return SemanticQueryCache(
        client=QdrantClient(":memory:"),
        dimensions=4,
        collection_name="test_graph_cache",
        threshold=0.94,
    )


def test_small_talk_short_circuits_without_retrieval_or_llm() -> None:
    retriever = FakeRetriever(pass1_chunks=[])
    chat = FakeChat(responses=[])
    router = FakeChat(responses=[])
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=_memory_cache(),
    )

    out = graph.invoke({"question": "Bonjour !", "top_k": 5, "use_cache": True})
    print("\n" + format_graph_result("Bonjour !", out))
    assert out["route_trace"] == ["check_cache", "classify_intent", "small_talk"]
    assert out["intent"] == "small_talk"
    assert out["lang"] == "FR"
    assert out["sources"] == []
    assert out["prompt_tokens"] == 0
    assert retriever.pass1_calls == 0
    assert retriever.embedder.query_calls == 0
    assert len(router.calls) == 0
    assert len(chat.calls) == 0


def test_out_of_scope_refuses_politely_without_retrieval() -> None:
    retriever = FakeRetriever(pass1_chunks=[])
    chat = FakeChat(responses=[])
    router = FakeChat(responses=['{"intent": "out_of_scope"}'])
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=_memory_cache(),
    )

    out = graph.invoke(
        {"question": "What is the weather forecast in Reims?", "top_k": 5, "use_cache": True}
    )
    print("\n" + format_graph_result("What is the weather forecast in Reims?", out))
    assert out["route_trace"] == ["check_cache", "classify_intent", "refuse"]
    assert out["intent"] == "out_of_scope"
    assert out["sources"] == []
    assert "out-of-scope" in out["answer"].lower()
    assert retriever.pass1_calls == 0
    assert len(chat.calls) == 0


def test_neoma_question_generates_cited_answer_and_hits_cache_on_repeat() -> None:
    bba_chunk = _make_chunk(
        "bba1",
        score=0.86,
        text="Global BBA tuition fees are €11,500 per year [Source 1].",
    )
    retriever = FakeRetriever(pass1_chunks=[bba_chunk])
    chat = FakeChat(responses=["Global BBA tuition fees are €11,500 per year [Source 1]."])
    router = FakeChat(responses=['{"intent": "neoma_question"}'])
    cache = _memory_cache()
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=cache,
    )

    first = graph.invoke(
        {"question": "What are the Global BBA tuition fees?", "top_k": 5, "use_cache": True}
    )
    print("\n" + format_graph_result("What are the Global BBA tuition fees?", first))
    assert first["route_trace"] == [
        "check_cache",
        "classify_intent",
        "retrieve",
        "grade_relevance",
        "generate",
    ]
    assert first["cache_hit"] is False
    assert first["relevant"] is True
    assert first["sources"] == ["https://neoma-bs.com/programmes/global-bba/"]
    # High score (>= 0.72) passed Tier 1 score gate without invoking LLM grader (only intent call).
    assert len(router.calls) == 1
    assert len(chat.calls) == 1

    # Paraphrased repeat hits strict semantic cache and short-circuits before router & retrieval.
    second = graph.invoke(
        {"question": "How much is the Global BBA tuition fee?", "top_k": 5, "use_cache": True}
    )
    print("\n" + format_graph_result("How much is the Global BBA tuition fee?", second))
    assert second["route_trace"] == ["check_cache"]
    assert second["cache_hit"] is True
    assert second["answer"] == first["answer"]
    assert second["sources"] == first["sources"]
    assert second["prompt_tokens"] == 0
    assert len(router.calls) == 1
    assert len(chat.calls) == 1


def test_crag_loop_expands_query_and_recovers_on_pass2() -> None:
    weak_chunk = _make_chunk("weak1", score=0.41, text="General overview of student clubs.")
    strong_chunk = _make_chunk(
        "crous1",
        score=0.88,
        text="Students can apply for CROUS DSE scholarships via messervices.etudiant.gouv.fr.",
        url="https://neoma-bs.fr/financement-bourses/",
    )
    retriever = FakeRetriever(pass1_chunks=[weak_chunk], pass2_chunks=[strong_chunk])
    chat = FakeChat(responses=["You can apply for a CROUS scholarship via DSE [Source 1]."])
    router = FakeChat(
        responses=[
            '{"intent": "neoma_question"}',
            '{"relevant": false, "reason": "No scholarship details in Pass 1 excerpts"}',
            '{"queries": ["NEOMA CROUS scholarship", "NEOMA financial aid", '
            '"bourse CROUS NEOMA", "financement bourse DSE NEOMA"]}',
        ]
    )
    cache = _memory_cache()
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=cache,
        max_retries=1,
    )

    out = graph.invoke(
        {"question": "How do I get help paying for NEOMA studies?", "top_k": 5, "use_cache": True}
    )
    print("\n" + format_graph_result("How do I get help paying for NEOMA studies?", out))
    assert out["route_trace"] == [
        "check_cache",
        "classify_intent",
        "retrieve",
        "grade_relevance",
        "expand_query",
        "retrieve",
        "grade_relevance",
        "generate",
    ]
    assert out["retry_count"] == 1
    assert len(out["expanded_queries"]) == 4
    assert len(retriever.embedder.batch_calls) == 1
    assert len(retriever.embedder.batch_calls[0]) == 4
    assert out["sources"] == [
        "https://neoma-bs.fr/financement-bourses/",
        "https://neoma-bs.com/programmes/global-bba/",
    ]
    assert len(chat.calls) == 1


def test_unanswerable_question_exhausts_retry_and_refuses_with_zero_sources() -> None:
    stale_chunk = _make_chunk(
        "fees2025",
        score=0.79,
        text="NEOMA MiM tuition fees for 2025-2026 are published on the programme page.",
    )
    retriever = FakeRetriever(pass1_chunks=[stale_chunk], pass2_chunks=[stale_chunk])
    chat = FakeChat(responses=[])
    router = FakeChat(
        responses=[
            '{"intent": "neoma_question"}',
            '{"relevant": false, "reason": "Excerpts only cover 2025-2026, not 2029-2030"}',
            '{"queries": ["NEOMA MiM tuition 2029", "NEOMA PGE fees 2029", '
            '"frais scolarite PGE NEOMA 2029", "tarif MiM NEOMA 2029"]}',
            '{"relevant": false, "reason": "Still no 2029-2030 tuition numbers"}',
        ]
    )
    cache = _memory_cache()
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=cache,
        max_retries=1,
    )

    out = graph.invoke(
        {
            "question": "What are NEOMA MiM tuition fees for 2029-2030?",
            "top_k": 5,
            "use_cache": True,
        }
    )
    print("\n" + format_graph_result("What are NEOMA MiM tuition fees for 2029-2030?", out))
    assert out["route_trace"] == [
        "check_cache",
        "classify_intent",
        "retrieve",
        "grade_relevance",
        "expand_query",
        "retrieve",
        "grade_relevance",
        "refuse",
    ]
    assert out["relevant"] is False
    assert out["sources"] == []
    assert "do not have that information" in out["answer"].lower()
    assert len(chat.calls) == 0


def test_generate_refusal_strips_sources_and_skips_cache() -> None:
    chunk = _make_chunk("c1", score=0.80, text="NEOMA campuses are in Reims, Rouen, and Paris.")
    retriever = FakeRetriever(pass1_chunks=[chunk])
    chat = FakeChat(responses=["I do not have that information in official NEOMA sources."])
    # Simulate router outage during intent & grading -> fails open safely to generate().
    router = FakeChat(
        responses=[
            ChatProviderError("openrouter", "free", "HTTP 429", status=429),
            ChatProviderError("openrouter", "free", "HTTP 429", status=429),
        ]
    )
    cache = _memory_cache()
    graph = build_rag_graph(
        retriever=retriever,  # type: ignore[arg-type]
        chat_model=chat,  # type: ignore[arg-type]
        router_model=router,  # type: ignore[arg-type]
        cache=cache,
    )

    out: dict[str, Any] = graph.invoke(
        {"question": "Does NEOMA have a campus in Lyon?", "top_k": 5, "use_cache": True}
    )
    print("\n" + format_graph_result("Does NEOMA have a campus in Lyon?", out))
    assert out["sources"] == []
    assert "do not have that information" in out["answer"].lower()
    # Refusals must never pollute the semantic cache.
    assert cache.client.count(cache.collection_name).count == 0
