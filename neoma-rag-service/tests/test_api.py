"""tests/test_api.py - Step 21 offline tests for FastAPI /health, /chat (SSE + JSON), /metrics."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest

from api.dependencies import LangGraphRAGService, get_rag_service, get_usage_log_path
from api.main import create_app
from graph.workflow import build_rag_graph
from models.chat import ChatResponse as LLMResponse
from models.observability import RequestTraceLogger
from retrieval.base import RetrievalTrace, RetrievedChunk
from retrieval.dense import format_context


@dataclass
class _StubChat:
    responses: list[str]
    provider: str = "stub-llm"
    model: str = "stub-v1"
    calls: list[tuple[str, str]] = field(default_factory=list)

    def generate(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        self.calls.append((system_prompt, user_prompt))
        text = self.responses.pop(0) if self.responses else "OK"
        return LLMResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=150,
            completion_tokens=30,
            latency_ms=12.0,
            attempts=["stub OK"],
        )


class _StubEmbedder:
    dimensions = 4

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self.embedder = _StubEmbedder()
        self.chunks = chunks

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
        formatted, urls = format_context(self.chunks[:top_k])
        return RetrievalTrace(
            query=query,
            top_k=top_k,
            vector_dims=4,
            raw_children_count=len(self.chunks),
            unique_parents_count=len(self.chunks),
            embed_ms=embed_ms,
            search_ms=2.0,
            expand_ms=0.5,
            results=self.chunks[:top_k],
            formatted_context=formatted,
            unique_urls=urls,
        )


def _build_offline_service(tmp_path: Path) -> LangGraphRAGService:
    chunk = RetrievedChunk(
        chunk_id="c1",
        parent_id="p1",
        url="https://neoma-bs.fr/formations/global-bba",
        score=0.92,
        lang="fr",
        title="Global BBA",
        section="Coût",
        campus=["Reims", "Rouen", "Paris"],
        program="Global BBA",
        academic_year="2025-2026",
        child_text="Frais: 14 500 € par an.",
        parent_text="Les frais de scolarité du Global BBA sont de 14 500 € par an.",
    )

    def _factory():
        return build_rag_graph(
            retriever=_StubRetriever([chunk]),  # type: ignore[arg-type]
            chat_model=_StubChat(
                responses=[
                    "Les frais de scolarité du Global BBA sont de 14 500 € par an.",
                    "Les frais de scolarité du Global BBA sont de 14 500 € par an.",
                ]
            ),  # type: ignore[arg-type]
            router_model=_StubChat(
                responses=['{"intent": "neoma_question"}', '{"intent": "neoma_question"}']
            ),  # type: ignore[arg-type]
            cache=None,
        )

    return LangGraphRAGService(
        graph_factory=_factory,
        trace_logger=RequestTraceLogger(tmp_path / "traces.jsonl"),
    )


def _parse_sse(raw: str) -> list[tuple[str, dict]]:
    events: list[tuple[str, dict]] = []
    for block in raw.strip().split("\n\n"):
        event_name = ""
        data_line = ""
        for line in block.splitlines():
            if line.startswith("event: "):
                event_name = line[len("event: ") :].strip()
            elif line.startswith("data: "):
                data_line = line[len("data: ") :].strip()
        if event_name and data_line:
            events.append((event_name, json.loads(data_line)))
    return events


@pytest.mark.asyncio
async def test_health_endpoint_returns_status_and_langsmith_flags(tmp_path: Path) -> None:
    app = create_app()
    svc = _build_offline_service(tmp_path)
    app.dependency_overrides[get_rag_service] = lambda: svc

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["service"] == "neoma-rag-service"
    assert "enabled" in body["langsmith"]


@pytest.mark.asyncio
async def test_root_serves_test_playground_html() -> None:
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "NEOMA RAG Playground" in resp.text
    assert "faq-toggle" in resp.text


@pytest.mark.asyncio
async def test_chat_json_mode_returns_cited_response_and_logs_trace(tmp_path: Path) -> None:
    app = create_app()
    svc = _build_offline_service(tmp_path)
    app.dependency_overrides[get_rag_service] = lambda: svc

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/chat",
            json={"question": "Quels sont les frais du Global BBA ?", "stream": False},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["intent"] == "neoma_question"
    assert data["lang"] == "FR"
    assert "14 500 €" in data["answer"]
    assert data["sources"] == ["https://neoma-bs.fr/formations/global-bba"]
    assert data["route_trace"] == [
        "check_cache",
        "classify_intent",
        "retrieve",
        "grade_relevance",
        "generate",
    ]
    assert data["trace_id"]
    assert (tmp_path / "traces.jsonl").exists()


@pytest.mark.asyncio
async def test_chat_sse_streaming_emits_stages_tokens_and_done(tmp_path: Path) -> None:
    app = create_app()
    svc = _build_offline_service(tmp_path)
    app.dependency_overrides[get_rag_service] = lambda: svc

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/chat",
            json={"question": "Quels sont les frais du Global BBA ?", "stream": True},
        )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse(resp.text)
    stage_nodes = [d["node"] for name, d in events if name == "stage"]
    token_deltas = [d["delta"] for name, d in events if name == "token"]
    done_payloads = [d for name, d in events if name == "done"]

    assert stage_nodes == [
        "check_cache",
        "classify_intent",
        "retrieve",
        "grade_relevance",
        "generate",
    ]
    assert len(token_deltas) > 3
    assert "".join(token_deltas).strip() == done_payloads[0]["answer"]
    assert done_payloads[0]["sources"] == ["https://neoma-bs.fr/formations/global-bba"]


@pytest.mark.asyncio
async def test_chat_rejects_empty_question_with_422(tmp_path: Path) -> None:
    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: _build_offline_service(tmp_path)

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post("/chat", json={"question": "", "stream": False})
    assert resp.status_code == 422


@pytest.mark.asyncio
async def test_metrics_daily_returns_aggregated_tokens(tmp_path: Path) -> None:
    app = create_app()
    usage_file = tmp_path / "token_usage.jsonl"
    ts = datetime(2026, 12, 2, 18, 0, tzinfo=UTC).timestamp()
    usage_file.write_text(
        json.dumps(
            {
                "ts": ts,
                "provider": "gemini",
                "model": "gemini-flash-lite-latest",
                "prompt_tokens": 2200,
                "completion_tokens": 130,
                "latency_ms": 1150.0,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    app.dependency_overrides[get_usage_log_path] = lambda: usage_file

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.get("/metrics/daily")
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["days"]) == 1
    assert body["days"][0]["date"] == "2026-12-02"
    assert body["days"][0]["total_tokens"] == 2330
    assert body["days"][0]["by_model"][0]["provider"] == "gemini"


@pytest.mark.asyncio
async def test_chat_sse_streams_live_tokens_during_generate_node(tmp_path: Path) -> None:
    """When chat_model supports stream_generate, token SSE frames arrive BEFORE generate ends."""

    class _StreamingStubChat(_StubChat):
        def stream_generate(self, system_prompt: str, user_prompt: str, on_token=None):
            self.calls.append((system_prompt, user_prompt))
            chunks = ["Les frais ", "du Global BBA ", "sont de 14 500 €."]
            for piece in chunks:
                if on_token is not None:
                    on_token(piece)
            return LLMResponse(
                text="".join(chunks),
                provider=self.provider,
                model=self.model,
                prompt_tokens=150,
                completion_tokens=20,
                latency_ms=10.0,
                attempts=["streaming-stub OK"],
            )

    chunk = RetrievedChunk(
        chunk_id="c1",
        parent_id="p1",
        url="https://neoma-bs.fr/formations/global-bba",
        score=0.92,
        lang="fr",
        title="Global BBA",
        section="Coût",
        campus=["Reims"],
        program="Global BBA",
        academic_year="2025-2026",
        child_text="Frais: 14 500 € par an.",
        parent_text="Les frais de scolarité du Global BBA sont de 14 500 € par an.",
    )

    svc = LangGraphRAGService(
        graph_factory=lambda: build_rag_graph(
            retriever=_StubRetriever([chunk]),  # type: ignore[arg-type]
            chat_model=_StreamingStubChat(responses=[]),  # type: ignore[arg-type]
            router_model=_StubChat(responses=['{"intent": "neoma_question"}']),  # type: ignore[arg-type]
            cache=None,
        ),
        trace_logger=RequestTraceLogger(tmp_path / "traces.jsonl"),
    )

    app = create_app()
    app.dependency_overrides[get_rag_service] = lambda: svc
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        resp = await client.post(
            "/chat",
            json={"question": "Quels sont les frais du Global BBA ?", "stream": True},
        )
    assert resp.status_code == 200
    events = _parse_sse(resp.text)
    first_token_idx = next(i for i, (name, _) in enumerate(events) if name == "token")
    generate_stage_idx = next(
        i for i, (name, d) in enumerate(events) if name == "stage" and d["node"] == "generate"
    )
    assert first_token_idx < generate_stage_idx

    token_deltas = [d["delta"] for name, d in events if name == "token"]
    assert token_deltas == ["Les frais ", "du Global BBA ", "sont de 14 500 €."]
    done = next(d for name, d in events if name == "done")
    assert done["answer"] == "Les frais du Global BBA sont de 14 500 €."
