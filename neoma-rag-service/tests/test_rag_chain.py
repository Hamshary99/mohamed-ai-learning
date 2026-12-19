"""tests/test_rag_chain.py - Offline unit tests for Step 11 RAG chain & Step 12 chat fallbacks."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient

from ingestion.indexer import index_chunks
from models.chat import (
    ChatProviderError,
    ChatResponse,
    FallbackChat,
    GeminiChat,
    OpenAICompatibleChat,
    TokenUsageLogger,
    create_chat_with_fallbacks,
)
from models.embeddings import l2_normalize
from retrieval.cache import SemanticQueryCache
from retrieval.dense import DenseRetriever, ParentStore
from retrieval.rag_chain import RAGChain


def test_gemini_chat_parses_answer_and_skips_thought_parts() -> None:
    """GeminiChat sends API key in header, skips thought parts, and extracts token counts."""
    seen_headers: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_headers.update(dict(request.headers))
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"text": "internal thought", "thought": True},
                                {"text": "Tuition is 36,000 EUR."},
                            ]
                        }
                    }
                ],
                "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 15},
            },
        )

    client = GeminiChat(
        api_key="test-key",
        model="gemini-test",
        base_url="https://mock.gemini.test/v1beta",
        transport=httpx.MockTransport(handler),
    )
    resp = client.generate("System rules", "What are MiM tuition fees?")
    assert resp.text == "Tuition is 36,000 EUR."
    assert resp.prompt_tokens == 120
    assert resp.completion_tokens == 15
    assert seen_headers.get("x-goog-api-key") == "test-key"


def test_fallback_chat_recovers_on_429_and_logs_tokens(tmp_path: Path) -> None:
    """When Primary returns HTTP 429, FallbackChat transparently uses Fallback & writes JSONL."""
    fail_transport = httpx.MockTransport(lambda _: httpx.Response(429, text="rate limited"))
    ok_transport = httpx.MockTransport(
        lambda _: httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Answered via Cloudflare fallback."}}],
                "usage": {"prompt_tokens": 90, "completion_tokens": 12},
            },
        )
    )

    primary = GeminiChat(
        api_key="k1",
        model="gemini-test",
        base_url="https://mock.gemini.test/v1beta",
        transport=fail_transport,
    )
    fallback = OpenAICompatibleChat(
        provider="cloudflare",
        api_key="k2",
        model="@cf/mistralai/mistral-small-3.1-24b-instruct",
        base_url="https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
        transport=ok_transport,
    )
    log_file = tmp_path / "token_usage.jsonl"
    chat = FallbackChat(
        [("PRIMARY_CHAT", primary), ("FALLBACK_CHAT", fallback)],
        usage_logger=TokenUsageLogger(log_file),
    )

    resp = chat.generate("sys", "user")
    assert resp.provider == "cloudflare"
    assert resp.text == "Answered via Cloudflare fallback."
    assert resp.total_tokens == 102
    assert any("FAILED (HTTP 429)" in step for step in resp.attempts)
    assert any("FALLBACK_CHAT:cloudflare" in step and "OK" in step for step in resp.attempts)

    logged = json.loads(log_file.read_text(encoding="utf-8").strip())
    assert logged["role"] == "FALLBACK_CHAT"
    assert logged["prompt_tokens"] == 90


def test_create_chat_with_fallbacks_skips_disabled_primary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Disabling PRIMARY_CHAT_API_KEY still constructs a working Fallback chain."""
    monkeypatch.setenv("PRIMARY_CHAT_PROVIDER", "gemini")
    monkeypatch.setenv("PRIMARY_CHAT_MODEL", "gemini-flash-lite-latest")
    monkeypatch.setenv("PRIMARY_CHAT_API_KEY", "")
    monkeypatch.setenv("FALLBACK_CHAT_PROVIDER", "cloudflare")
    monkeypatch.setenv("FALLBACK_CHAT_MODEL", "@cf/mistralai/mistral-small-3.1-24b-instruct")
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "acc-123")
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "tok-123")
    monkeypatch.setenv("CLOUDFLARE_API_BASE_URL", "https://mock.cf.test/v4")
    monkeypatch.setenv("FAST_ROUTER_API_KEY", "")
    monkeypatch.setenv("TOKEN_LOG_PATH", "")

    chat = create_chat_with_fallbacks()
    assert len(chat.models) == 1
    assert chat.models[0][0] == "FALLBACK_CHAT"
    assert chat.provider == "cloudflare"


def test_fallback_chat_raises_if_all_providers_fail() -> None:
    """If every configured chat model fails, FallbackChat raises ChatProviderError with history."""
    fail_transport = httpx.MockTransport(lambda _: httpx.Response(503, text="overloaded"))
    primary = GeminiChat(
        api_key="k1",
        model="gemini-test",
        base_url="https://mock.gemini.test/v1beta",
        transport=fail_transport,
    )
    chat = FallbackChat([("PRIMARY_CHAT", primary)])
    with pytest.raises(ChatProviderError, match="HTTP 503"):
        chat.generate("sys", "user")


class _StubEmbedder:
    provider = "stub"
    model_name = "stub-4d"
    dimensions = 4

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        return l2_normalize([1.0 if "tuition" in low or "fee" in low else 0.1, 0.2, 0.1, 0.1])


class _CountingChat:
    provider = "stub-chat"
    model = "stub-1"

    def __init__(self) -> None:
        self.calls = 0
        self.last_user_prompt = ""

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        self.calls += 1
        self.last_user_prompt = user_prompt
        return ChatResponse(
            text="MiM tuition is 36,000 EUR. Sources: https://neoma-bs.com/programmes/master-management",
            provider=self.provider,
            model=self.model,
            prompt_tokens=80,
            completion_tokens=20,
            latency_ms=12.0,
            attempts=["PRIMARY_CHAT:stub-chat/stub-1 OK"],
        )


def test_rag_chain_retrieves_parents_cites_urls_and_hits_strict_cache(tmp_path: Path) -> None:
    """First call runs retrieval + LLM and caches; second paraphrase hits cache (0 LLM calls)."""
    client = QdrantClient(":memory:")
    embedder = _StubEmbedder()
    chunks = [
        {
            "chunk_id": "mim_p0_c0",
            "parent_id": "mim_p0",
            "doc_url": "https://neoma-bs.com/programmes/master-management",
            "slice_id": "programs",
            "source_type": "official_site",
            "doc_type": "program_page",
            "lang": "en",
            "title": "Master in Management",
            "section": "Tuition",
            "campus": ["Reims", "Rouen"],
            "program": "Master in Management",
            "academic_year": "2027-28",
            "scraped_at": "2026-11-28T12:00:00+00:00",
            "content_hash": "h1",
            "breadcrumb": "[MiM | EN | Tuition]",
            "text": "Short child tuition snippet.",
            "token_count": 5,
        }
    ]
    index_chunks(chunks, embedder, client, "neoma_rag_test", verbose=False)
    parents = ParentStore({"mim_p0": "FULL PARENT: Master in Management tuition is 36,000 EUR."})
    retriever = DenseRetriever(client, embedder, parents, collection_name="neoma_rag_test")
    cache = SemanticQueryCache(client, collection_name="cache_test", dimensions=4, threshold=0.94)
    chat = _CountingChat()
    chain = RAGChain(retriever=retriever, chat_model=chat, cache=cache, corpus_version="v1")

    first = chain.ask("What are the MiM tuition fees?")
    assert not first.cache_hit
    assert chat.calls == 1
    assert "FULL PARENT: Master in Management tuition is 36,000 EUR." in chat.last_user_prompt
    assert first.sources == ["https://neoma-bs.com/programmes/master-management"]

    second = chain.ask("How much are MiM tuition fees?")
    assert second.cache_hit
    assert chat.calls == 1
    assert second.prompt_tokens == 0
    assert second.sources == ["https://neoma-bs.com/programmes/master-management"]

    eval_run = chain.ask("How much are MiM tuition fees?", use_cache=False)
    assert not eval_run.cache_hit
    assert chat.calls == 2


def test_gemini_chat_stream_generate_emits_deltas_and_skips_thought_parts() -> None:
    """GeminiChat.stream_generate parses :streamGenerateContent?alt=sse deltas and usage."""
    seen_url: list[str] = []
    sse_body = (
        'data: {"candidates":[{"content":{"parts":[{"text":"thinking...","thought":true}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"Tuition is "}]}}]}\n\n'
        'data: {"candidates":[{"content":{"parts":[{"text":"14,500 EUR."}]}}],'
        '"usageMetadata":{"promptTokenCount":110,"candidatesTokenCount":9}}\n\n'
    )

    def handler(request: httpx.Request) -> httpx.Response:
        seen_url.append(str(request.url))
        return httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})

    client = GeminiChat(
        api_key="test-key",
        model="gemini-test",
        base_url="https://mock.gemini.test/v1beta",
        transport=httpx.MockTransport(handler),
    )
    streamed: list[str] = []
    resp = client.stream_generate("sys", "user", on_token=streamed.append)
    assert seen_url[0].endswith(":streamGenerateContent?alt=sse")
    assert streamed == ["Tuition is ", "14,500 EUR."]
    assert resp.text == "Tuition is 14,500 EUR."
    assert resp.prompt_tokens == 110
    assert resp.completion_tokens == 9


def test_openai_compatible_stream_generate_and_fallback_on_429(tmp_path: Path) -> None:
    """FallbackChat.stream_generate fails over cleanly when primary returns HTTP 429."""
    fail_transport = httpx.MockTransport(lambda _: httpx.Response(429, text="rate limited"))
    sse_body = (
        'data: {"choices":[{"delta":{"content":"Streamed "}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"via fallback."}}],'
        '"usage":{"prompt_tokens":80,"completion_tokens":6}}\n\n'
        "data: [DONE]\n\n"
    )
    ok_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, text=sse_body, headers={"content-type": "text/event-stream"})
    )

    primary = GeminiChat(
        api_key="k1",
        model="gemini-test",
        base_url="https://mock.gemini.test/v1beta",
        transport=fail_transport,
    )
    fallback = OpenAICompatibleChat(
        provider="cloudflare",
        api_key="k2",
        model="@cf/mistralai/mistral-small-3.1-24b-instruct",
        base_url="https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
        transport=ok_transport,
    )
    log_file = tmp_path / "stream_tokens.jsonl"
    chat = FallbackChat(
        [("PRIMARY_CHAT", primary), ("FALLBACK_CHAT", fallback)],
        usage_logger=TokenUsageLogger(log_file),
    )

    deltas: list[str] = []
    resp = chat.stream_generate("sys", "user", on_token=deltas.append)
    assert deltas == ["Streamed ", "via fallback."]
    assert resp.text == "Streamed via fallback."
    assert resp.provider == "cloudflare"
    assert resp.total_tokens == 86
    assert any("FAILED (HTTP 429)" in step for step in resp.attempts)
    assert log_file.exists()
