"""api/dependencies.py - Step 21 SOLID Dependency Injection container for FastAPI.

DIP & ISP:
  - Routes depend on `RAGServiceProtocol`, never on concrete Qdrant/Cloudflare/Gemini clients.
  - `LangGraphRAGService` adapts the compiled LangGraph workflow into async `run()` and
    `stream()` methods without blocking FastAPI's event loop (`asyncio.to_thread` / Queue bridge).
  - Tests override `get_rag_service` / `get_usage_log_path` via `app.dependency_overrides`.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
import uuid
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, Protocol

from api.schemas import ChatRequest, ChatResponse
from graph.memory import InMemorySessionStore, SessionStore
from graph.workflow import create_rag_graph
from models.observability import (
    RequestTraceLogger,
    build_langgraph_run_config,
    get_langsmith_status,
    resolve_token_log_path,
    resolve_trace_log_path,
)
from retrieval.security import detect_direct_injection

# Split answer into word-plus-whitespace tokens for smooth SSE token streaming.
_TOKEN_SPLIT_RE = re.compile(r"\S+\s*")


class RAGServiceProtocol(Protocol):
    """Abstract service contract injected into FastAPI routes (OCP / DIP)."""

    def is_ready(self) -> bool:
        """Return True when the underlying RAG workflow is initialized and ready."""
        ...

    async def run(self, request: ChatRequest) -> ChatResponse:
        """Execute one full RAG request asynchronously and return structured ChatResponse."""
        ...

    async def stream(self, request: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Yield structured SSE events ('stage', 'token', 'done') for one RAG request."""
        ...


def _state_to_response(
    *,
    trace_id: str,
    question: str,
    state: dict[str, Any],
    total_ms: float,
    session_id: str | None = None,
) -> ChatResponse:
    """Map final LangGraph RAGState dict into a validated ChatResponse schema."""
    timings = {
        str(k): round(float(v), 1) for k, v in (state.get("stage_timings_ms") or {}).items()
    }
    return ChatResponse(
        trace_id=trace_id,
        session_id=session_id,
        question=question,
        rewritten_question=state.get("rewritten_question"),
        answer=str(state.get("answer", "")),
        sources=list(state.get("sources") or []),
        intent=str(state.get("intent", "neoma_question")),
        lang=str(state.get("lang", "EN")),
        cache_hit=bool(state.get("cache_hit", False)),
        relevant=state.get("relevant"),
        grade_reason=state.get("grade_reason"),
        translated_queries=list(state.get("translated_queries") or []),
        expanded_queries=list(state.get("expanded_queries") or []),
        route_trace=list(state.get("route_trace") or []),
        stage_timings_ms=timings,
        total_ms=round(total_ms, 1),
        provider=str(state.get("provider", "unknown")),
        model=str(state.get("model", "unknown")),
        prompt_tokens=int(state.get("prompt_tokens", 0)),
        completion_tokens=int(state.get("completion_tokens", 0)),
        retries=int(state.get("retry_count", 0)),
        langsmith_enabled=get_langsmith_status().enabled,
    )


class LangGraphRAGService:
    """Production RAGServiceProtocol backed by a lazily compiled Step 19 LangGraph workflow."""

    def __init__(
        self,
        *,
        graph_factory: Callable[[], Any] = create_rag_graph,
        trace_logger: RequestTraceLogger | None = None,
        session_store: SessionStore | None = None,
        token_delay_seconds: float = 0.0,
    ) -> None:
        self._graph_factory = graph_factory
        self._graph: Any | None = None
        self._init_lock = threading.Lock()
        self._trace_logger = trace_logger or RequestTraceLogger(resolve_trace_log_path())
        self._session_store: SessionStore = session_store or InMemorySessionStore()
        self._token_delay_seconds = token_delay_seconds

    def _resolve_history(self, request: ChatRequest) -> list[dict[str, str]]:
        """Prefer explicit client history (cold-start resilient), else load by session_id."""
        if request.history:
            return [{"role": t.role, "content": t.content} for t in request.history[-8:]]
        if request.session_id:
            return self._session_store.get(request.session_id)
        return []

    def _record_session_turn(self, request: ChatRequest, answer: str) -> None:
        """Persist completed safe turns to session_store (skip direct prompt injections)."""
        if request.session_id and answer and not detect_direct_injection(request.question):
            self._session_store.append_turn(request.session_id, request.question, answer)

    def clear_session(self, session_id: str) -> None:
        """Delete stored conversation history for one session_id."""
        self._session_store.clear(session_id)

    def _get_graph(self) -> Any:
        if self._graph is None:
            with self._init_lock:
                if self._graph is None:
                    self._graph = self._graph_factory()
        return self._graph

    def is_ready(self) -> bool:
        """Report whether the compiled graph is loaded (lazy-loads cleanly on first request)."""
        return self._graph is not None

    def warm_up(self) -> None:
        """Optionally initialize the graph eagerly during app startup."""
        self._get_graph()

    async def run(self, request: ChatRequest) -> ChatResponse:
        """Run the compiled LangGraph workflow in a worker thread and log its stage trace."""
        trace_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        graph = await asyncio.to_thread(self._get_graph)
        payload: dict[str, Any] = {
            "question": request.question,
            "top_k": request.top_k,
            "use_cache": request.use_cache,
        }
        history = self._resolve_history(request)
        if history:
            payload["chat_history"] = history
        config = build_langgraph_run_config(
            trace_id=trace_id,
            metadata={"endpoint": "POST /chat", "stream": False},
        )
        state = await asyncio.to_thread(graph.invoke, payload, config)
        total_ms = (time.perf_counter() - t0) * 1000.0
        self._trace_logger.record_from_state(
            request.question, state, trace_id=trace_id, total_ms=total_ms
        )
        final_resp = _state_to_response(
            trace_id=trace_id,
            question=request.question,
            state=state,
            total_ms=total_ms,
            session_id=request.session_id,
        )
        self._record_session_turn(request, final_resp.answer)
        return final_resp

    async def stream(self, request: ChatRequest) -> AsyncIterator[dict[str, Any]]:
        """Stream live LangGraph stage events, incremental answer tokens, and final 'done'."""
        trace_id = str(uuid.uuid4())
        t0 = time.perf_counter()
        graph = await asyncio.to_thread(self._get_graph)
        payload: dict[str, Any] = {
            "question": request.question,
            "top_k": request.top_k,
            "use_cache": request.use_cache,
        }
        history = self._resolve_history(request)
        if history:
            payload["chat_history"] = history
        config = build_langgraph_run_config(
            trace_id=trace_id,
            metadata={"endpoint": "POST /chat", "stream": True},
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        merged_state: dict[str, Any] = dict(payload)
        streamed_live = False

        def _emit_token(delta: str) -> None:
            nonlocal streamed_live
            if not delta:
                return
            streamed_live = True
            loop.call_soon_threadsafe(queue.put_nowait, ("token", {"delta": delta}))

        # Attach per-request token callback in RunnableConfig (never serialized into state).
        config.setdefault("configurable", {})["on_token"] = _emit_token

        def _worker() -> None:
            try:
                for update in graph.stream(payload, config=config, stream_mode="updates"):
                    for node_name, node_delta in update.items():
                        if isinstance(node_delta, dict):
                            merged_state.update(node_delta)
                            timings = node_delta.get("stage_timings_ms") or {}
                            loop.call_soon_threadsafe(
                                queue.put_nowait,
                                (
                                    "stage",
                                    {
                                        "node": node_name,
                                        "latency_ms": timings.get(node_name),
                                    },
                                ),
                            )
                loop.call_soon_threadsafe(queue.put_nowait, ("_end", None))
            except Exception as exc:  # noqa: BLE001
                loop.call_soon_threadsafe(queue.put_nowait, ("_error", exc))

        worker_thread = threading.Thread(target=_worker, daemon=True)
        worker_thread.start()

        while True:
            kind, data = await queue.get()
            if kind == "_end":
                break
            if kind == "_error":
                raise data
            yield {"event": kind, "data": data}

        total_ms = (time.perf_counter() - t0) * 1000.0
        self._trace_logger.record_from_state(
            request.question, merged_state, trace_id=trace_id, total_ms=total_ms
        )
        final_resp = _state_to_response(
            trace_id=trace_id,
            question=request.question,
            state=merged_state,
            total_ms=total_ms,
            session_id=request.session_id,
        )
        self._record_session_turn(request, final_resp.answer)

        # For cache hits, small_talk, refusals, or non-streaming stubs, emit word tokens smoothly.
        if not streamed_live:
            for token in _TOKEN_SPLIT_RE.findall(final_resp.answer):
                yield {"event": "token", "data": {"delta": token}}
                if self._token_delay_seconds > 0:
                    await asyncio.sleep(self._token_delay_seconds)
                else:
                    await asyncio.sleep(0)

        yield {"event": "done", "data": final_resp.model_dump()}


# Singleton default service instance (overridden cleanly in tests via app.dependency_overrides).
_default_service = LangGraphRAGService(token_delay_seconds=0.012)


def get_rag_service() -> RAGServiceProtocol:
    """FastAPI Depends provider returning the active RAGServiceProtocol implementation."""
    return _default_service


def get_usage_log_path() -> Path:
    """FastAPI Depends provider returning the active token_usage.jsonl path."""
    return resolve_token_log_path()
