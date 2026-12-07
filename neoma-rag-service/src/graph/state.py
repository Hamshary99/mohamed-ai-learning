"""graph/state.py - Typed state contract shared across all Step 19 LangGraph nodes."""

from __future__ import annotations

from typing import Literal, TypedDict

from retrieval.base import RetrievedChunk

IntentType = Literal["neoma_question", "small_talk", "out_of_scope"]


class RAGState(TypedDict, total=False):
    """Mutable state passed between LangGraph nodes during one request lifecycle."""

    # Inputs
    question: str
    top_k: int
    use_cache: bool
    chat_history: list[dict[str, str]]

    # Multi-turn coreference rewriting
    raw_question: str
    rewritten_question: str | None

    # Routing & cache
    lang: str
    lang_name: str
    intent: IntentType
    query_vector: list[float]
    embed_degraded: bool
    cache_hit: bool

    # Retrieval & CRAG loop
    translated_queries: list[str]
    expanded_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    formatted_context: str
    sources: list[str]
    relevant: bool
    grade_reason: str
    retry_count: int

    # Output & stage telemetry
    answer: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    attempts: list[str]
    stage_timings_ms: dict[str, float]
    route_trace: list[str]
