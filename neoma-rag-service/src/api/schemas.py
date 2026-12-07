"""api/schemas.py - Step 21 Pydantic v2 request/response contracts (SRP: schemas only)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ChatTurnSchema(BaseModel):
    """One prior conversation message passed for multi-turn coreference resolution."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    """Incoming payload for POST /chat."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User query (FR, EN, AR, or other languages).",
    )
    top_k: int = Field(default=5, ge=1, le=10, description="Max retrieved parent sections.")
    use_cache: bool = Field(default=True, description="Enable strict Qdrant semantic cache.")
    stream: bool = Field(
        default=True,
        description="When true, stream Server-Sent Events (SSE); when false, return JSON.",
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Optional conversation ID for server-side multi-turn session memory.",
    )
    history: list[ChatTurnSchema] = Field(
        default_factory=list,
        max_length=12,
        description="Optional client-supplied recent turns (resilient across cold starts).",
    )


class ChatResponse(BaseModel):
    """Structured response for non-streaming POST /chat (and SSE 'done' payload)."""

    trace_id: str
    session_id: str | None = None
    question: str
    rewritten_question: str | None = None
    answer: str
    sources: list[str] = Field(default_factory=list)
    intent: str
    lang: str
    cache_hit: bool
    relevant: bool | None = None
    grade_reason: str | None = None
    translated_queries: list[str] = Field(default_factory=list)
    expanded_queries: list[str] = Field(default_factory=list)
    route_trace: list[str] = Field(default_factory=list)
    stage_timings_ms: dict[str, float] = Field(default_factory=dict)
    total_ms: float
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    retries: int = 0
    langsmith_enabled: bool = False


class LangSmithStatusSchema(BaseModel):
    """Public LangSmith tracing status (no secrets)."""

    enabled: bool
    configured: bool
    project: str


class HealthResponse(BaseModel):
    """Service health & readiness summary for GET /health."""

    status: str
    service: str
    graph_ready: bool
    langsmith: LangSmithStatusSchema


class ModelUsageSchema(BaseModel):
    """Token totals for one provider/model on a given UTC day."""

    provider: str
    model: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    avg_latency_ms: float


class DailyUsageSchema(BaseModel):
    """Aggregated daily token usage for GET /metrics/daily."""

    date: str
    total_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    by_model: list[ModelUsageSchema] = Field(default_factory=list)


class DailyMetricsResponse(BaseModel):
    """Response contract for GET /metrics/daily (Step 22 cost & token visibility)."""

    langsmith: LangSmithStatusSchema
    days: list[DailyUsageSchema] = Field(default_factory=list)
