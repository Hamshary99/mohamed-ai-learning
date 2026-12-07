"""api/routes.py - Step 21 thin FastAPI routes (/health, /chat streaming SSE, /metrics/daily).

SRP: HTTP routing & serialization only. All RAG and observability logic lives behind injected
dependencies (`RAGServiceProtocol`, `summarize_daily_usage`).
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from pathlib import Path

from fastapi import APIRouter, Depends, Query
from fastapi.responses import FileResponse, StreamingResponse

from api.dependencies import RAGServiceProtocol, get_rag_service, get_usage_log_path
from api.schemas import (
    ChatRequest,
    ChatResponse,
    DailyMetricsResponse,
    DailyUsageSchema,
    HealthResponse,
    LangSmithStatusSchema,
    ModelUsageSchema,
)
from models.observability import get_langsmith_status, summarize_daily_usage

router = APIRouter()
STATIC_INDEX = Path(__file__).resolve().parent / "static" / "index.html"


@router.get("/", include_in_schema=False)
async def playground() -> FileResponse:
    """Serve the lightweight SSE test playground with toggleable sample NEOMA questions."""
    return FileResponse(STATIC_INDEX)


def _format_sse(event: str, payload: dict) -> str:
    """Format one Server-Sent Event frame (RFC 8895 / EventSource standard)."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.get("/health", response_model=HealthResponse, tags=["system"])
async def health(
    service: RAGServiceProtocol = Depends(get_rag_service),  # noqa: B008
) -> HealthResponse:
    """Return service liveness, graph readiness, and LangSmith tracing status."""
    ls = get_langsmith_status()
    return HealthResponse(
        status="ok",
        service="neoma-rag-service",
        graph_ready=service.is_ready(),
        langsmith=LangSmithStatusSchema(
            enabled=ls.enabled,
            configured=ls.configured,
            project=ls.project,
        ),
    )


@router.post(
    "/chat",
    response_model=None,
    responses={200: {"model": ChatResponse, "description": "JSON ChatResponse or SSE stream"}},
    tags=["rag"],
)
async def chat(
    request: ChatRequest,
    service: RAGServiceProtocol = Depends(get_rag_service),  # noqa: B008
) -> ChatResponse | StreamingResponse:
    """Answer a NEOMA question via async SSE token streaming (default) or JSON (stream=false)."""
    if not request.stream:
        return await service.run(request)

    async def _event_generator() -> AsyncIterator[str]:
        try:
            async for item in service.stream(request):
                yield _format_sse(item["event"], item["data"])
        except Exception as exc:  # noqa: BLE001
            yield _format_sse("error", {"detail": str(exc)})

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.delete("/sessions/{session_id}", tags=["rag"])
async def clear_session(
    session_id: str,
    service: RAGServiceProtocol = Depends(get_rag_service),  # noqa: B008
) -> dict[str, str]:
    """Reset server-side multi-turn conversation history for one session_id."""
    cleaner = getattr(service, "clear_session", None)
    if callable(cleaner):
        cleaner(session_id)
    return {"status": "cleared", "session_id": session_id}


@router.get("/metrics/daily", response_model=DailyMetricsResponse, tags=["observability"])
async def daily_metrics(
    date: str | None = Query(default=None, description="Optional UTC date filter YYYY-MM-DD."),
    log_path: Path = Depends(get_usage_log_path),  # noqa: B008
) -> DailyMetricsResponse:
    """Return daily token totals grouped by UTC day and provider/model (Step 22)."""
    ls = get_langsmith_status()
    reports = summarize_daily_usage(log_path, target_date=date)
    return DailyMetricsResponse(
        langsmith=LangSmithStatusSchema(
            enabled=ls.enabled,
            configured=ls.configured,
            project=ls.project,
        ),
        days=[
            DailyUsageSchema(
                date=rep.date,
                total_calls=rep.total_calls,
                prompt_tokens=rep.prompt_tokens,
                completion_tokens=rep.completion_tokens,
                total_tokens=rep.total_tokens,
                by_model=[
                    ModelUsageSchema(
                        provider=m.provider,
                        model=m.model,
                        calls=m.calls,
                        prompt_tokens=m.prompt_tokens,
                        completion_tokens=m.completion_tokens,
                        total_tokens=m.total_tokens,
                        avg_latency_ms=m.avg_latency_ms,
                    )
                    for m in rep.by_model
                ],
            )
            for rep in reports
        ],
    )
