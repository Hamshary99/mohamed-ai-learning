"""models/observability.py - Step 22 LangSmith tracing, per-stage trace logs, and daily totals.

SRP: Owns observability only (LangSmith configuration, structured per-request stage traces,
and daily token/latency aggregation from data/logs/token_usage.jsonl). Zero retrieval logic.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

DEFAULT_TOKEN_LOG_PATH = Path("data/logs/token_usage.jsonl")
DEFAULT_TRACE_LOG_PATH = Path("data/logs/request_traces.jsonl")


@dataclass(frozen=True)
class LangSmithStatus:
    """Current LangSmith tracing configuration (never stores or exposes raw API keys)."""

    enabled: bool
    configured: bool
    project: str
    endpoint: str


@dataclass(frozen=True)
class ModelUsageSummary:
    """Aggregated token & latency stats for one provider/model pair on a given UTC day."""

    provider: str
    model: str
    calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    avg_latency_ms: float


@dataclass(frozen=True)
class DailyUsageReport:
    """Daily token & request summary computed from data/logs/token_usage.jsonl."""

    date: str
    total_calls: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    by_model: list[ModelUsageSummary] = field(default_factory=list)


@dataclass(frozen=True)
class RequestTraceRecord:
    """Structured per-request trace capturing every LangGraph stage latency and token usage."""

    trace_id: str
    ts: float
    question: str
    lang: str
    intent: str
    cache_hit: bool
    route_trace: list[str]
    stage_timings_ms: dict[str, float]
    total_ms: float
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    retries: int
    sources_count: int
    langsmith_enabled: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "ts": self.ts,
            "question": self.question,
            "lang": self.lang,
            "intent": self.intent,
            "cache_hit": self.cache_hit,
            "route_trace": self.route_trace,
            "stage_timings_ms": self.stage_timings_ms,
            "total_ms": self.total_ms,
            "provider": self.provider,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "retries": self.retries,
            "sources_count": self.sources_count,
            "langsmith_enabled": self.langsmith_enabled,
        }


def get_langsmith_status() -> LangSmithStatus:
    """Read LangSmith tracing status from environment variables without leaking secrets."""
    load_dotenv()
    tracing_flag = os.getenv("LANGSMITH_TRACING", "false").strip().lower() in {
        "1",
        "true",
        "yes",
    }
    has_key = bool(os.getenv("LANGSMITH_API_KEY", "").strip())
    project = os.getenv("LANGSMITH_PROJECT", "neoma-rag-service").strip() or "neoma-rag-service"
    endpoint = os.getenv("LANGSMITH_ENDPOINT", "").strip()
    return LangSmithStatus(
        enabled=tracing_flag and has_key,
        configured=has_key,
        project=project,
        endpoint=endpoint,
    )


def build_langgraph_run_config(
    *,
    trace_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    tags: list[str] | None = None,
) -> dict[str, Any]:
    """Build LangGraph/LangSmith runnable config attaching run_id, tags, and metadata."""
    run_id = trace_id or str(uuid.uuid4())
    status = get_langsmith_status()
    return {
        "run_id": run_id,
        "run_name": "neoma_rag_workflow",
        "tags": list(tags or ["neoma-rag", "langgraph"]),
        "metadata": {
            "project": status.project,
            **(metadata or {}),
        },
    }


def resolve_token_log_path() -> Path:
    """Resolve the JSONL token-usage log path from TOKEN_LOG_PATH env or default."""
    load_dotenv()
    raw = os.getenv("TOKEN_LOG_PATH", str(DEFAULT_TOKEN_LOG_PATH)).strip()
    return Path(raw) if raw else DEFAULT_TOKEN_LOG_PATH


def resolve_trace_log_path() -> Path:
    """Resolve the JSONL per-stage request-trace log path from TRACE_LOG_PATH env or default."""
    load_dotenv()
    raw = os.getenv("TRACE_LOG_PATH", str(DEFAULT_TRACE_LOG_PATH)).strip()
    return Path(raw) if raw else DEFAULT_TRACE_LOG_PATH


class RequestTraceLogger:
    """Append-only JSONL logger recording per-stage latencies and route trace per request."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path

    def record_from_state(
        self,
        question: str,
        state: dict[str, Any],
        *,
        trace_id: str | None = None,
        total_ms: float | None = None,
    ) -> RequestTraceRecord:
        """Build a RequestTraceRecord from a completed LangGraph state and persist to JSONL."""
        timings = {
            str(k): round(float(v), 1)
            for k, v in (state.get("stage_timings_ms") or {}).items()
        }
        computed_total = round(
            total_ms if total_ms is not None else sum(timings.values()),
            1,
        )
        record = RequestTraceRecord(
            trace_id=trace_id or str(uuid.uuid4()),
            ts=time.time(),
            question=question[:240],
            lang=str(state.get("lang", "EN")),
            intent=str(state.get("intent", "neoma_question")),
            cache_hit=bool(state.get("cache_hit", False)),
            route_trace=list(state.get("route_trace") or []),
            stage_timings_ms=timings,
            total_ms=computed_total,
            provider=str(state.get("provider", "unknown")),
            model=str(state.get("model", "unknown")),
            prompt_tokens=int(state.get("prompt_tokens", 0)),
            completion_tokens=int(state.get("completion_tokens", 0)),
            retries=int(state.get("retry_count", 0)),
            sources_count=len(state.get("sources") or []),
            langsmith_enabled=get_langsmith_status().enabled,
        )
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record.to_dict(), ensure_ascii=False) + "\n")
        return record


def summarize_daily_usage(
    log_path: Path | None = None,
    *,
    target_date: str | None = None,
) -> list[DailyUsageReport]:
    """Aggregate token_usage.jsonl by UTC day (YYYY-MM-DD) and provider/model."""
    path = log_path or resolve_token_log_path()
    if not path.exists():
        return []

    day_buckets: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except json.JSONDecodeError:
                continue
            ts = float(entry.get("ts", 0.0))
            day_str = datetime.fromtimestamp(ts, tz=UTC).strftime("%Y-%m-%d")
            if target_date and day_str != target_date:
                continue
            key = (str(entry.get("provider", "unknown")), str(entry.get("model", "unknown")))
            day_buckets[day_str][key].append(entry)

    reports: list[DailyUsageReport] = []
    for day in sorted(day_buckets.keys(), reverse=True):
        by_model: list[ModelUsageSummary] = []
        day_calls = 0
        day_prompt = 0
        day_completion = 0
        for (provider, model), rows in sorted(day_buckets[day].items()):
            calls = len(rows)
            p_tok = sum(int(r.get("prompt_tokens", 0)) for r in rows)
            c_tok = sum(int(r.get("completion_tokens", 0)) for r in rows)
            avg_lat = round(
                sum(float(r.get("latency_ms", 0.0)) for r in rows) / max(calls, 1),
                1,
            )
            by_model.append(
                ModelUsageSummary(
                    provider=provider,
                    model=model,
                    calls=calls,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=p_tok + c_tok,
                    avg_latency_ms=avg_lat,
                )
            )
            day_calls += calls
            day_prompt += p_tok
            day_completion += c_tok
        reports.append(
            DailyUsageReport(
                date=day,
                total_calls=day_calls,
                prompt_tokens=day_prompt,
                completion_tokens=day_completion,
                total_tokens=day_prompt + day_completion,
                by_model=by_model,
            )
        )
    return reports


def main() -> None:
    """CLI entrypoint to inspect LangSmith status and daily token usage totals."""
    parser = argparse.ArgumentParser(description="Inspect Step 22 LangSmith & daily token totals.")
    parser.add_argument("--date", type=str, default=None, help="Filter to UTC date YYYY-MM-DD.")
    parser.add_argument("--log-path", type=Path, default=None)
    args = parser.parse_args()

    ls = get_langsmith_status()
    print(
        f"LangSmith: enabled={ls.enabled} | api_key_set={ls.configured} | "
        f"project={ls.project}"
    )
    reports = summarize_daily_usage(args.log_path, target_date=args.date)
    if not reports:
        print("No token usage records found.")
        return
    for rep in reports:
        print(
            f"\n[{rep.date}] calls={rep.total_calls} | "
            f"prompt={rep.prompt_tokens:,} | completion={rep.completion_tokens:,} | "
            f"total={rep.total_tokens:,}"
        )
        for m in rep.by_model:
            print(
                f"  - {m.provider}/{m.model}: {m.calls} calls | "
                f"{m.prompt_tokens:,}+{m.completion_tokens:,}={m.total_tokens:,} tok | "
                f"avg={m.avg_latency_ms:.1f}ms"
            )


if __name__ == "__main__":
    main()
