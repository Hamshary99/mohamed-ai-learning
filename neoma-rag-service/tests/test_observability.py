"""tests/test_observability.py - Step 22 offline unit tests for LangSmith & daily token totals."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest

from models.observability import (
    RequestTraceLogger,
    build_langgraph_run_config,
    get_langsmith_status,
    summarize_daily_usage,
)


def test_langsmith_status_requires_both_flag_and_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "")
    monkeypatch.setenv("LANGSMITH_PROJECT", "neoma-test")
    status_off = get_langsmith_status()
    assert status_off.enabled is False
    assert status_off.configured is False
    assert status_off.project == "neoma-test"

    monkeypatch.setenv("LANGSMITH_API_KEY", "ls-test-key")
    status_on = get_langsmith_status()
    assert status_on.enabled is True
    assert status_on.configured is True


def test_build_langgraph_run_config_sets_run_id_and_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LANGSMITH_PROJECT", "neoma-rag-service")
    cfg = build_langgraph_run_config(trace_id="trace-123", metadata={"endpoint": "/chat"})
    assert cfg["run_id"] == "trace-123"
    assert cfg["run_name"] == "neoma_rag_workflow"
    assert cfg["metadata"]["project"] == "neoma-rag-service"
    assert cfg["metadata"]["endpoint"] == "/chat"


def test_request_trace_logger_persists_per_stage_latencies(tmp_path: Path) -> None:
    trace_file = tmp_path / "request_traces.jsonl"
    logger = RequestTraceLogger(trace_file)
    rec = logger.record_from_state(
        "Quels sont les frais du Global BBA ?",
        {
            "lang": "FR",
            "intent": "neoma_question",
            "cache_hit": False,
            "route_trace": ["check_cache", "classify_intent", "retrieve", "generate"],
            "stage_timings_ms": {"check_cache": 120.5, "retrieve": 450.0, "generate": 910.2},
            "provider": "gemini",
            "model": "gemini-flash-lite-latest",
            "prompt_tokens": 1200,
            "completion_tokens": 110,
            "retry_count": 0,
            "sources": ["https://neoma-bs.fr/formations/global-bba"],
        },
        trace_id="tr-001",
    )
    assert rec.trace_id == "tr-001"
    assert rec.total_ms == 1480.7
    assert rec.sources_count == 1
    lines = trace_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    stored = json.loads(lines[0])
    assert stored["route_trace"] == ["check_cache", "classify_intent", "retrieve", "generate"]
    assert stored["stage_timings_ms"]["retrieve"] == 450.0


def test_summarize_daily_usage_aggregates_by_utc_day_and_model(tmp_path: Path) -> None:
    log_path = tmp_path / "token_usage.jsonl"
    day1_ts = datetime(2026, 12, 1, 10, 0, tzinfo=UTC).timestamp()
    day2_ts = datetime(2026, 12, 2, 15, 30, tzinfo=UTC).timestamp()
    rows = [
        {
            "ts": day1_ts,
            "provider": "gemini",
            "model": "gemini-flash-lite-latest",
            "prompt_tokens": 1000,
            "completion_tokens": 100,
            "latency_ms": 800.0,
        },
        {
            "ts": day2_ts,
            "provider": "gemini",
            "model": "gemini-flash-lite-latest",
            "prompt_tokens": 2000,
            "completion_tokens": 200,
            "latency_ms": 1000.0,
        },
        {
            "ts": day2_ts + 10,
            "provider": "cloudflare",
            "model": "@cf/mistralai/mistral-small-3.1-24b-instruct",
            "prompt_tokens": 500,
            "completion_tokens": 50,
            "latency_ms": 1400.0,
        },
    ]
    log_path.write_text(
        "\n".join(json.dumps(r) for r in rows) + "\nnot-valid-json\n",
        encoding="utf-8",
    )

    reports = summarize_daily_usage(log_path)
    assert [r.date for r in reports] == ["2026-12-02", "2026-12-01"]
    assert reports[0].total_calls == 2
    assert reports[0].total_tokens == 2750
    assert len(reports[0].by_model) == 2

    filtered = summarize_daily_usage(log_path, target_date="2026-12-01")
    assert len(filtered) == 1
    assert filtered[0].total_tokens == 1100
