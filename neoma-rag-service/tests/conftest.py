"""tests/conftest.py - Isolate offline pytest runs from sending dummy traces to LangSmith."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _disable_langsmith_during_tests(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep offline unit tests from sending stub graph traces to LangSmith Cloud."""
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
