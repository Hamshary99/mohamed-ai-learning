"""retrieval/base.py - Shared retrieval data models and Strategy interface.

Wiring:
  All retrievers (Dense in Step 11, Hybrid in Step 15, Filtered in Step 17) implement
  the same `Retriever` Protocol and return `RetrievedChunk` objects so downstream
  chains and LangGraph nodes never care which retrieval strategy ran underneath.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class RetrievedChunk:
    """One retrieved child match optionally expanded to its full Parent section."""

    chunk_id: str
    parent_id: str
    url: str
    score: float
    lang: str
    title: str
    section: str
    campus: list[str]
    program: str | None
    academic_year: str | None
    child_text: str
    parent_text: str | None = None

    @property
    def context_text(self) -> str:
        """Return full parent section when available, otherwise fall back to child text."""
        return self.parent_text if self.parent_text else self.child_text


@dataclass(frozen=True)
class RetrievalTrace:
    """Step-by-step telemetry captured from one retrieval run for inspection & debugging."""

    query: str
    top_k: int
    vector_dims: int
    raw_children_count: int
    unique_parents_count: int
    embed_ms: float
    search_ms: float
    expand_ms: float
    results: list[RetrievedChunk] = field(default_factory=list)
    formatted_context: str = ""
    unique_urls: list[str] = field(default_factory=list)


class Retriever(Protocol):
    """Strategy interface implemented by DenseRetriever, HybridRetriever, etc."""

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Return the top_k most relevant chunks (expanded to parents) for a user query."""
        ...
