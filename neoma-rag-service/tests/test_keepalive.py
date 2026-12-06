"""tests/test_keepalive.py - Offline unit tests for Step 27 Qdrant & Render keep-alive script."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import httpx
import pytest
from qdrant_client import QdrantClient, models

from ingestion.indexer import (
    DEFAULT_PARENTS_COLLECTION,
    DENSE_VECTOR_NAME,
    ensure_collection,
    ensure_parents_collection,
    publish_corpus_version,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "keepalive_qdrant.py"
_SPEC = importlib.util.spec_from_file_location("keepalive_qdrant", SCRIPT_PATH)
assert _SPEC and _SPEC.loader
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def test_ping_qdrant_reports_counts_and_corpus_version() -> None:
    """Healthy Qdrant collections return exact counts and live corpus_version."""
    client = QdrantClient(":memory:")
    ensure_collection(client, "neoma_knowledge_base", dimensions=4)
    ensure_parents_collection(client, DEFAULT_PARENTS_COLLECTION)
    client.upsert(
        collection_name="neoma_knowledge_base",
        points=[
            models.PointStruct(
                id=1,
                vector={DENSE_VECTOR_NAME: [1.0, 0.0, 0.0, 0.0]},
                payload={"chunk_id": "c1", "text": "NEOMA Global BBA"},
            )
        ],
    )
    publish_corpus_version(
        client,
        parents_collection=DEFAULT_PARENTS_COLLECTION,
        corpus_version="abc12345def67890",
        chunk_count=1,
        parent_count=1,
    )

    summary = _MOD.ping_qdrant(client)
    assert summary["status"] == "ok"
    assert summary["chunks_count"] == 1
    assert summary["corpus_version"] == "abc12345def67890"


def test_ping_qdrant_raises_on_missing_or_empty_collection() -> None:
    """Missing or empty collections fail loudly so scheduled alerts catch broken indexes."""
    client = QdrantClient(":memory:")
    with pytest.raises(RuntimeError, match="Missing chunks collection"):
        _MOD.ping_qdrant(client)

    ensure_collection(client, "neoma_knowledge_base", dimensions=4)
    ensure_parents_collection(client, DEFAULT_PARENTS_COLLECTION)
    with pytest.raises(RuntimeError, match="is empty"):
        _MOD.ping_qdrant(client)


def test_ping_render_health_parses_ok_and_raises_on_500() -> None:
    """Render /health ping succeeds on 200 JSON and raises clearly on HTTP 5xx."""
    ok_transport = httpx.MockTransport(
        lambda _: httpx.Response(200, json={"status": "ok", "service": "neoma-rag-service"})
    )
    res = _MOD.ping_render_health(
        "https://neoma-rag.onrender.com/",
        transport=ok_transport,
    )
    assert res["url"] == "https://neoma-rag.onrender.com/health"
    assert res["status_code"] == 200
    assert res["service_status"] == "ok"

    err_transport = httpx.MockTransport(lambda _: httpx.Response(503, text="starting"))
    with pytest.raises(RuntimeError, match="HTTP 503"):
        _MOD.ping_render_health("https://neoma-rag.onrender.com", transport=err_transport)
