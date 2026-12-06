"""scripts/keepalive_qdrant.py - Step 27 Qdrant Cloud keep-alive & optional Render health ping.

Purpose:
  - Prevents Qdrant Cloud Free Tier hibernation by issuing lightweight read API traffic
    (collection listing, exact counts, and live corpus_version metadata read).
  - Optionally wakes/verifies the deployed Render /health endpoint when RENDER_SERVICE_URL is set.

Usage:
  python scripts/keepalive_qdrant.py
  python scripts/keepalive_qdrant.py --render-url https://neoma-rag-service.onrender.com
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv
from qdrant_client import QdrantClient

SERVICE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = SERVICE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ingestion.indexer import (  # noqa: E402
    DEFAULT_PARENTS_COLLECTION,
    create_qdrant_client,
    read_corpus_version,
)


def ping_qdrant(
    client: QdrantClient,
    *,
    chunks_collection: str = "neoma_knowledge_base",
    parents_collection: str = DEFAULT_PARENTS_COLLECTION,
) -> dict[str, Any]:
    """Verify Qdrant collections are awake and non-empty, returning a JSON-safe status summary."""
    t0 = time.perf_counter()
    names = sorted(col.name for col in client.get_collections().collections)
    if chunks_collection not in names:
        raise RuntimeError(f"Missing chunks collection: {chunks_collection!r} (found {names})")
    if parents_collection not in names:
        raise RuntimeError(f"Missing parents collection: {parents_collection!r} (found {names})")

    chunks_count = client.count(collection_name=chunks_collection, exact=True).count
    parents_count = client.count(collection_name=parents_collection, exact=True).count
    corpus_version = read_corpus_version(client, parents_collection)

    if chunks_count <= 0:
        raise RuntimeError(f"Chunks collection {chunks_collection!r} is empty (0 points).")

    return {
        "status": "ok",
        "collections": names,
        "chunks_collection": chunks_collection,
        "chunks_count": chunks_count,
        "parents_collection": parents_collection,
        "parents_count": parents_count,
        "corpus_version": corpus_version,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def ping_render_health(
    service_url: str,
    *,
    timeout: float = 75.0,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Send a lightweight GET /health ping to wake or verify a Render Free web service."""
    health_url = f"{service_url.rstrip('/')}/health"
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout, transport=transport, follow_redirects=True) as client:
        resp = client.get(health_url)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if resp.status_code >= 400:
        raise RuntimeError(f"Render /health HTTP {resp.status_code}: {resp.text[:200]}")
    body = resp.json()
    return {
        "url": health_url,
        "status_code": resp.status_code,
        "service_status": body.get("status", "unknown"),
        "latency_ms": latency_ms,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for scheduled keep-alive workflow."""
    load_dotenv(SERVICE_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Qdrant Cloud & Render keep-alive check.")
    parser.add_argument(
        "--collection",
        type=str,
        default=os.getenv("QDRANT_COLLECTION", "neoma_knowledge_base"),
    )
    parser.add_argument(
        "--parents-collection",
        type=str,
        default=os.getenv("QDRANT_PARENTS_COLLECTION", DEFAULT_PARENTS_COLLECTION),
    )
    parser.add_argument(
        "--render-url",
        type=str,
        default=os.getenv("RENDER_SERVICE_URL", "").strip(),
        help="Optional public Render URL to wake/verify via GET /health.",
    )
    args = parser.parse_args(argv)

    client = create_qdrant_client()
    report: dict[str, Any] = {
        "qdrant": ping_qdrant(
            client,
            chunks_collection=args.collection,
            parents_collection=args.parents_collection,
        )
    }

    if args.render_url:
        report["render"] = ping_render_health(args.render_url)

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
