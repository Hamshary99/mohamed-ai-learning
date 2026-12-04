"""retrieval/reranker.py - Step 16 Cross-Encoder reranker Factory (Cloudflare, zero PyTorch).

Wiring (Express analogy: a second-stage precision ranker over the top-15 hybrid candidates):
  Input:  user query (str) + candidate list[RetrievedChunk] (typically top 12–15)
  Action: score every (query, candidate_text) pair jointly via cross-encoder REST API
          (unlike bi-encoder embeddings, cross-encoders read query + passage together)
  Output: reranked list[RetrievedChunk] trimmed to top_k (default 5)

Zero hardcoded models or URLs: reads RERANKER_PROVIDER, RERANKER_MODEL, and
CLOUDFLARE_API_BASE_URL strictly from .env.
"""

from __future__ import annotations

import os
import time
from dataclasses import replace
from typing import Protocol

import httpx
from dotenv import load_dotenv

from retrieval.base import RetrievedChunk


class Reranker(Protocol):
    """Strategy interface for cross-encoder rerankers."""

    provider: str
    model_name: str

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Re-score candidate chunks jointly with query and return the top_k best matches."""
        ...


class CloudflareReranker:
    """Cloudflare Workers AI cross-encoder reranker (multilingual XLM-R, zero PyTorch)."""

    provider = "cloudflare"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str,
        base_url: str,
        max_chars_per_doc: int = 1200,
        max_retries: int = 3,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure Cloudflare Workers AI reranker endpoint, truncation guard, and retries."""
        if not account_id or not api_token or not model_name or not base_url:
            raise ValueError("CloudflareReranker requires account_id, api_token, model, base_url.")
        self.account_id = account_id
        self.api_token = api_token
        self.model_name = model_name
        self.max_chars_per_doc = max_chars_per_doc
        self.max_retries = max_retries
        self.timeout = httpx.Timeout(timeout, connect=10.0)
        self.transport = transport
        self._url = f"{base_url.rstrip('/')}/accounts/{account_id}/ai/run/{model_name}"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score every (query, child_text) pair via Cloudflare cross-encoder and sort descending."""
        if not candidates:
            return []

        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        # Send child_text (capped to stay within XLM-R's 512-token limit); parent_text stays
        # attached on each RetrievedChunk for LLM generation after reranking.
        body = {
            "query": query,
            "contexts": [{"text": ch.child_text[: self.max_chars_per_doc]} for ch in candidates],
        }

        data: dict[str, object] | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                    resp = client.post(self._url, headers=headers, json=body)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries - 1:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Reranker HTTP {resp.status_code}: {resp.text[:200]}")
                payload = resp.json()
                if not payload.get("success", False):
                    raise RuntimeError(f"Reranker API error: {payload.get('errors')}")
                data = payload
                break
            except httpx.TransportError:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(1.5 * (attempt + 1))

        if data is None:
            return candidates[:top_k]

        result = data.get("result") or {}
        scored_items = result.get("response") or []  # type: ignore[union-attr]
        reranked: list[RetrievedChunk] = []
        for entry in scored_items:
            idx = int(entry["id"])
            if 0 <= idx < len(candidates):
                reranked.append(replace(candidates[idx], score=round(float(entry["score"]), 4)))

        reranked.sort(key=lambda ch: ch.score, reverse=True)
        return reranked[:top_k]


def create_reranker(transport: httpx.BaseTransport | None = None) -> Reranker | None:
    """Factory that builds the configured Reranker from .env, or None if disabled."""
    load_dotenv()
    provider = os.getenv("RERANKER_PROVIDER", "").strip().lower()
    if not provider:
        return None

    model_name = os.getenv("RERANKER_MODEL", "").strip()
    if not model_name:
        raise ValueError("Missing RERANKER_MODEL in .env.")

    if provider == "cloudflare":
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        token = (
            os.getenv("RERANKER_API_KEY", "").strip()
            or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        )
        base_url = os.getenv("CLOUDFLARE_API_BASE_URL", "").strip()
        return CloudflareReranker(
            account_id=account_id,
            api_token=token,
            model_name=model_name,
            base_url=base_url,
            transport=transport,
        )
    raise ValueError(f"Unsupported RERANKER_PROVIDER: {provider!r}")
