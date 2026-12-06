"""retrieval/reranker.py - Step 16 Cross-Encoder Reranker Factory (Cohere + Cloudflare fallback).

Wiring (Express analogy: a second-stage precision ranker over the top-15 hybrid candidates):
  Input:  user query (str) + candidate list[RetrievedChunk] (typically top 12–15)
  Action: score every (query, candidate_text) pair jointly via cross-encoder REST API
          (unlike bi-encoder embeddings, cross-encoders read query + passage together)
  Output: reranked list[RetrievedChunk] trimmed to top_k (default 5)

Zero hardcoded models or URLs: reads RERANKER_PROVIDER, RERANKER_MODEL, COHERE_API_BASE_URL,
CLOUDFLARE_API_BASE_URL, and optional FALLBACK_RERANKER_* strictly from .env.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import replace
from typing import Protocol

import httpx
from dotenv import load_dotenv

from retrieval.base import RetrievedChunk

logger = logging.getLogger(__name__)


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


def _format_candidate_doc(ch: RetrievedChunk, max_chars: int) -> str:
    """Include page title & section header alongside child_text for sharper cross-encoding."""
    header = " — ".join(part.strip() for part in (ch.title, ch.section) if part and part.strip())
    body = f"{header}\n{ch.child_text}" if header else ch.child_text
    return body[:max_chars]


class CohereReranker:
    """Cohere v2 multilingual cross-encoder reranker (EN/FR/AR 100+ langs, zero PyTorch)."""

    provider = "cohere"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        base_url: str,
        max_chars_per_doc: int = 2400,
        max_retries: int = 2,
        timeout: float = 30.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Configure Cohere /v2/rerank endpoint, auth header, truncation guard, and retries."""
        if not api_key or not model_name or not base_url:
            raise ValueError("CohereReranker requires api_key, model_name, and base_url.")
        self.api_key = api_key
        self.model_name = model_name
        self.max_chars_per_doc = max_chars_per_doc
        self.max_retries = max_retries
        self.timeout = httpx.Timeout(timeout, connect=10.0)
        self.transport = transport
        self._url = f"{base_url.rstrip('/')}/rerank"

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Score every (query, title+section+child_text) pair via Cohere v2 /rerank."""
        if not candidates:
            return []

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model_name,
            "query": query,
            "documents": [
                _format_candidate_doc(ch, self.max_chars_per_doc) for ch in candidates
            ],
            "top_n": min(top_k, len(candidates)),
        }

        payload: dict[str, object] | None = None
        for attempt in range(self.max_retries):
            try:
                with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                    resp = client.post(self._url, headers=headers, json=body)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self.max_retries - 1:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"Cohere Reranker HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                payload = resp.json()
                break
            except httpx.TransportError:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(2.0 * (attempt + 1))

        if payload is None:
            return candidates[:top_k]

        scored_items = payload.get("results") or []
        reranked: list[RetrievedChunk] = []
        for entry in scored_items:  # type: ignore[union-attr]
            idx = int(entry["index"])
            if 0 <= idx < len(candidates):
                score = round(float(entry["relevance_score"]), 4)
                reranked.append(replace(candidates[idx], score=score))

        reranked.sort(key=lambda ch: ch.score, reverse=True)
        return reranked[:top_k]


class CloudflareReranker:
    """Cloudflare Workers AI cross-encoder reranker (zero PyTorch)."""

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


class FallbackReranker:
    """Chain of cross-encoder rerankers that fails over cleanly on 429/quota/outage errors."""

    def __init__(self, rerankers: list[Reranker]) -> None:
        if not rerankers:
            raise ValueError("FallbackReranker requires at least one Reranker.")
        self.rerankers = rerankers
        self.provider = rerankers[0].provider
        self.model_name = rerankers[0].model_name
        self.last_provider = rerankers[0].provider
        self.last_model = rerankers[0].model_name

    def rerank(
        self,
        query: str,
        candidates: list[RetrievedChunk],
        top_k: int = 5,
    ) -> list[RetrievedChunk]:
        """Try each configured reranker in order; fall back to input order if all fail."""
        if not candidates:
            return []
        for idx, reranker in enumerate(self.rerankers):
            try:
                out = reranker.rerank(query, candidates, top_k=top_k)
                self.last_provider = reranker.provider
                self.last_model = reranker.model_name
                return out
            except (RuntimeError, httpx.HTTPError) as exc:
                next_step = (
                    "trying fallback" if idx < len(self.rerankers) - 1 else "returning hybrid order"
                )
                logger.warning(
                    "Reranker %s/%s failed (%s); %s",
                    reranker.provider,
                    reranker.model_name,
                    exc,
                    next_step,
                )
        return candidates[:top_k]


def _build_single_reranker(
    provider: str,
    model_name: str,
    *,
    api_key_override: str = "",
    transport: httpx.BaseTransport | None = None,
) -> Reranker:
    """Instantiate one concrete Reranker from provider name + env configuration."""
    if provider == "cohere":
        api_key = (
            api_key_override
            or os.getenv("RERANKER_API_KEY", "").strip()
            or os.getenv("COHERE_API_KEY", "").strip()
        )
        base_url = os.getenv("COHERE_API_BASE_URL", "").strip()
        return CohereReranker(
            api_key=api_key,
            model_name=model_name,
            base_url=base_url,
            transport=transport,
        )
    if provider == "cloudflare":
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        token = (
            api_key_override
            or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
            or os.getenv("RERANKER_API_KEY", "").strip()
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


def create_reranker(transport: httpx.BaseTransport | None = None) -> Reranker | None:
    """Factory that builds the configured Reranker (with optional fallback) from .env."""
    load_dotenv()
    provider = os.getenv("RERANKER_PROVIDER", "").strip().lower()
    if not provider:
        return None

    model_name = os.getenv("RERANKER_MODEL", "").strip()
    if not model_name:
        raise ValueError("Missing RERANKER_MODEL in .env.")

    primary = _build_single_reranker(provider, model_name, transport=transport)

    fb_provider = os.getenv("FALLBACK_RERANKER_PROVIDER", "").strip().lower()
    fb_model = os.getenv("FALLBACK_RERANKER_MODEL", "").strip()
    if fb_provider and fb_model and (fb_provider != provider or fb_model != model_name):
        fb_key = os.getenv("FALLBACK_RERANKER_API_KEY", "").strip()
        try:
            fallback = _build_single_reranker(
                fb_provider,
                fb_model,
                api_key_override=fb_key,
                transport=transport,
            )
            return FallbackReranker([primary, fallback])
        except ValueError as exc:
            logger.warning("Skipping invalid fallback reranker %s: %s", fb_provider, exc)

    return primary
