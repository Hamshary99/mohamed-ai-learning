"""models/embeddings.py - Embedding client factory (Cloudflare bge-m3 default, zero PyTorch).

Wiring:
  Input:  list[str] chunks (index time) or str query (search time)
  Action: batch HTTP call to provider API with retries + L2 normalization (unit length 1.0)
  Output: list[list[float]] or list[float] ready for Qdrant Distance.COSINE
"""

from __future__ import annotations

import math
import os
import time
from typing import Protocol

import httpx
from dotenv import load_dotenv


class EmbeddingClient(Protocol):
    """Common interface for all embedding backends (never mix two models in one index)."""

    provider: str
    model_name: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of document chunks into unit-length vectors."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user search query into a unit-length vector."""
        ...


def l2_normalize(vec: list[float]) -> list[float]:
    """Scale a vector to unit L2 length (1.0) so dot product equals cosine similarity."""
    norm = math.sqrt(sum(x * x for x in vec))
    if norm == 0.0:
        return vec
    return [x / norm for x in vec]


def _require_env(name: str) -> str:
    """Read a required setting from .env and fail clearly if it is missing."""
    value = os.getenv(name, "").strip()
    if not value:
        raise ValueError(f"Missing required environment variable: {name}")
    return value


class CloudflareEmbeddings:
    """Cloudflare Workers AI REST embedding client configured via environment variables."""

    provider = "cloudflare"

    def __init__(
        self,
        account_id: str,
        api_token: str,
        model_name: str,
        dimensions: int,
        base_url: str,
        batch_size: int = 32,
        max_retries: int = 4,
        timeout: float = 60.0,
    ) -> None:
        """Configure Cloudflare Workers AI credentials, endpoint, batching, and retry limits."""
        if not account_id or not api_token:
            raise ValueError("CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN are required.")
        self.account_id = account_id
        self.api_token = api_token
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = httpx.Timeout(timeout, connect=10.0, read=30.0)
        self._url = f"{base_url.rstrip('/')}/accounts/{account_id}/ai/run/{model_name}"

    def _embed_batch(self, client: httpx.Client, batch: list[str]) -> list[list[float]]:
        """POST one batch to Cloudflare Workers AI with exponential backoff on transient errors."""
        headers = {
            "Authorization": f"Bearer {self.api_token}",
            "Content-Type": "application/json",
        }
        for attempt in range(self.max_retries):
            try:
                resp = client.post(self._url, headers=headers, json={"text": batch})
                is_daily_quota = resp.status_code == 429 and (
                    "4006" in resp.text or "daily free allocation" in resp.text.lower()
                )
                if (
                    resp.status_code in {429, 500, 502, 503, 504}
                    and not is_daily_quota
                    and attempt < self.max_retries - 1
                ):
                    wait_s = 2.0 ** (attempt + 1)
                    print(
                        f"  [cloudflare HTTP {resp.status_code}] retry in {wait_s:.0f}s...",
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"Cloudflare HTTP {resp.status_code}: {resp.text[:240]}")
                payload = resp.json()
                if not payload.get("success", False):
                    raise RuntimeError(f"Cloudflare API error: {payload.get('errors')}")
                return [l2_normalize(vec) for vec in payload["result"]["data"]]
            except httpx.TransportError as exc:
                if attempt == self.max_retries - 1:
                    raise
                wait_s = 2.0 ** (attempt + 1)
                print(
                    f"  [cloudflare transport retry] {type(exc).__name__}; sleeping {wait_s:.0f}s",
                    flush=True,
                )
                time.sleep(wait_s)
        raise RuntimeError("Cloudflare embedding request exhausted retries.")

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks in batches and return L2-normalized vectors."""
        if not texts:
            return []
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), self.batch_size):
                vectors.extend(self._embed_batch(client, texts[i : i + self.batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string into a unit-length vector."""
        return self.embed_documents([text])[0]


class GeminiEmbeddings:
    """Google Gemini batchEmbedContents client with MRL truncation & L2 normalization."""

    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        dimensions: int,
        base_url: str,
        batch_size: int = 50,
        max_retries: int = 3,
        timeout: float = 60.0,
    ) -> None:
        """Configure Gemini API key (sent via header), endpoint, MRL dim, and retry limits."""
        if not api_key:
            raise ValueError("EMBEDDING_API_KEY is required for Gemini embeddings.")
        self.api_key = api_key
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = timeout
        self._url = f"{base_url.rstrip('/')}/models/{model_name}:batchEmbedContents"

    def _embed(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Call Gemini batchEmbedContents and L2-normalize truncated MRL vectors."""
        if not texts:
            return []
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                body = {
                    "requests": [
                        {
                            "model": f"models/{self.model_name}",
                            "content": {"parts": [{"text": text}]},
                            "taskType": task_type,
                            "outputDimensionality": self.dimensions,
                        }
                        for text in batch
                    ]
                }
                for attempt in range(self.max_retries):
                    resp = client.post(self._url, headers=headers, json=body)
                    if resp.status_code == 429 and attempt < self.max_retries - 1:
                        time.sleep(62.0)
                        continue
                    if resp.status_code >= 400:
                        raise RuntimeError(f"Gemini HTTP {resp.status_code}: {resp.text[:240]}")
                    data = resp.json()
                    vectors.extend(
                        l2_normalize(item["values"]) for item in data["embeddings"]
                    )
                    break
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with RETRIEVAL_DOCUMENT task type."""
        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query with RETRIEVAL_QUERY task type."""
        return self._embed([text], "RETRIEVAL_QUERY")[0]


class CohereEmbeddings:
    """Cohere v2 REST embedding client (embed-v4.0 / embed-multilingual-v3.0, zero PyTorch)."""

    provider = "cohere"

    def __init__(
        self,
        api_key: str,
        model_name: str,
        dimensions: int,
        base_url: str,
        batch_size: int = 96,
        max_retries: int = 4,
        timeout: float = 60.0,
    ) -> None:
        """Configure Cohere /v2/embed credentials, Matryoshka dimension, batching, and retries."""
        if not api_key or not model_name or not base_url:
            raise ValueError("CohereEmbeddings requires api_key, model_name, and base_url.")
        self.api_key = api_key
        self.model_name = model_name
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.timeout = httpx.Timeout(timeout, connect=10.0, read=45.0)
        self._url = f"{base_url.rstrip('/')}/embed"

    def _embed(self, texts: list[str], input_type: str) -> list[list[float]]:
        """POST batches to Cohere /v2/embed with L2 normalization and 429 backoff."""
        if not texts:
            return []
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        vectors: list[list[float]] = []
        with httpx.Client(timeout=self.timeout) as client:
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                body: dict[str, object] = {
                    "model": self.model_name,
                    "input_type": input_type,
                    "texts": batch,
                    "embedding_types": ["float"],
                    "truncate": "END",
                }
                if self.model_name.startswith("embed-v4"):
                    body["output_dimension"] = self.dimensions
                for attempt in range(self.max_retries):
                    try:
                        resp = client.post(self._url, headers=headers, json=body)
                        if (
                            resp.status_code in {429, 500, 502, 503, 504}
                            and attempt < self.max_retries - 1
                        ):
                            wait_s = 15.0 if resp.status_code == 429 else 2.0 ** (attempt + 1)
                            print(
                                f"  [cohere HTTP {resp.status_code}] retry in {wait_s:.0f}s...",
                                flush=True,
                            )
                            time.sleep(wait_s)
                            continue
                        if resp.status_code >= 400:
                            raise RuntimeError(
                                f"Cohere Embed HTTP {resp.status_code}: {resp.text[:240]}"
                            )
                        data = resp.json()
                        raw_vecs = data["embeddings"]["float"]
                        vectors.extend(l2_normalize(vec) for vec in raw_vecs)
                        break
                    except httpx.TransportError as exc:
                        if attempt == self.max_retries - 1:
                            raise
                        wait_s = 2.0 ** (attempt + 1)
                        print(
                            f"  [cohere embed transport retry] {type(exc).__name__}; "
                            f"sleeping {wait_s:.0f}s",
                            flush=True,
                        )
                        time.sleep(wait_s)
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed document chunks with Cohere search_document input_type."""
        return self._embed(texts, "search_document")

    def embed_queries(self, texts: list[str]) -> list[list[float]]:
        """Batch-embed multiple search queries with Cohere search_query input_type."""
        return self._embed(texts, "search_query")

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string with Cohere search_query input_type."""
        return self._embed([text], "search_query")[0]


def create_embedding_client(
    provider: str | None = None,
    model_name: str | None = None,
    dimensions: int | None = None,
    base_url: str | None = None,
) -> EmbeddingClient:
    """Factory that builds EmbeddingClient strictly from .env (no hardcoded models or URLs)."""
    load_dotenv()
    resolved_provider = (provider or _require_env("EMBEDDING_PROVIDER")).strip().lower()
    resolved_model = (model_name or _require_env("EMBEDDING_MODEL")).strip()
    resolved_dims = (
        dimensions if dimensions is not None else int(_require_env("EMBEDDING_DIMENSIONS"))
    )

    if resolved_provider == "cloudflare":
        resolved_base = (base_url or _require_env("CLOUDFLARE_API_BASE_URL")).strip()
        return CloudflareEmbeddings(
            account_id=_require_env("CLOUDFLARE_ACCOUNT_ID"),
            api_token=_require_env("CLOUDFLARE_API_TOKEN"),
            model_name=resolved_model,
            dimensions=resolved_dims,
            base_url=resolved_base,
        )
    if resolved_provider == "gemini":
        resolved_base = (base_url or _require_env("GEMINI_API_BASE_URL")).strip()
        return GeminiEmbeddings(
            api_key=_require_env("EMBEDDING_API_KEY"),
            model_name=resolved_model,
            dimensions=resolved_dims,
            base_url=resolved_base,
        )
    if resolved_provider == "cohere":
        resolved_base = (base_url or _require_env("COHERE_API_BASE_URL")).strip()
        api_key = (
            os.getenv("EMBEDDING_API_KEY", "").strip()
            or os.getenv("COHERE_API_KEY", "").strip()
            or os.getenv("RERANKER_API_KEY", "").strip()
        )
        if not api_key:
            raise ValueError("Missing EMBEDDING_API_KEY / COHERE_API_KEY for Cohere embeddings.")
        return CohereEmbeddings(
            api_key=api_key,
            model_name=resolved_model,
            dimensions=resolved_dims,
            base_url=resolved_base,
        )
    raise ValueError(f"Unsupported EMBEDDING_PROVIDER: {resolved_provider!r}")
