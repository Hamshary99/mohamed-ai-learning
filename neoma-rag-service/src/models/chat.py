"""models/chat.py - Step 12 chat model Factory with automatic fallbacks + token logging.

Wiring (Express analogy: a small "provider adapter" layer behind one interface):
  Input:  system prompt + user prompt (str)
  Action: try PRIMARY_CHAT -> FALLBACK_CHAT -> FAST_ROUTER in order; skip a provider on
          429 / 5xx / timeout / bad key; log tokens + latency for every successful call
  Output: ChatResponse(text, provider, model, tokens, latency, attempts)

Zero SDK bloat: Gemini uses its native REST API, Mistral + OpenRouter share one
OpenAI-compatible adapter, all via plain httpx. Fallbacks are for the CHAT model only
(embeddings never fall back, because two embedding models = two vector spaces).
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import httpx
from dotenv import load_dotenv

logger = logging.getLogger("neoma.chat")


def _resolve_provider_base_url(provider: str, role_prefix: str = "") -> str:
    """Read a provider's API base URL from .env ({ROLE}_BASE_URL or {PROVIDER}_API_BASE_URL)."""
    if role_prefix:
        override = os.getenv(f"{role_prefix}_BASE_URL", "").strip()
        if override:
            return override.rstrip("/")
    env_var = f"{provider.upper()}_API_BASE_URL"
    base_url = os.getenv(env_var, "").strip()
    if not base_url:
        raise ValueError(f"Missing {env_var} in .env for provider {provider!r}.")
    return base_url.rstrip("/")


class ChatProviderError(RuntimeError):
    """Raised when one provider fails; the fallback wrapper catches it and tries the next."""

    def __init__(self, provider: str, model: str, reason: str, status: int | None = None):
        super().__init__(f"{provider}/{model} failed: {reason}")
        self.provider = provider
        self.model = model
        self.reason = reason
        self.status = status


@dataclass(frozen=True)
class ChatResponse:
    """Normalized answer returned by every provider (same shape regardless of vendor)."""

    text: str
    provider: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    attempts: list[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        """Prompt + completion tokens billed for this call."""
        return self.prompt_tokens + self.completion_tokens


class ChatModel(Protocol):
    """Strategy interface: every provider adapter exposes the same generate() call."""

    provider: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        """Send one system + user prompt pair and return a normalized ChatResponse."""
        ...


def _raise_for_provider(resp: httpx.Response, provider: str, model: str) -> None:
    """Convert any HTTP error into a ChatProviderError with a short, key-free reason."""
    if resp.status_code < 400:
        return
    # Keep the body short and never include headers (they hold the API key).
    raise ChatProviderError(provider, model, resp.text[:200], status=resp.status_code)


class GeminiChat:
    """Google Gemini adapter using the native generateContent REST endpoint."""

    provider = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str,
        base_url: str,
        temperature: float = 0.1,
        max_output_tokens: int = 1024,
        timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Store credentials, base URL, and generation settings (transport injectable for tests)."""
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_output_tokens = max_output_tokens
        self.timeout = timeout
        self.transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        """Call Gemini generateContent and map its usageMetadata to our token fields."""
        url = f"{self.base_url}/models/{self.model}:generateContent"
        # API key goes in a header (not ?key=) so it never leaks into error URLs/logs.
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.post(url, headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise ChatProviderError(self.provider, self.model, type(exc).__name__) from exc
        _raise_for_provider(resp, self.provider, self.model)

        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise ChatProviderError(self.provider, self.model, "empty candidates (blocked?)")
        parts = candidates[0].get("content", {}).get("parts", [])
        # Skip internal reasoning parts (`thought: true`) so only the final answer is returned.
        text = "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()
        if not text:
            raise ChatProviderError(self.provider, self.model, "empty text in response")

        usage = data.get("usageMetadata", {})
        return ChatResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=int(usage.get("promptTokenCount", 0)),
            completion_tokens=int(usage.get("candidatesTokenCount", 0)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        """Stream Gemini tokens via :streamGenerateContent?alt=sse and invoke on_token live."""
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse"
        headers = {"x-goog-api-key": self.api_key, "Content-Type": "application/json"}
        body = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_output_tokens,
            },
        }
        t0 = time.perf_counter()
        pieces: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        try:
            with (
                httpx.Client(timeout=self.timeout, transport=self.transport) as client,
                client.stream("POST", url, headers=headers, json=body) as resp,
            ):
                if resp.status_code >= 400:
                    resp.read()
                    _raise_for_provider(resp, self.provider, self.model)
                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str or payload_str == "[DONE]":
                        continue
                    try:
                        data = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    usage = data.get("usageMetadata") or {}
                    if usage:
                        prompt_tokens = int(usage.get("promptTokenCount", prompt_tokens))
                        completion_tokens = int(
                            usage.get("candidatesTokenCount", completion_tokens)
                        )
                    candidates = data.get("candidates") or []
                    if not candidates:
                        continue
                    parts = candidates[0].get("content", {}).get("parts", [])
                    for part in parts:
                        if part.get("thought"):
                            continue
                        delta = part.get("text", "")
                        if delta:
                            pieces.append(delta)
                            if on_token is not None:
                                on_token(delta)
        except httpx.HTTPError as exc:
            raise ChatProviderError(self.provider, self.model, type(exc).__name__) from exc

        text = "".join(pieces).strip()
        if not text:
            raise ChatProviderError(self.provider, self.model, "empty text in stream")
        return ChatResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )


class OpenAICompatibleChat:
    """One adapter for every OpenAI-style /chat/completions API (Mistral, OpenRouter, ...)."""

    def __init__(
        self,
        provider: str,
        api_key: str,
        model: str,
        base_url: str,
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout: float = 45.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Store provider name, base URL, credentials and generation settings."""
        self.provider = provider
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.transport = transport

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        """Call /chat/completions and map OpenAI-style usage to our token fields."""
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                resp = client.post(f"{self.base_url}/chat/completions", headers=headers, json=body)
        except httpx.HTTPError as exc:
            raise ChatProviderError(self.provider, self.model, type(exc).__name__) from exc
        _raise_for_provider(resp, self.provider, self.model)

        data = resp.json()
        choices = data.get("choices") or []
        text = ((choices[0].get("message") or {}).get("content") or "").strip() if choices else ""
        if not text:
            raise ChatProviderError(self.provider, self.model, "empty text in response")

        usage = data.get("usage") or {}
        return ChatResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        """Stream OpenAI-compatible /chat/completions SSE deltas and invoke on_token live."""
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"}
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "stream": True,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        t0 = time.perf_counter()
        pieces: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        try:
            with (
                httpx.Client(timeout=self.timeout, transport=self.transport) as client,
                client.stream(
                    "POST", f"{self.base_url}/chat/completions", headers=headers, json=body
                ) as resp,
            ):
                if resp.status_code >= 400:
                    resp.read()
                    _raise_for_provider(resp, self.provider, self.model)

                content_type = resp.headers.get("content-type", "").lower()
                if "application/json" in content_type:
                    resp.read()
                    data = resp.json()
                    choices = data.get("choices") or []
                    text = (
                        ((choices[0].get("message") or {}).get("content") or "").strip()
                        if choices
                        else ""
                    )
                    if not text:
                        raise ChatProviderError(self.provider, self.model, "empty text in response")
                    if on_token is not None:
                        on_token(text)
                    usage = data.get("usage") or {}
                    return ChatResponse(
                        text=text,
                        provider=self.provider,
                        model=self.model,
                        prompt_tokens=int(usage.get("prompt_tokens", 0)),
                        completion_tokens=int(usage.get("completion_tokens", 0)),
                        latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                    )

                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    if not payload_str:
                        continue
                    try:
                        data = json.loads(payload_str)
                    except json.JSONDecodeError:
                        continue
                    usage = data.get("usage") or {}
                    if usage:
                        prompt_tokens = int(usage.get("prompt_tokens", prompt_tokens))
                        completion_tokens = int(usage.get("completion_tokens", completion_tokens))
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = (choices[0].get("delta") or {}).get("content") or ""
                    if delta:
                        pieces.append(delta)
                        if on_token is not None:
                            on_token(delta)
        except httpx.HTTPError as exc:
            raise ChatProviderError(self.provider, self.model, type(exc).__name__) from exc

        text = "".join(pieces).strip()
        if not text:
            raise ChatProviderError(self.provider, self.model, "empty text in stream")
        return ChatResponse(
            text=text,
            provider=self.provider,
            model=self.model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )


class TokenUsageLogger:
    """Append one JSON line per LLM call (tokens, latency, provider) for cost tracking."""

    def __init__(self, path: Path | None) -> None:
        self.path = path

    def log(self, response: ChatResponse, role: str) -> None:
        """Write the call to the Python logger and (optionally) to a JSONL file."""
        logger.info(
            "chat role=%s provider=%s model=%s prompt=%d completion=%d latency_ms=%.1f",
            role,
            response.provider,
            response.model,
            response.prompt_tokens,
            response.completion_tokens,
            response.latency_ms,
        )
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "ts": time.time(),
            "role": role,
            "provider": response.provider,
            "model": response.model,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "latency_ms": response.latency_ms,
            "attempts": response.attempts,
        }
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")


class FallbackChat:
    """Try each (role, ChatModel) in order until one succeeds (like LangChain with_fallbacks)."""

    def __init__(
        self,
        models: list[tuple[str, ChatModel]],
        usage_logger: TokenUsageLogger | None = None,
    ) -> None:
        """Keep the ordered provider chain; at least one model is required."""
        if not models:
            raise ValueError("FallbackChat needs at least one configured chat model.")
        self.models = models
        self.usage_logger = usage_logger or TokenUsageLogger(None)

    @property
    def provider(self) -> str:
        return self.models[0][1].provider

    @property
    def model(self) -> str:
        return self.models[0][1].model

    def generate(self, system_prompt: str, user_prompt: str) -> ChatResponse:
        """Walk the chain; record every failed attempt so the caller can see what happened."""
        attempts: list[str] = []
        for role, chat_model in self.models:
            try:
                response = chat_model.generate(system_prompt, user_prompt)
            except ChatProviderError as exc:
                # Any provider failure (rate limit, outage, bad/missing billing) -> next model.
                status = f"HTTP {exc.status}" if exc.status else exc.reason
                attempts.append(f"{role}:{exc.provider}/{exc.model} FAILED ({status})")
                logger.warning("chat fallback: %s", attempts[-1])
                continue

            attempts.append(f"{role}:{response.provider}/{response.model} OK")
            # Rebuild the frozen dataclass with the full attempt history attached.
            final = ChatResponse(
                text=response.text,
                provider=response.provider,
                model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_ms=response.latency_ms,
                attempts=attempts,
            )
            self.usage_logger.log(final, role=role)
            return final

        raise ChatProviderError("fallback-chain", "all", " | ".join(attempts))

    def stream_generate(
        self,
        system_prompt: str,
        user_prompt: str,
        on_token: Callable[[str], None] | None = None,
    ) -> ChatResponse:
        """Stream from the first healthy provider; fail over cleanly if a provider fails early."""
        attempts: list[str] = []
        for role, chat_model in self.models:
            emitted_any = False

            def _emit(delta: str) -> None:
                nonlocal emitted_any
                if delta:
                    emitted_any = True
                    if on_token is not None:
                        on_token(delta)

            try:
                stream_fn = getattr(chat_model, "stream_generate", None)
                if callable(stream_fn):
                    response = stream_fn(system_prompt, user_prompt, on_token=_emit)
                else:
                    response = chat_model.generate(system_prompt, user_prompt)
                    if response.text:
                        _emit(response.text)
            except ChatProviderError as exc:
                status = f"HTTP {exc.status}" if exc.status else exc.reason
                attempts.append(f"{role}:{exc.provider}/{exc.model} FAILED ({status})")
                logger.warning("chat stream fallback: %s", attempts[-1])
                if emitted_any:
                    # Do not splice a second provider's text onto an already half-streamed reply.
                    raise
                continue

            attempts.append(f"{role}:{response.provider}/{response.model} OK")
            final = ChatResponse(
                text=response.text,
                provider=response.provider,
                model=response.model,
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                latency_ms=response.latency_ms,
                attempts=attempts,
            )
            self.usage_logger.log(final, role=role)
            return final

        raise ChatProviderError("fallback-chain", "all", " | ".join(attempts))


def create_chat_model(
    role: str,
    transport: httpx.BaseTransport | None = None,
) -> ChatModel | None:
    """Factory: build one ChatModel from {ROLE}_PROVIDER/_MODEL/_API_KEY, or None if no key."""
    load_dotenv()
    prefix = role.upper()
    provider = os.getenv(f"{prefix}_PROVIDER", "").strip().lower()
    model = os.getenv(f"{prefix}_MODEL", "").strip()
    api_key = os.getenv(f"{prefix}_API_KEY", "").strip()

    # Cloudflare Workers AI exposes an OpenAI-compatible /ai/v1/chat/completions endpoint
    # using CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN (renews daily at 10,000 free Neurons).
    if provider == "cloudflare":
        account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID", "").strip()
        token = api_key or os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
        if not account_id or not token or not model:
            return None
        cf_base = _resolve_provider_base_url("cloudflare", prefix)
        return OpenAICompatibleChat(
            provider="cloudflare",
            api_key=token,
            model=model,
            base_url=f"{cf_base}/accounts/{account_id}/ai/v1",
            transport=transport,
        )

    # A missing key simply removes this role from the chain (that's how we "disable" a provider).
    if not provider or not model or not api_key:
        return None

    base_url = _resolve_provider_base_url(provider, prefix)
    if provider == "gemini":
        return GeminiChat(api_key=api_key, model=model, base_url=base_url, transport=transport)
    return OpenAICompatibleChat(
        provider=provider,
        api_key=api_key,
        model=model,
        base_url=base_url,
        transport=transport,
    )


def create_chat_with_fallbacks(
    roles: tuple[str, ...] = ("PRIMARY_CHAT", "FALLBACK_CHAT", "FAST_ROUTER"),
    skip_roles: tuple[str, ...] = (),
    transport: httpx.BaseTransport | None = None,
) -> FallbackChat:
    """Build the full Primary -> Fallback -> Fast Router chain from .env (skips roles w/o keys)."""
    load_dotenv()
    chain: list[tuple[str, ChatModel]] = []
    for role in roles:
        if role in skip_roles:
            continue
        chat_model = create_chat_model(role, transport=transport)
        if chat_model is not None:
            chain.append((role, chat_model))

    log_path_raw = os.getenv("TOKEN_LOG_PATH", "data/logs/token_usage.jsonl").strip()
    usage_logger = TokenUsageLogger(Path(log_path_raw) if log_path_raw else None)
    return FallbackChat(chain, usage_logger=usage_logger)
