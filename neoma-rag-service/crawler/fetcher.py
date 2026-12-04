"""crawler/fetcher.py - Polite async page fetcher and raw HTML/manifest writer."""

import asyncio
import hashlib
import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel

from crawler.config import SourcesConfig
from crawler.robots import RobotsGuard
from crawler.sitemap import CrawlTarget

logger = logging.getLogger(__name__)

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}


class CrawlSummary(BaseModel):
    """Counters summarizing the outcome of a crawl run."""

    fetched: int = 0
    skipped: int = 0
    disallowed: int = 0
    failed: int = 0


class GlobalThrottler:
    """Async rate limiter that enforces a minimum gap between HTTP requests.

    Idea: an asyncio.Lock serializes wait checks across all hosts sharing the same
    backend (neoma-bs.fr and neoma-bs.com) so Crawl-delay is never violated.
    """

    def __init__(self, delay_seconds: float) -> None:
        self.delay_seconds = delay_seconds
        self._lock = asyncio.Lock()
        self._last_request_at: float | None = None

    async def wait(self, min_delay: float | None = None) -> None:
        """Pause if needed until enough time has passed since the previous request."""
        effective_delay = max(self.delay_seconds, min_delay or 0.0)
        async with self._lock:
            if self._last_request_at is not None and effective_delay > 0:
                elapsed = time.monotonic() - self._last_request_at
                remaining = effective_delay - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
            self._last_request_at = time.monotonic()


def build_raw_filename(target: CrawlTarget, extension: str = "html") -> str:
    """Build a deterministic, Windows-safe filename from a target URL.

    Combines language, a sanitized URL slug, and a short SHA-256 hash so filenames
    stay readable, avoid illegal path characters, and never collide.
    """
    path = urlparse(target.url).path.strip("/") or "index"
    raw_slug = path.split("/")[-1]
    safe_slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", raw_slug).strip("-")[:60] or "page"
    short_hash = hashlib.sha256(target.url.encode("utf-8")).hexdigest()[:8]
    return f"{target.lang}_{safe_slug}_{short_hash}.{extension}"


def load_manifest(manifest_path: Path) -> dict[str, dict[str, Any]]:
    """Read an existing manifest.jsonl into a URL -> latest record lookup table.

    Purpose: lets the fetcher skip already-downloaded pages whose lastmod has not
    changed, making re-runs and interrupted crawls resume instantly.
    """
    records: dict[str, dict[str, Any]] = {}
    if not manifest_path.exists():
        return records

    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        url = record.get("url")
        if url:
            records[url] = record
    return records


def _is_unchanged(
    target: CrawlTarget,
    existing_records: dict[str, dict[str, Any]],
    raw_dir: Path,
) -> bool:
    """Return True when a target was already fetched with the same lastmod and exists on disk."""
    previous = existing_records.get(target.url)
    if previous is None or previous.get("status_code") != 200:
        return False
    if target.lastmod is None or previous.get("lastmod") != target.lastmod:
        return False

    saved_path = raw_dir / previous["raw_path"]
    return saved_path.exists()


async def fetch_with_retries(
    client: httpx.AsyncClient,
    url: str,
    throttler: GlobalThrottler,
    min_delay: float,
    max_retries: int = 3,
) -> httpx.Response:
    """Perform a throttled GET request with retries for transient 429/5xx or network errors.

    Client errors like 403/404 are returned immediately without retrying.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries):
        await throttler.wait(min_delay=min_delay)
        try:
            response = await client.get(url)
            if response.status_code not in RETRYABLE_STATUS_CODES:
                return response
            if attempt == max_retries - 1:
                return response
            logger.warning(
                "Retryable HTTP %s for %s (attempt %d)",
                response.status_code,
                url,
                attempt + 1,
            )
        except httpx.HTTPError as exc:
            last_error = exc
            if attempt == max_retries - 1:
                raise
            logger.warning("Network error for %s (attempt %d): %s", url, attempt + 1, exc)

        await asyncio.sleep(min(2**attempt, 10))

    raise RuntimeError(f"Failed to fetch {url}: {last_error}")


async def fetch_targets(
    targets: list[CrawlTarget],
    config: SourcesConfig,
    robots: RobotsGuard,
    raw_dir: Path,
    client: httpx.AsyncClient | None = None,
    delay_override: float | None = None,
) -> CrawlSummary:
    """Fetch all targets politely, saving raw files and appending metadata to manifest.jsonl.

    Each slice writes to raw_dir/<slice_id>/ and flushes manifest.jsonl after every page
    so progress is preserved if the crawl is stopped early.
    """
    summary = CrawlSummary()
    base_delay = config.crawler.crawl_delay_seconds if delay_override is None else delay_override
    throttler = GlobalThrottler(delay_seconds=base_delay)

    manifests_by_slice: dict[str, dict[str, dict[str, Any]]] = {}
    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        headers={"User-Agent": config.crawler.user_agent},
        follow_redirects=True,
        timeout=30.0,
    )

    try:
        for target in targets:
            slice_dir = raw_dir / target.slice_id
            slice_dir.mkdir(parents=True, exist_ok=True)
            manifest_path = slice_dir / "manifest.jsonl"

            if target.slice_id not in manifests_by_slice:
                manifests_by_slice[target.slice_id] = load_manifest(manifest_path)
            existing = manifests_by_slice[target.slice_id]

            if _is_unchanged(target, existing, raw_dir):
                summary.skipped += 1
                continue

            host = urlparse(target.url).netloc
            await robots.ensure_loaded(host, active_client)
            if not robots.can_fetch(target.url):
                logger.info("Disallowed by robots.txt: %s", target.url)
                summary.disallowed += 1
                continue

            min_delay = base_delay if delay_override is not None else robots.effective_delay(host)
            try:
                response = await fetch_with_retries(
                    active_client, target.url, throttler, min_delay=min_delay
                )
            except httpx.HTTPError as exc:
                logger.error("Failed to fetch %s: %s", target.url, exc)
                summary.failed += 1
                continue

            if response.status_code != 200:
                logger.warning("Skipping %s (HTTP %s)", target.url, response.status_code)
                summary.failed += 1
                continue

            raw_bytes = response.content
            ext = "pdf" if urlparse(target.url).path.lower().endswith(".pdf") else "html"
            filename = build_raw_filename(target, extension=ext)
            file_path = slice_dir / filename
            file_path.write_bytes(raw_bytes)

            record = {
                "url": target.url,
                "slice_id": target.slice_id,
                "source_type": target.source_type,
                "doc_type": target.doc_type,
                "lang": target.lang,
                "lastmod": target.lastmod,
                "scraped_at": datetime.now(UTC).isoformat(),
                "status_code": response.status_code,
                "content_hash": hashlib.sha256(raw_bytes).hexdigest(),
                "hreflang_alternates": target.hreflang_alternates,
                "raw_path": file_path.relative_to(raw_dir).as_posix(),
            }
            with manifest_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()

            existing[target.url] = record
            summary.fetched += 1
            logger.info("Saved [%s] %s -> %s", target.slice_id, target.url, record["raw_path"])
    finally:
        if owns_client:
            await active_client.aclose()

    return summary
