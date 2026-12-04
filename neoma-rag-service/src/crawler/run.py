"""crawler/run.py - CLI entry point wiring config, sitemap, robots, and fetcher."""

import argparse
import asyncio
import logging
from collections import Counter
from pathlib import Path

import httpx

from crawler.config import DEFAULT_SOURCES_PATH, SourcesConfig, load_sources
from crawler.fetcher import CrawlSummary, fetch_targets
from crawler.public_pdfs import discover_pdf_targets
from crawler.robots import RobotsGuard
from crawler.sitemap import parse_sitemap_xml, select_targets

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for dry-runs, single-slice crawls, and dev limits."""
    parser = argparse.ArgumentParser(description="NEOMA polite sitemap crawler")
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_SOURCES_PATH,
        help="Path to sources.yaml",
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw"),
        help="Directory where raw HTML files and manifests are saved",
    )
    parser.add_argument(
        "--slice",
        dest="slice_id",
        default=None,
        help="Crawl only one slice id (e.g. programs, about_campuses, students)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap total pages to process (useful for fast smoke tests)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Parse and filter sitemap targets without fetching any pages",
    )
    parser.add_argument(
        "--refresh-sitemap",
        action="store_true",
        help="Re-download sitemap.xml even if a local cached copy exists",
    )
    return parser.parse_args(argv)


async def load_sitemap_bytes(
    config: SourcesConfig,
    cache_path: Path,
    client: httpx.AsyncClient,
    refresh: bool = False,
) -> bytes:
    """Return sitemap.xml bytes from local cache, downloading and caching if needed.

    Purpose: avoids repeatedly hitting NEOMA's server for a 2 MB sitemap during dev.
    """
    if cache_path.exists() and not refresh:
        logger.info("Using cached sitemap: %s", cache_path)
        return cache_path.read_bytes()

    logger.info("Downloading sitemap: %s", config.crawler.sitemap_url)
    response = await client.get(config.crawler.sitemap_url)
    response.raise_for_status()
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_bytes(response.content)
    return response.content


async def run_crawler(args: argparse.Namespace) -> CrawlSummary:
    """Orchestrate the end-to-end crawl pipeline from sources.yaml to data/raw."""
    config = load_sources(args.config)
    sitemap_cache = args.raw_dir / "_sitemap.xml"

    async with httpx.AsyncClient(
        headers={"User-Agent": config.crawler.user_agent},
        follow_redirects=True,
        timeout=30.0,
    ) as client:
        if args.slice_id == "public_pdfs":
            targets = discover_pdf_targets(config, args.raw_dir)
        else:
            xml_bytes = await load_sitemap_bytes(
                config, sitemap_cache, client, refresh=args.refresh_sitemap
            )
            entries = parse_sitemap_xml(xml_bytes)
            targets = select_targets(entries, config, slice_id=args.slice_id)

        if args.limit is not None:
            targets = targets[: args.limit]

        counts = Counter(t.slice_id for t in targets)
        logger.info("Matched %d targets across slices: %s", len(targets), dict(counts))

        if args.dry_run:
            for target in targets[:10]:
                print(f"[DRY-RUN] ({target.slice_id}/{target.lang}) {target.url}")
            return CrawlSummary(skipped=len(targets))

        robots = RobotsGuard(
            user_agent=config.crawler.user_agent,
            default_delay=config.crawler.crawl_delay_seconds,
            respect_robots=config.crawler.respect_robots_txt,
        )
        summary = await fetch_targets(
            targets=targets,
            config=config,
            robots=robots,
            raw_dir=args.raw_dir,
            client=client,
        )
        logger.info("Crawl finished: %s", summary.model_dump())
        return summary


def main() -> None:
    """CLI entry point invoked via `python -m crawler.run`."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    asyncio.run(run_crawler(parse_args()))


if __name__ == "__main__":
    main()
