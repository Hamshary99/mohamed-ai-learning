"""crawler/sitemap.py - Pure XML parsing and URL filtering (no HTTP requests)."""

import xml.etree.ElementTree as ET
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from crawler.config import SourcesConfig

SITEMAP_NS = {
    "sm": "http://www.sitemaps.org/schemas/sitemap/0.9",
    "xhtml": "http://www.w3.org/1999/xhtml",
}


class SitemapEntry(BaseModel):
    """Raw URL record extracted from a sitemap.xml <url> entry."""

    url: str
    lastmod: str | None = None
    hreflang_alternates: dict[str, str] = Field(default_factory=dict)


class CrawlTarget(SitemapEntry):
    """Filtered, crawl-ready target enriched with slice metadata and language."""

    slice_id: str
    source_type: str
    doc_type: str
    lang: str
    priority: int


def parse_sitemap_xml(xml_bytes: bytes) -> list[SitemapEntry]:
    """Parse raw sitemap.xml bytes into structured SitemapEntry records.

    Extracts each <loc>, optional <lastmod> timestamp, and <xhtml:link> hreflang
    alternates so downstream steps can deduplicate and link FR/EN page pairs.
    """
    root = ET.fromstring(xml_bytes)
    entries: list[SitemapEntry] = []

    for url_node in root.findall("sm:url", SITEMAP_NS):
        loc = url_node.findtext("sm:loc", default="", namespaces=SITEMAP_NS).strip()
        if not loc:
            continue

        lastmod = url_node.findtext("sm:lastmod", default=None, namespaces=SITEMAP_NS)
        alternates: dict[str, str] = {}
        for link in url_node.findall("xhtml:link", SITEMAP_NS):
            hreflang = link.attrib.get("hreflang")
            href = link.attrib.get("href")
            if hreflang and href:
                alternates[hreflang] = href

        entries.append(
            SitemapEntry(url=loc, lastmod=lastmod, hreflang_alternates=alternates)
        )

    return entries


def select_targets(
    entries: list[SitemapEntry],
    config: SourcesConfig,
    slice_id: str | None = None,
) -> list[CrawlTarget]:
    """Filter sitemap entries against sources.yaml rules and attach slice metadata.

    Enforces allowed_hosts, drops global_excludes, matches each slice's include_patterns
    in priority order, caps results at max_pages, and prevents duplicate URLs across slices.
    """
    if slice_id is not None:
        slices = [config.get_slice(slice_id)]
    else:
        sitemap_slices = [s for s in config.slices if s.discovery == "sitemap"]
        slices = sorted(sitemap_slices, key=lambda s: s.priority)

    allowed_hosts = set(config.crawler.allowed_hosts)
    seen_urls: set[str] = set()
    targets: list[CrawlTarget] = []

    for slice_cfg in slices:
        count = 0
        for entry in entries:
            if count >= slice_cfg.max_pages:
                break
            if entry.url in seen_urls:
                continue

            parsed = urlparse(entry.url)
            host = parsed.netloc
            path = parsed.path

            if host not in allowed_hosts:
                continue
            if any(path.startswith(ex) for ex in config.global_excludes):
                continue
            if not any(path.startswith(inc) for inc in slice_cfg.include_patterns):
                continue

            lang = config.crawler.language_by_host.get(host, "unknown")
            targets.append(
                CrawlTarget(
                    url=entry.url,
                    lastmod=entry.lastmod,
                    hreflang_alternates=entry.hreflang_alternates,
                    slice_id=slice_cfg.id,
                    source_type=slice_cfg.source_type,
                    doc_type=slice_cfg.doc_type,
                    lang=lang,
                    priority=slice_cfg.priority,
                )
            )
            seen_urls.add(entry.url)
            count += 1

    return targets
