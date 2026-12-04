"""crawler/public_pdfs.py - Discover public PDF links from saved raw HTML pages."""

import re
from pathlib import Path
from urllib.parse import urljoin, urlparse

from crawler.config import SourcesConfig
from crawler.fetcher import load_manifest
from crawler.sitemap import CrawlTarget

PDF_HREF_RE = re.compile(r'href=["\']([^"\']+\.pdf(?:\?[^"\']*)?)["\']', re.IGNORECASE)

def extract_pdf_urls(html_text: str, page_url: str) -> list[str]:
    """Extract unique absolute PDF URLs linked inside a single raw HTML document.

    Idea: regex finds every href ending in .pdf, and urljoin() resolves relative
    Drupal paths (like /sites/default/files/doc.pdf) against the page's base URL.
    """
    seen: set[str] = set()
    urls: list[str] = []

    for match in PDF_HREF_RE.findall(html_text):
        full_url = urljoin(page_url, match.strip()).split("#")[0]
        if full_url not in seen:
            seen.add(full_url)
            urls.append(full_url)

    return urls

def discover_pdf_targets(config: SourcesConfig, raw_dir: Path) -> list[CrawlTarget]:
    """Scan saved parent-slice HTML pages and return filtered PDF CrawlTargets.

    Purpose: builds targets for the `public_pdfs` slice (which aren't listed in
    sitemap.xml) while respecting allowed_hosts, include_patterns, extensions,
    and max_pages from sources.yaml.
    """
    slice_cfg = config.get_slice("public_pdfs")
    allowed_hosts = set(config.crawler.allowed_hosts)
    extensions = tuple(ext.lower() for ext in slice_cfg.file_extensions)

    seen_urls: set[str] = set()
    targets: list[CrawlTarget] = []

    for parent_slice in slice_cfg.parent_slices:
        manifest_path = raw_dir / parent_slice / "manifest.jsonl"
        records = load_manifest(manifest_path)

        for page_url, record in records.items():
            raw_path = raw_dir / record["raw_path"]
            if not raw_path.exists():
                continue

            html_text = raw_path.read_text(encoding="utf-8", errors="ignore")
            for pdf_url in extract_pdf_urls(html_text, page_url):
                if len(targets) >= slice_cfg.max_pages:
                    return targets
                if pdf_url in seen_urls:
                    continue

                parsed = urlparse(pdf_url)
                host = parsed.netloc
                path = parsed.path

                if host not in allowed_hosts:
                    continue
                if not any(path.startswith(inc) for inc in slice_cfg.include_patterns):
                    continue
                if extensions and not path.lower().endswith(extensions):
                    continue

                lang = config.crawler.language_by_host.get(host, record.get("lang", "unknown"))
                targets.append(
                    CrawlTarget(
                        url=pdf_url,
                        lastmod=record.get("lastmod"),
                        slice_id=slice_cfg.id,
                        source_type=slice_cfg.source_type,
                        doc_type=slice_cfg.doc_type,
                        lang=lang,
                        priority=slice_cfg.priority,
                    )
                )
                seen_urls.add(pdf_url)

    return targets