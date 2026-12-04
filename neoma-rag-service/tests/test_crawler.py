import asyncio
import json
import time
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from crawler.config import SourcesConfig, load_sources
from crawler.fetcher import GlobalThrottler, build_raw_filename, fetch_targets, load_manifest
from crawler.public_pdfs import discover_pdf_targets, extract_pdf_urls
from crawler.robots import RobotsGuard
from crawler.sitemap import CrawlTarget, SitemapEntry, parse_sitemap_xml, select_targets

SAMPLE_SITEMAP_XML = b"""<?xml version="1.0" encoding="UTF-8"?>
<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9"
        xmlns:xhtml="http://www.w3.org/1999/xhtml">
  <url>
    <loc>https://neoma-bs.com/programmes/master-management</loc>
    <lastmod>2026-11-20T10:00:00+01:00</lastmod>
    <xhtml:link rel="alternate" hreflang="fr" href="https://neoma-bs.fr/formations/master-management"/>
    <xhtml:link rel="alternate" hreflang="en" href="https://neoma-bs.com/programmes/master-management"/>
  </url>
  <url>
    <loc>https://neoma-bs.fr/formations/master-management</loc>
    <lastmod>2026-11-21T10:00:00+01:00</lastmod>
  </url>
  <url>
    <loc>https://neoma-bs.com/news/some-press-post</loc>
    <lastmod>2026-11-19T10:00:00+01:00</lastmod>
  </url>
  <url>
    <loc>https://neoma-bs.fr/professeurs/jane-doe</loc>
  </url>
  <url>
    <loc>https://evil-site.example/programmes/fake</loc>
  </url>
  <url>
    <loc>https://neoma-bs.com/about-neoma/campuses/reims</loc>
    <lastmod>2026-11-18T10:00:00+01:00</lastmod>
  </url>
  <url>
    <loc>   </loc>
  </url>
</urlset>
"""

SAMPLE_ROBOTS_TXT = """
User-agent: *
Crawl-delay: 20
Disallow: /admin/
Disallow: /user/login
Sitemap: https://neoma-bs.fr/sitemap.xml
"""


def test_load_sources_reads_real_yaml() -> None:
    config = load_sources()

    assert isinstance(config, SourcesConfig)
    assert config.crawler.crawl_delay_seconds == 20
    assert config.crawler.respect_robots_txt is True
    assert config.crawler.language_by_host == {"neoma-bs.fr": "fr", "neoma-bs.com": "en"}
    assert len(config.slices) == 5

    programs = config.get_slice("programs")
    assert programs.doc_type == "program_page"
    assert ".programme-contact-container" in programs.strip_selectors


def test_get_slice_raises_for_unknown_id() -> None:
    config = load_sources()
    with pytest.raises(ValueError, match="Unknown slice"):
        config.get_slice("does_not_exist")


def test_load_sources_rejects_invalid_yaml(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad_sources.yaml"
    bad_yaml.write_text(
        "crawler:\n"
        "  sitemap_url: https://neoma-bs.fr/sitemap.xml\n"
        "  crawl_delay_seconds: -5\n"
        "  user_agent: test\n"
        "  allowed_hosts: [neoma-bs.fr]\n"
        "slices: []\n",
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        load_sources(bad_yaml)


def test_parse_sitemap_xml_extracts_urls_lastmod_and_hreflang() -> None:
    entries = parse_sitemap_xml(SAMPLE_SITEMAP_XML)

    assert len(entries) == 6
    first = entries[0]
    assert first.url == "https://neoma-bs.com/programmes/master-management"
    assert first.lastmod == "2026-11-20T10:00:00+01:00"
    assert first.hreflang_alternates["fr"] == "https://neoma-bs.fr/formations/master-management"


def test_select_targets_filters_excludes_and_sets_metadata() -> None:
    config = load_sources()
    entries = parse_sitemap_xml(SAMPLE_SITEMAP_XML)

    targets = select_targets(entries, config)
    urls = [t.url for t in targets]

    assert urls == [
        "https://neoma-bs.com/programmes/master-management",
        "https://neoma-bs.fr/formations/master-management",
        "https://neoma-bs.com/about-neoma/campuses/reims",
    ]
    assert targets[0].lang == "en"
    assert targets[0].doc_type == "program_page"
    assert targets[1].lang == "fr"
    assert targets[2].slice_id == "about_campuses"


def test_select_targets_single_slice_and_max_pages() -> None:
    config = load_sources()
    config.get_slice("programs").max_pages = 1
    entries = [
        SitemapEntry(url="https://neoma-bs.com/programmes/a"),
        SitemapEntry(url="https://neoma-bs.com/programmes/b"),
    ]

    targets = select_targets(entries, config, slice_id="programs")
    assert len(targets) == 1
    assert targets[0].url == "https://neoma-bs.com/programmes/a"


def test_robots_guard_enforces_disallow_and_crawl_delay() -> None:
    guard = RobotsGuard(user_agent="NEOMA-RAG-StudentBot/0.1", default_delay=5.0)
    guard.load_from_text("neoma-bs.com", SAMPLE_ROBOTS_TXT)

    assert guard.can_fetch("https://neoma-bs.com/programmes/master-management") is True
    assert guard.can_fetch("https://neoma-bs.com/admin/dashboard") is False
    assert guard.can_fetch("https://neoma-bs.com/user/login") is False
    assert guard.effective_delay("neoma-bs.com") == 20.0


async def test_global_throttler_spaces_concurrent_calls() -> None:
    throttler = GlobalThrottler(delay_seconds=0.05)
    start = time.monotonic()
    await asyncio.gather(throttler.wait(), throttler.wait(), throttler.wait())
    elapsed = time.monotonic() - start
    assert elapsed >= 0.09


async def test_fetch_targets_saves_files_skips_unchanged_and_handles_errors(
    tmp_path: Path,
) -> None:
    config = load_sources()
    robots = RobotsGuard(user_agent=config.crawler.user_agent, default_delay=0.0)
    robots.load_from_text("neoma-bs.com", SAMPLE_ROBOTS_TXT)

    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if request.url.path.endswith("missing"):
            return httpx.Response(404, text="Not Found")
        return httpx.Response(200, text="<html><h1>Master in Management</h1></html>")

    targets = [
        CrawlTarget(
            url="https://neoma-bs.com/programmes/master-management",
            lastmod="2026-11-20",
            slice_id="programs",
            source_type="official_site",
            doc_type="program_page",
            lang="en",
            priority=1,
        ),
        CrawlTarget(
            url="https://neoma-bs.com/admin/secret",
            lastmod="2026-11-20",
            slice_id="programs",
            source_type="official_site",
            doc_type="program_page",
            lang="en",
            priority=1,
        ),
        CrawlTarget(
            url="https://neoma-bs.com/programmes/missing",
            lastmod="2026-11-20",
            slice_id="programs",
            source_type="official_site",
            doc_type="program_page",
            lang="en",
            priority=1,
        ),
    ]

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        first_run = await fetch_targets(
            targets=targets,
            config=config,
            robots=robots,
            raw_dir=tmp_path,
            client=client,
            delay_override=0.0,
        )
        assert first_run.fetched == 1
        assert first_run.disallowed == 1
        assert first_run.failed == 1
        assert len(calls) == 2

        manifest_path = tmp_path / "programs" / "manifest.jsonl"
        manifest = load_manifest(manifest_path)
        saved_record = manifest["https://neoma-bs.com/programmes/master-management"]
        assert (tmp_path / saved_record["raw_path"]).exists()
        assert saved_record["lang"] == "en"
        assert saved_record["doc_type"] == "program_page"
        assert len(saved_record["content_hash"]) == 64

        # Second run with identical lastmod skips the already-saved page
        calls.clear()
        second_run = await fetch_targets(
            targets=[targets[0]],
            config=config,
            robots=robots,
            raw_dir=tmp_path,
            client=client,
            delay_override=0.0,
        )
        assert second_run.skipped == 1
        assert second_run.fetched == 0
        assert calls == []

        # Sanity-check manifest is valid JSONL
        lines = manifest_path.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        assert json.loads(lines[0])["status_code"] == 200


def test_build_raw_filename_is_safe_and_deterministic() -> None:
    target = CrawlTarget(
        url="https://neoma-bs.com/programmes/master-management",
        slice_id="programs",
        source_type="official_site",
        doc_type="program_page",
        lang="en",
        priority=1,
    )
    name = build_raw_filename(target)
    assert name.startswith("en_master-management_")
    assert name.endswith(".html")
    assert name == build_raw_filename(target)


def test_extract_pdf_urls_resolves_relative_and_deduplicates() -> None:
    html = (
        '<a href="/sites/default/files/policy.pdf">Policy</a>'
        '<a href="/sites/default/files/policy.pdf#page=2">Policy p2</a>'
        '<a href="https://external.example/other.pdf">External</a>'
    )
    urls = extract_pdf_urls(html, "https://neoma-bs.com/students/wellness")
    assert urls == [
        "https://neoma-bs.com/sites/default/files/policy.pdf",
        "https://external.example/other.pdf",
    ]


async def test_discover_and_fetch_public_pdfs(tmp_path: Path) -> None:
    config = load_sources()
    students_dir = tmp_path / "students"
    students_dir.mkdir(parents=True)

    html_file = students_dir / "en_wellness_12345678.html"
    html_file.write_text(
        '<a href="/sites/default/files/uploaded_files/procedure.pdf">PDF</a>'
        '<a href="https://evil.example/sites/default/files/bad.pdf">Bad</a>'
        '<a href="/other-folder/ignored.pdf">Ignored</a>',
        encoding="utf-8",
    )
    manifest_record = {
        "url": "https://neoma-bs.com/students/student-support/student-wellness",
        "lang": "en",
        "lastmod": "2026-11-20",
        "raw_path": "students/en_wellness_12345678.html",
    }
    (students_dir / "manifest.jsonl").write_text(
        json.dumps(manifest_record) + "\n", encoding="utf-8"
    )

    targets = discover_pdf_targets(config, tmp_path)
    assert len(targets) == 1
    assert targets[0].url == "https://neoma-bs.com/sites/default/files/uploaded_files/procedure.pdf"
    assert targets[0].slice_id == "public_pdfs"

    robots = RobotsGuard(user_agent=config.crawler.user_agent, default_delay=0.0)
    robots.load_from_text("neoma-bs.com", SAMPLE_ROBOTS_TXT)

    def pdf_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"%PDF-1.4 mock pdf")

    async with httpx.AsyncClient(transport=httpx.MockTransport(pdf_handler)) as client:
        summary = await fetch_targets(
            targets=targets,
            config=config,
            robots=robots,
            raw_dir=tmp_path,
            client=client,
            delay_override=0.0,
        )
    assert summary.fetched == 1
    pdf_manifest = load_manifest(tmp_path / "public_pdfs" / "manifest.jsonl")
    saved = pdf_manifest["https://neoma-bs.com/sites/default/files/uploaded_files/procedure.pdf"]
    assert saved["raw_path"].endswith(".pdf")
    assert (tmp_path / saved["raw_path"]).read_bytes() == b"%PDF-1.4 mock pdf"
