"""ingestion/cleaner.py - Clean raw NEOMA HTML into structured Markdown.

Input:  Raw HTML files from data/raw/<slice_id>/ + sources.yaml cleaning rules.
Output: Clean, deduplicated Markdown text ready for metadata tagging & chunking.

REMOVE (Noise & PII):
- Layout chrome: <nav>, <header>, <footer>, <script>, <style>, <noscript>, <svg>, <iframe>.
- UI boilerplate: .modal, .appointment-modal, .cta-component, .appointment-button-link,
  .contact-us-link, .breadcrumb-container, .sociallist, .social-link, .footer-links-logos.
- GDPR / PII: .programme-contact-container, .contact-component, plus regex scrub for
  personal emails & phone numbers (keep allowed_institutional_emails from sources.yaml).
- Dirty whitespace: HTML entities (&nbsp; -> space), zero-width chars, 3+ blank lines.

KEEP (Structure & Facts):
- Main content inside <main> (verify trafilatura vs <main> + BeautifulSoup on real pages).
- Heading hierarchy (h1-h3 -> # / ## / ###) for Parent-Child chunking.
- Bullet lists (<ul>/<ol>) and tables (<table>) as Markdown (fees, dates, requirements).
- Structured info boxes (e.g. "Practical information": Location, Tuition, Next intake).

QUALITY GUARDS:
- Compute SHA-256 content_hash on cleaned text to drop duplicates (e.g. 301 CSR aliases).
- Flag pages with < 100 cleaned chars so over-cleaning is caught immediately.

STRATEGY BENCHMARK NOTES (tested across all 4 NEOMA slices):
- trafilatura (favor_recall=True after BS4 strip) kept fees/dates and dropped news carousels
  on master-management, BUT dropped all 15 headings on student-wellness (headings=0) and
  dropped <h1> + procedure headings on reims and step-2-visa.
- main_dom (default) preserves 100% of heading hierarchy needed for Parent-Child chunking,
  and stripping .news-area-component / .programme-news-container removes the news carousels.
- trafilatura remains available as an interchangeable fallback strategy for unknown domains.
"""

import argparse
import hashlib
import html
import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import trafilatura
from bs4 import BeautifulSoup, Tag
from pydantic import BaseModel

CleanerStrategy = Literal["trafilatura", "main_dom"]

DEFAULT_REMOVE_TAGS = (
    "script",
    "style",
    "noscript",
    "svg",
    "iframe",
    "nav",
    "header",
    "footer",
)

DEFAULT_REMOVE_SELECTORS = (
    ".modal",
    ".appointment-modal",
    ".cta-component",
    ".appointment-button-link",
    ".contact-us-link",
    ".breadcrumb-container",
    ".sociallist",
    ".social-link",
    ".footer-links-logos",
    ".news-area-component",
    ".programme-news-container",
    ".news-component",
)

EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
PHONE_RE = re.compile(
    r"(?:\+\d{1,3}[\s.-]?(?:\(0\)[\s.-]?)?(?:\d[\s.-]?){7,13}\d"
    r"|\b0[1-9](?:[\s.-]?\d{2}){4}\b)"
)

class CleanResult(BaseModel):
    strategy: CleanerStrategy
    markdown: str
    content_hash: str
    char_count: int
    heading_count: int
    is_too_short: bool


def strip_dom_noise(raw_html: str, extra_selectors: Iterable[str] = ()) -> str:
    soup = BeautifulSoup(raw_html, "lxml")

    for tag in soup.find_all(DEFAULT_REMOVE_TAGS):
        tag.decompose()

    for selector in (*DEFAULT_REMOVE_SELECTORS, *extra_selectors):
        for el in soup.select(selector):
            el.decompose()

    for sup in soup.find_all("sup"):
        sup.unwrap()

    return str(soup)

def _table_to_markdown(table: Tag) -> str:
    """Convert an HTML <table> into a clean pipe-delimited Markdown table."""
    rows: list[list[str]] = []
    for tr in table.find_all("tr"):
        cells = [
            re.sub(r"\s+", " ", cell.get_text(" ", strip=True))
            for cell in tr.find_all(["th", "td"])
        ]
        if any(cells):
            rows.append(cells)

    if not rows:
        return ""

    col_count = max(len(r) for r in rows)
    padded = [r + [""] * (col_count - len(r)) for r in rows]
    lines = [
        "| " + " | ".join(padded[0]) + " |",
        "| " + " | ".join(["---"] * col_count) + " |",
    ]
    for row in padded[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def extract_with_trafilatura(stripped_html: str) -> str:
    extracted = trafilatura.extract(
        stripped_html,
        output_format="markdown",
        include_tables=True,
        include_links=False,
        favor_recall=True,
    )
    return extracted or ""

def extract_with_main_dom(stripped_html: str) -> str:
    soup = BeautifulSoup(stripped_html, "lxml")
    root = soup.find("main") or soup.body or soup

    blocks: list[str] = []
    block_tags = ("h1", "h2", "h3", "h4", "p", "ul", "ol", "table")

    for el in root.find_all(block_tags):
        if el.find_parent(("ul", "ol", "table")) is not None:
            continue
        if el.name in ("h1", "h2", "h3", "h4"):
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if text:
                blocks.append(f"{'#' * int(el.name[1])} {text}")
        elif el.name == "p":
            text = re.sub(r"\s+", " ", el.get_text(" ", strip=True))
            if text:
                blocks.append(text)
        elif el.name in ("ul", "ol"):
            items = [
                "- " + re.sub(r"\s+", " ", li.get_text(" ", strip=True))
                for li in el.find_all("li", recursive=False)
                if li.get_text(strip=True)
            ]
            if items:
                blocks.append("\n".join(items))
        elif el.name == "table":
            md_table = _table_to_markdown(el)
            if md_table:
                blocks.append(md_table)

    return "\n\n".join(blocks)


def normalize_and_scrub_pii(text: str, allowed_emails: Iterable[str] = ()) -> str:
    """Normalize entities/whitespace and redact personal emails and phone numbers.

    Preserves generic institutional emails listed in sources.yaml (e.g. admissions@).
    """
    allowed = {email.lower() for email in allowed_emails}
    cleaned = html.unescape(text)
    cleaned = re.sub(r"</?sup>", "", cleaned)
    cleaned = cleaned.replace("\xa0", " ").replace("\u200b", "")

    def _replace_email(match: re.Match[str]) -> str:
        addr = match.group(0)
        return addr if addr.lower() in allowed else "[REDACTED_EMAIL]"

    cleaned = EMAIL_RE.sub(_replace_email, cleaned)
    cleaned = PHONE_RE.sub("[REDACTED_PHONE]", cleaned)

    lines = [line.rstrip() for line in cleaned.splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned


def clean_html(
    raw_html: str,
    strategy: CleanerStrategy = "main_dom",
    extra_selectors: Iterable[str] = (),
    allowed_emails: Iterable[str] = (),
    min_chars: int = 100,
) -> CleanResult:
    """Run the full 3-stage HTML cleaning pipeline using the chosen extraction strategy."""
    stripped = strip_dom_noise(raw_html, extra_selectors=extra_selectors)

    if strategy == "trafilatura":
        raw_md = extract_with_trafilatura(stripped)
    else:
        raw_md = extract_with_main_dom(stripped)

    markdown = normalize_and_scrub_pii(raw_md, allowed_emails=allowed_emails)
    heading_count = sum(1 for line in markdown.splitlines() if line.startswith("#"))

    return CleanResult(
        strategy=strategy,
        markdown=markdown,
        content_hash=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        char_count=len(markdown),
        heading_count=heading_count,
        is_too_short=len(markdown) < min_chars,
    )


def compare_strategies(html_path: Path, out_dir: Path = Path("data/clean")) -> None:
    """Run both cleaner strategies on one HTML file, print metrics, and save .md outputs."""
    from crawler.config import load_sources

    config = load_sources()
    raw_html = html_path.read_text(encoding="utf-8", errors="ignore")
    extra_selectors = (".programme-contact-container", ".contact-component")
    allowed_emails = config.cleaning.allowed_institutional_emails

    out_dir.mkdir(parents=True, exist_ok=True)
    for strategy in ("trafilatura", "main_dom"):
        result = clean_html(
            raw_html,
            strategy=strategy,
            extra_selectors=extra_selectors,
            allowed_emails=allowed_emails,
        )
        out_file = out_dir / f"_compare_{strategy}.md"
        out_file.write_text(result.markdown, encoding="utf-8")
        print(
            f"[{strategy:11}] chars={result.char_count:6} | "
            f"headings={result.heading_count:2} | "
            f"redacted_emails={result.markdown.count('[REDACTED_EMAIL]')} | "
            f"saved -> {out_file}"
        )


def clean_all_html(
    raw_dir: Path = Path("data/raw"),
    clean_dir: Path = Path("data/clean"),
    strategy: CleanerStrategy = "main_dom",
) -> dict[str, int]:
    """Batch-clean all saved HTML slices into data/clean/ with SHA-256 deduplication.

    Idea: reads each HTML slice's raw manifest.jsonl, applies slice strip_selectors and
    cleaning rules from sources.yaml, skips duplicate cleaned hashes (e.g. 301 CSR aliases),
    and writes .md files plus a clean manifest.jsonl per slice.
    """
    from crawler.config import load_sources
    from crawler.fetcher import load_manifest

    config = load_sources()
    allowed_emails = config.cleaning.allowed_institutional_emails
    seen_hashes: set[str] = set()
    stats = {"cleaned": 0, "deduped": 0, "too_short": 0, "missing": 0}

    for slice_cfg in config.slices:
        if slice_cfg.format != "html":
            continue

        raw_manifest = load_manifest(raw_dir / slice_cfg.id / "manifest.jsonl")
        if not raw_manifest:
            continue

        slice_out = clean_dir / slice_cfg.id
        slice_out.mkdir(parents=True, exist_ok=True)
        clean_records: list[dict[str, object]] = []

        for record in raw_manifest.values():
            raw_path = raw_dir / record["raw_path"]
            if not raw_path.exists():
                stats["missing"] += 1
                continue

            raw_html = raw_path.read_text(encoding="utf-8", errors="ignore")
            result = clean_html(
                raw_html,
                strategy=strategy,
                extra_selectors=slice_cfg.strip_selectors,
                allowed_emails=allowed_emails,
            )

            if result.is_too_short:
                stats["too_short"] += 1
                print(f"[WARN too short ({result.char_count} ch)] {record['url']}")
                continue

            if result.content_hash in seen_hashes:
                stats["deduped"] += 1
                continue

            seen_hashes.add(result.content_hash)
            md_filename = f"{raw_path.stem}.md"
            md_path = slice_out / md_filename
            md_path.write_text(result.markdown, encoding="utf-8")

            clean_records.append(
                {
                    **record,
                    "clean_path": md_path.relative_to(clean_dir).as_posix(),
                    "clean_content_hash": result.content_hash,
                    "char_count": result.char_count,
                    "heading_count": result.heading_count,
                    "cleaner_strategy": result.strategy,
                }
            )
            stats["cleaned"] += 1

        manifest_out = slice_out / "manifest.jsonl"
        manifest_out.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_records) + "\n",
            encoding="utf-8",
        )
        print(f"[{slice_cfg.id:18}] saved {len(clean_records)} cleaned docs -> {slice_out}")

    print("Summary:", stats)
    return stats


def main() -> None:
    """CLI entrypoint supporting single-page comparison (--compare) or full batch (--all)."""
    parser = argparse.ArgumentParser(description="Clean raw NEOMA HTML pages to Markdown")
    parser.add_argument(
        "--compare", type=Path, help="Compare both strategies on one raw .html file"
    )
    parser.add_argument(
        "--all", action="store_true", help="Clean all raw HTML slices into data/clean"
    )
    parser.add_argument("--strategy", choices=("main_dom", "trafilatura"), default="main_dom")
    args = parser.parse_args()

    if args.compare:
        compare_strategies(args.compare)
    elif args.all:
        clean_all_html(strategy=args.strategy)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()