"""ingestion/pdf_parser.py - Layout-aware PDF to Markdown parser with table extraction."""

import argparse
import hashlib
import json
import re
from collections.abc import Iterable
from pathlib import Path
from statistics import median

import pymupdf
from pydantic import BaseModel

from ingestion.cleaner import normalize_and_scrub_pii

BULLET_PREFIX_RE = re.compile(r"^[•▪◦‣–—·]\s*")


class PdfParseResult(BaseModel):
    """Parsed Markdown output from a PDF along with layout metrics and SHA-256 hash."""

    markdown: str
    content_hash: str
    page_count: int
    table_count: int
    char_count: int
    heading_count: int
    is_too_short: bool


def _overlaps_any(bbox: tuple[float, float, float, float], rects: list[pymupdf.Rect]) -> bool:
    """Return True if a text block sits mostly inside a detected table bounding box."""
    block_rect = pymupdf.Rect(bbox)
    block_area = block_rect.get_area()
    if block_area <= 0:
        return False
    for rect in rects:
        intersection = block_rect & rect
        if not intersection.is_empty and (intersection.get_area() / block_area) > 0.5:
            return True
    return False


def _clean_table_markdown(raw_table_md: str) -> str:
    """Normalize PyMuPDF's table Markdown by flattening inline <br> tags and extra spaces."""
    lines: list[str] = []
    for line in raw_table_md.splitlines():
        cleaned = line.replace("<br>", " ")
        cleaned = re.sub(r" {2,}", " ", cleaned).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def _extract_page_markdown(page: pymupdf.Page) -> tuple[str, int]:
    """Extract a single PDF page into reading-order Markdown while keeping tables intact.

    Idea: detect tables first via page.find_tables() and render them with to_markdown(),
    then extract non-table text blocks using median font size to promote titles to headings.
    """
    detected_tables = page.find_tables().tables
    table_rects: list[pymupdf.Rect] = []
    positioned_blocks: list[tuple[float, float, str]] = []

    for table in detected_tables:
        md_table = _clean_table_markdown(table.to_markdown())
        if md_table:
            rect = pymupdf.Rect(table.bbox)
            table_rects.append(rect)
            positioned_blocks.append((rect.y0, rect.x0, md_table))

    page_dict = page.get_text("dict")
    text_blocks = [b for b in page_dict.get("blocks", []) if b.get("type") == 0]

    font_sizes = [
        float(span["size"])
        for block in text_blocks
        for line in block.get("lines", [])
        for span in line.get("spans", [])
        if span.get("text", "").strip()
    ]
    body_size = median(font_sizes) if font_sizes else 10.0

    for block in text_blocks:
        bbox = tuple(block["bbox"])
        if _overlaps_any(bbox, table_rects):
            continue

        line_texts: list[str] = []
        max_size = 0.0
        has_bold = False
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            raw_line = "".join(s.get("text", "") for s in spans).strip()
            if not raw_line:
                continue
            for span in spans:
                if span.get("text", "").strip():
                    max_size = max(max_size, float(span.get("size", 0.0)))
                    if "bold" in str(span.get("font", "")).lower() or (span.get("flags", 0) & 16):
                        has_bold = True
            if BULLET_PREFIX_RE.match(raw_line):
                raw_line = "- " + BULLET_PREFIX_RE.sub("", raw_line)
            line_texts.append(raw_line)

        if not line_texts:
            continue

        if any(line.startswith("- ") for line in line_texts):
            content = "\n".join(line_texts)
        else:
            joined = re.sub(r"\s+", " ", " ".join(line_texts)).strip()
            is_subhead = max_size >= body_size * 1.2 or (
                has_bold and len(line_texts) == 1 and max_size >= body_size * 1.05
            )
            if len(joined) <= 120 and max_size >= body_size * 1.55:
                content = f"# {joined}"
            elif len(joined) <= 120 and is_subhead:
                content = f"## {joined}"
            else:
                content = joined

        positioned_blocks.append((bbox[1], bbox[0], content))

    positioned_blocks.sort(key=lambda item: (round(item[0], 1), round(item[1], 1)))
    return "\n\n".join(item[2] for item in positioned_blocks), len(table_rects)


def parse_pdf(
    pdf_path: Path,
    allowed_emails: Iterable[str] = (),
    min_chars: int = 100,
) -> PdfParseResult:
    """Parse an entire PDF file into clean, PII-scrubbed Markdown with SHA-256 hash.

    Reuses normalize_and_scrub_pii() from ingestion/cleaner.py so HTML and PDF outputs
    obey the exact same text normalization and GDPR rules.
    """
    page_markdowns: list[str] = []
    total_tables = 0

    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        for page in doc:
            page_md, table_cnt = _extract_page_markdown(page)
            total_tables += table_cnt
            if page_md.strip():
                page_markdowns.append(page_md)

    raw_md = "\n\n".join(page_markdowns)
    markdown = normalize_and_scrub_pii(raw_md, allowed_emails=allowed_emails)
    heading_count = sum(1 for line in markdown.splitlines() if line.startswith("#"))

    return PdfParseResult(
        markdown=markdown,
        content_hash=hashlib.sha256(markdown.encode("utf-8")).hexdigest(),
        page_count=page_count,
        table_count=total_tables,
        char_count=len(markdown),
        heading_count=heading_count,
        is_too_short=len(markdown) < min_chars,
    )


def parse_all_pdfs(
    raw_dir: Path = Path("data/raw"),
    clean_dir: Path = Path("data/clean"),
) -> dict[str, int]:
    """Batch-parse all downloaded public PDFs into data/clean/public_pdfs/ with dedup.

    Skips scanned/empty PDFs (<100 chars) and duplicate clean_content_hash copies,
    writing .md files and manifest.jsonl in the exact same schema as cleaner.py.
    """
    from crawler.config import load_sources
    from crawler.fetcher import load_manifest

    config = load_sources()
    allowed_emails = config.cleaning.allowed_institutional_emails
    raw_manifest = load_manifest(raw_dir / "public_pdfs" / "manifest.jsonl")

    out_dir = clean_dir / "public_pdfs"
    out_dir.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    clean_records: list[dict[str, object]] = []
    stats = {"parsed": 0, "deduped": 0, "scanned_or_empty": 0, "missing": 0, "tables": 0}

    for record in raw_manifest.values():
        pdf_path = raw_dir / record["raw_path"]
        if not pdf_path.exists():
            stats["missing"] += 1
            continue

        result = parse_pdf(pdf_path, allowed_emails=allowed_emails)
        if result.is_too_short:
            stats["scanned_or_empty"] += 1
            print(f"[SKIP scanned/empty ({result.char_count} ch)] {pdf_path.name}")
            continue

        if result.content_hash in seen_hashes:
            stats["deduped"] += 1
            print(f"[SKIP duplicate hash] {pdf_path.name}")
            continue

        seen_hashes.add(result.content_hash)
        md_path = out_dir / f"{pdf_path.stem}.md"
        md_path.write_text(result.markdown, encoding="utf-8")

        clean_records.append(
            {
                **record,
                "clean_path": md_path.relative_to(clean_dir).as_posix(),
                "clean_content_hash": result.content_hash,
                "page_count": result.page_count,
                "table_count": result.table_count,
                "char_count": result.char_count,
                "heading_count": result.heading_count,
                "cleaner_strategy": "pymupdf",
            }
        )
        stats["parsed"] += 1
        stats["tables"] += result.table_count

    manifest_out = out_dir / "manifest.jsonl"
    manifest_out.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in clean_records) + "\n",
        encoding="utf-8",
    )
    print(f"[public_pdfs       ] saved {len(clean_records)} parsed docs -> {out_dir}")
    print("Summary:", stats)
    return stats


def main() -> None:
    """CLI entrypoint supporting single-PDF inspection (--inspect) or full batch (--all)."""
    parser = argparse.ArgumentParser(description="Parse raw NEOMA PDFs into Markdown")
    parser.add_argument("--inspect", type=Path, help="Parse one PDF and print Markdown preview")
    parser.add_argument("--all", action="store_true", help="Parse all PDFs into data/clean")
    args = parser.parse_args()

    if args.inspect:
        result = parse_pdf(args.inspect)
        print(
            f"pages={result.page_count} | tables={result.table_count} | "
            f"chars={result.char_count} | headings={result.heading_count}\n"
        )
        print(result.markdown[:2500])
    elif args.all:
        parse_all_pdfs()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
