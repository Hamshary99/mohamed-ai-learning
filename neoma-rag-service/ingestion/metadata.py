"""ingestion/metadata.py - Extract structured metadata and build incremental documents.jsonl.

Design notes:
- Campus extraction ignores body prose (reads only Location/Lieu or campus URL/H1) to
  avoid false 'Paris' tags from phrases like '45 min from Paris' or partner names.
- Academic years normalize to 'YYYY-YY' (Jan 2027 -> '2026-27', Sep 2027 -> '2027-28')
  because university intake years run September -> June.
- Incremental skip checks prev['content_hash'] == clean_hash (like HTTP ETag caching)
  so unchanged docs skip re-parsing now and skip re-embedding later in Qdrant.
"""

import argparse
import json
import re
from pathlib import Path

from pydantic import BaseModel, Field

from crawler.config import load_sources
from crawler.fetcher import load_manifest

KNOWN_CAMPUSES = ("Reims", "Rouen", "Paris", "Virtual")
YEAR_RANGE_RE = re.compile(r"\b(202\d)\s*[-/]\s*(?:20)?(\d{2})\b")
INTAKE_MONTH_YEAR_RE = re.compile(
    r"\b(january|janvier|september|septembre|october|octobre)\s+(202\d)\b",
    re.IGNORECASE,
)

class DocumentMetadata(BaseModel):
    """Unified document record carrying all 9 Chunk Metadata fields plus file pointers."""

    url: str
    slice_id: str
    clean_path: str
    source_type: str
    doc_type: str
    lang: str
    title: str
    campus: list[str] = Field(default_factory=list)
    program: str | None = None
    academic_year: str | None = None
    scraped_at: str
    content_hash: str
    hreflang_alternates: dict[str, str] = Field(default_factory=dict)


def _extract_section_value(markdown: str, heading_prefixes: tuple[str, ...]) -> str:
    """Return the first non-empty line immediately following a matching ### heading.

    Idea: NEOMA's Drupal Practical Information block places each field's value right
    under its ### heading (e.g. '### Location:' -> 'Reims, Rouen').
    """
    lines = markdown.splitlines()
    for idx, line in enumerate(lines):
        stripped = line.lstrip("#").strip().lower()
        if line.startswith("#") and any(stripped.startswith(p) for p in heading_prefixes):
            for next_line in lines[idx + 1 : idx + 6]:
                candidate = next_line.strip()
                if candidate and not candidate.startswith("#"):
                    return candidate
    return ""


def extract_title(markdown: str, fallback_url: str) -> str:
    """Extract the first # H1 heading as the document title, falling back to URL slug."""
    for line in markdown.splitlines():
        if line.startswith("# "):
            return line[2:].strip()

    slug = fallback_url.rstrip("/").split("/")[-1]
    return slug.replace("-", " ").title()


def extract_campuses(markdown: str, url: str, doc_type: str) -> list[str]:
    """
    Extract normalized NEOMA campus names without false positives from body prose.

    Purpose: reads only the Location/Lieu section on program pages and the URL/H1 on
    campus pages so mentions like '45 min from Paris' never mis-tag a Reims page.
    """
    if doc_type == "program_page":
        source_text = _extract_section_value(markdown, ("location", "lieu de formation", "campus"))
    elif doc_type == "about_campus":
        source_text = f"{url} {extract_title(markdown, url)}"
    else:
        source_text = ""

    lower = source_text.lower()
    found: list[str] = []
    for campus in KNOWN_CAMPUSES:
        if campus.lower() in lower or (campus == "Virtual" and "virtuel" in lower):
            found.append(campus)
    return found

def extract_program(markdown: str, url: str, doc_type: str) -> str | None:
    """Extract a clean program name for program pages and program-specific PDFs."""
    if doc_type == "program_page":
        title = extract_title(markdown, url)
        # Keep the concise name before repetitive marketing suffixes
        for suffix in (" at NEOMA", " à NEOMA", " - NEOMA"):
            if suffix in title:
                title = title.split(suffix)[0].strip()
        return title or None

    if doc_type == "policy_pdf":
        low = f"{url} {markdown[:400]}".lower()
        if "programme grande ecole" in low or "pge" in low or "mim-" in low:
            return "Master in Management (PGE)"
        if "phd" in low:
            return "PhD in Management"
    return None


def extract_academic_year(markdown: str, url: str) -> str | None:
    """Extract and normalize the academic year to 'YYYY-YY' (e.g. '2026-27').

    Checks explicit intake sections first, then URL/filename/heading ranges (e.g.
    2026/2027), converting September/January intake dates into standard intake years.
    """
    intake_text = _extract_section_value(
        markdown, ("next intake date", "date de la prochaine rentrée", "rentrée")
    )
    search_pool = f"{intake_text}\n{url}\n{markdown[:1500]}"

    range_match = YEAR_RANGE_RE.search(search_pool)
    if range_match:
        start_year, end_short = range_match.group(1), range_match.group(2)
        return f"{start_year}-{end_short}"

    month_match = INTAKE_MONTH_YEAR_RE.search(search_pool)
    if month_match:
        month = month_match.group(1).lower()
        year = int(month_match.group(2))
        # January 2027 belongs to academic year 2026-27; September 2027 -> 2027-28
        start = year - 1 if month.startswith("jan") else year
        return f"{start}-{str(start + 1)[-2:]}"

    return None

def build_documents_index(
    clean_dir: Path = Path("data/clean"),
    output_path: Path | None = None,
) -> dict[str, int]:
    """Attach structured metadata to every clean doc and write data/clean/documents.jsonl.

    Incremental behavior: loads existing documents.jsonl by URL and skips re-extracting
    any document whose clean_content_hash has not changed since the previous run.
    """
    config = load_sources()
    out_file = output_path or (clean_dir / "documents.jsonl")
    existing = load_manifest(out_file)

    final_records: list[dict[str, object]] = []
    stats = {"processed": 0, "skipped_unchanged": 0, "missing": 0}

    for slice_cfg in config.slices:
        slice_manifest = load_manifest(clean_dir / slice_cfg.id / "manifest.jsonl")
        for url, record in slice_manifest.items():
            clean_hash = record["clean_content_hash"]
            prev = existing.get(url)
            if prev is not None and prev.get("content_hash") == clean_hash:
                final_records.append(prev)
                stats["skipped_unchanged"] += 1
                continue

            md_path = clean_dir / record["clean_path"]
            if not md_path.exists():
                stats["missing"] += 1
                continue

            markdown = md_path.read_text(encoding="utf-8", errors="ignore")
            doc_type = record["doc_type"]
            meta = DocumentMetadata(
                url=url,
                slice_id=record["slice_id"],
                clean_path=record["clean_path"],
                source_type=record["source_type"],
                doc_type=doc_type,
                lang=record["lang"],
                title=extract_title(markdown, url),
                campus=extract_campuses(markdown, url, doc_type),
                program=extract_program(markdown, url, doc_type),
                academic_year=extract_academic_year(markdown, url),
                scraped_at=record["scraped_at"],
                content_hash=clean_hash,
                hreflang_alternates=record.get("hreflang_alternates", {}),
            )
            final_records.append(meta.model_dump())
            stats["processed"] += 1

    out_file.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in final_records) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(final_records)} documents -> {out_file}")
    print("Summary:", stats)
    return stats


def main() -> None:
    """CLI entrypoint for building the unified metadata catalog."""
    parser = argparse.ArgumentParser(description="Build unified metadata catalog for clean docs")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    args = parser.parse_args()
    build_documents_index(clean_dir=args.clean_dir)


if __name__ == "__main__":
    main()