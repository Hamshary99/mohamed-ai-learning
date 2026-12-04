"""ingestion/chunker.py - Heading-aware Parent-Child chunking with metadata breadcrumbs.

HOW PAST FUNCTIONS AID LAYOUT-AWARE CHUNKING:
1. cleaner.py (Step 5) converted NEOMA HTML <h1>-<h4> tags into Markdown #/##/### headings
   and HTML <table> elements into pipe-delimited |...| tables.
2. pdf_parser.py (Step 6) used PyMuPDF font sizes to promote PDF titles into #/## headings
   and page.find_tables() to turn fee/scholarship grids into intact |...| Markdown tables.
3. metadata.py (Step 7) attached clean program, campus, lang, and academic_year fields into
   data/clean/documents.jsonl.

Because those earlier stages already preserved the document's layout as clean Markdown,
this chunker can work identically on both HTML and PDFs:
- Parents (~900 tokens max): split along #/## headings, keeping ### subsections and |tables|
  together, and merging tiny orphan headers into their following section.
- Children (~250 tokens, 10% overlap): recursively split inside each Parent (keeping tables
  atomic), linked via parent_id, and prefixed with a deterministic breadcrumb header.

Output:
- data/clean/parents.jsonl (full sections sent to the LLM after retrieval)
- data/clean/chunks.jsonl  (small child chunks embedded into Qdrant)
"""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from pydantic import BaseModel, Field

from ingestion.metadata import DocumentMetadata

TOP_HEADING_RE = re.compile(r"^(#{1,2})\s+(.+)$")


class ParentChunk(BaseModel):
    """Full heading-bounded section stored in the Parent Store and returned to the LLM."""

    parent_id: str
    doc_url: str
    slice_id: str
    source_type: str
    doc_type: str
    lang: str
    title: str
    section: str
    campus: list[str] = Field(default_factory=list)
    program: str | None = None
    academic_year: str | None = None
    scraped_at: str
    content_hash: str
    text: str
    token_count: int


class ChildChunk(BaseModel):
    """Granular retrieval unit embedded in Qdrant and linked to its parent via parent_id."""

    chunk_id: str
    parent_id: str
    doc_url: str
    slice_id: str
    source_type: str
    doc_type: str
    lang: str
    title: str
    section: str
    campus: list[str] = Field(default_factory=list)
    program: str | None = None
    academic_year: str | None = None
    scraped_at: str
    content_hash: str
    breadcrumb: str
    text: str
    token_count: int


def estimate_tokens(text: str) -> int:
    """Estimate token count (~4 chars/token) without requiring an external tokenizer."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, round(len(stripped) / 4))


def split_markdown_sections(markdown: str, min_section_tokens: int = 40) -> list[tuple[str, str]]:
    """Split layout-aware Markdown into (section_title, section_text) pairs at # / ## headings.

    Idea: cleaner.py and pdf_parser.py already turned HTML/PDF titles into # and ## lines.
    Splitting here keeps ### sub-fields (e.g. Tuition, Location under Practical information)
    together inside one logical parent, merges tiny orphan headers forward, and gracefully
    falls back to a single section for headingless PDFs.
    """
    raw_sections: list[tuple[str, list[str]]] = []
    current_title = ""
    current_lines: list[str] = []

    for line in markdown.splitlines():
        match = TOP_HEADING_RE.match(line.strip())
        if match:
            if any(ln.strip() for ln in current_lines):
                raw_sections.append((current_title, current_lines))
            current_title = match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if any(ln.strip() for ln in current_lines):
        raw_sections.append((current_title, current_lines))

    # Merge tiny orphan headers (e.g. a lone '# Program Title') into the following section
    merged: list[tuple[str, str]] = []
    pending_text = ""
    pending_title = ""

    for title, lines in raw_sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if pending_text:
            body = f"{pending_text}\n\n{body}"
            title = title or pending_title
            pending_text = ""
            pending_title = ""

        if estimate_tokens(body) < min_section_tokens:
            pending_text = body
            pending_title = title
        else:
            merged.append((title, body))

    if pending_text:
        if merged:
            prev_title, prev_body = merged[-1]
            merged[-1] = (prev_title, f"{prev_body}\n\n{pending_text}")
        else:
            merged.append((pending_title, pending_text))

    return merged


def _split_into_atomic_blocks(text: str) -> list[str]:
    """Group paragraphs and consecutive Markdown table lines (|...|) into atomic blocks.

    Purpose: relies on cleaner.py / pdf_parser.py formatting tables as pipe lines so tables
    stay whole and are never cut in half across chunks.
    """
    blocks: list[str] = []
    paragraph_lines: list[str] = []
    table_lines: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_lines:
            joined = "\n".join(paragraph_lines).strip()
            if joined:
                blocks.append(joined)
            paragraph_lines.clear()

    def flush_table() -> None:
        if table_lines:
            blocks.append("\n".join(table_lines).strip())
            table_lines.clear()

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("|") and stripped.endswith("|"):
            flush_paragraph()
            table_lines.append(stripped)
        elif not stripped:
            flush_table()
            flush_paragraph()
        else:
            flush_table()
            paragraph_lines.append(line)

    flush_table()
    flush_paragraph()
    return blocks


def _is_table_block(block: str) -> bool:
    """Return True if a block is a Markdown table."""
    lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
    return len(lines) >= 2 and all(ln.startswith("|") and ln.endswith("|") for ln in lines)


def _split_oversized_prose(block: str, max_tokens: int) -> list[str]:
    """Recursively split an oversized prose block along newlines, sentences, then spaces."""
    if estimate_tokens(block) <= max_tokens:
        return [block]

    for sep in ("\n", ". ", " "):
        parts = block.split(sep)
        if len(parts) == 1:
            continue

        pieces: list[str] = []
        current = ""
        for idx, part in enumerate(parts):
            suffix = sep if (sep == ". " and idx < len(parts) - 1) else ""
            piece = part + suffix
            joiner = sep if (current and sep != ". ") else (" " if current else "")
            candidate = f"{current}{joiner}{piece}".strip()
            if current and estimate_tokens(candidate) > max_tokens:
                pieces.append(current)
                current = piece.strip()
            else:
                current = candidate
        if current:
            pieces.append(current)

        if len(pieces) > 1 and all(estimate_tokens(p) <= max_tokens for p in pieces):
            return pieces

    # Hard character fallback if a single unbroken token exceeds max_tokens
    max_chars = max(40, max_tokens * 4)
    return [
        chunk
        for i in range(0, len(block), max_chars)
        if (chunk := block[i : i + max_chars].strip())
    ]


def recursive_split_text(
    text: str,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[str]:
    """Pack atomic blocks (paragraphs & intact tables) into chunks up to max_tokens with overlap.

    Idea: mirrors RecursiveCharacterTextSplitter while guaranteeing Markdown tables remain
    intact and applying tail overlap between consecutive chunks from the same parent.
    """
    raw_blocks = _split_into_atomic_blocks(text)
    atomic_units: list[str] = []
    for block in raw_blocks:
        if _is_table_block(block) or estimate_tokens(block) <= max_tokens:
            atomic_units.append(block)
        else:
            atomic_units.extend(_split_oversized_prose(block, max_tokens))

    chunks: list[str] = []
    current_units: list[str] = []
    current_tokens = 0

    for unit in atomic_units:
        unit_tokens = estimate_tokens(unit)
        if current_units and current_tokens + unit_tokens > max_tokens:
            chunks.append("\n\n".join(current_units))
            if overlap_tokens > 0:
                tail_text = chunks[-1]
                overlap_chars = overlap_tokens * 4
                tail_snippet = tail_text[-overlap_chars:].strip()
                # Avoid starting overlap mid-word
                if " " in tail_snippet and len(tail_text) > overlap_chars:
                    tail_snippet = tail_snippet.split(" ", 1)[1].strip()
                current_units = [tail_snippet, unit] if tail_snippet else [unit]
                current_tokens = estimate_tokens("\n\n".join(current_units))
            else:
                current_units = [unit]
                current_tokens = unit_tokens
        else:
            current_units.append(unit)
            current_tokens += unit_tokens

    if current_units:
        chunks.append("\n\n".join(current_units))

    return [c.strip() for c in chunks if c.strip()]


def build_breadcrumb(doc: DocumentMetadata, section: str) -> str:
    """Create a 1-line deterministic context header prepended to every child chunk.

    Purpose: gives ~80% of Contextual Retrieval's disambiguation benefit at 0 LLM tokens
    so short child chunks (e.g. 'Administrative fee: €500') never lose program/campus context.
    """
    parts: list[str] = [doc.program or doc.title]
    parts.append(doc.lang.upper())
    if doc.campus:
        parts.append(", ".join(doc.campus))
    if doc.academic_year:
        parts.append(doc.academic_year)
    if section and section.lower() != (doc.program or doc.title).lower():
        parts.append(section)
    return "[" + " | ".join(parts) + "]"


def chunk_document(
    doc: DocumentMetadata,
    markdown: str,
    parent_max_tokens: int = 900,
    child_max_tokens: int = 250,
    child_overlap_tokens: int = 25,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Split one clean Markdown document into linked ParentChunks and breadcrumb ChildChunks."""
    url_hash = hashlib.sha256(doc.url.encode("utf-8")).hexdigest()[:10]
    sections = split_markdown_sections(markdown)

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []
    parent_idx = 0

    for section_title, section_text in sections:
        section_label = section_title or doc.title
        parent_texts = (
            [section_text]
            if estimate_tokens(section_text) <= parent_max_tokens
            else recursive_split_text(section_text, max_tokens=parent_max_tokens, overlap_tokens=0)
        )

        for parent_text in parent_texts:
            parent_id = f"{url_hash}_p{parent_idx:03d}"
            parent_idx += 1

            parents.append(
                ParentChunk(
                    parent_id=parent_id,
                    doc_url=doc.url,
                    slice_id=doc.slice_id,
                    source_type=doc.source_type,
                    doc_type=doc.doc_type,
                    lang=doc.lang,
                    title=doc.title,
                    section=section_label,
                    campus=doc.campus,
                    program=doc.program,
                    academic_year=doc.academic_year,
                    scraped_at=doc.scraped_at,
                    content_hash=doc.content_hash,
                    text=parent_text,
                    token_count=estimate_tokens(parent_text),
                )
            )

            breadcrumb = build_breadcrumb(doc, section_label)
            child_bodies = (
                [parent_text]
                if estimate_tokens(parent_text) <= child_max_tokens
                else recursive_split_text(
                    parent_text,
                    max_tokens=child_max_tokens,
                    overlap_tokens=child_overlap_tokens,
                )
            )

            for child_idx, body in enumerate(child_bodies):
                child_text = f"{breadcrumb}\n{body}"
                children.append(
                    ChildChunk(
                        chunk_id=f"{parent_id}_c{child_idx:02d}",
                        parent_id=parent_id,
                        doc_url=doc.url,
                        slice_id=doc.slice_id,
                        source_type=doc.source_type,
                        doc_type=doc.doc_type,
                        lang=doc.lang,
                        title=doc.title,
                        section=section_label,
                        campus=doc.campus,
                        program=doc.program,
                        academic_year=doc.academic_year,
                        scraped_at=doc.scraped_at,
                        content_hash=doc.content_hash,
                        breadcrumb=breadcrumb,
                        text=child_text,
                        token_count=estimate_tokens(child_text),
                    )
                )

    return parents, children


def chunk_all_documents(
    clean_dir: Path = Path("data/clean"),
    parent_max_tokens: int = 900,
    child_max_tokens: int = 250,
    child_overlap_tokens: int = 25,
) -> dict[str, int]:
    """Chunk every document in data/clean/documents.jsonl into parents.jsonl and chunks.jsonl."""
    docs_path = clean_dir / "documents.jsonl"
    raw_lines = [ln for ln in docs_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []
    missing = 0

    for line in raw_lines:
        doc = DocumentMetadata.model_validate_json(line)
        md_path = clean_dir / doc.clean_path
        if not md_path.exists():
            missing += 1
            continue
        markdown = md_path.read_text(encoding="utf-8", errors="ignore")
        parents, children = chunk_document(
            doc,
            markdown,
            parent_max_tokens=parent_max_tokens,
            child_max_tokens=child_max_tokens,
            child_overlap_tokens=child_overlap_tokens,
        )
        all_parents.extend(parents)
        all_children.extend(children)

    parents_out = clean_dir / "parents.jsonl"
    chunks_out = clean_dir / "chunks.jsonl"

    parents_out.write_text(
        "\n".join(p.model_dump_json() for p in all_parents) + "\n",
        encoding="utf-8",
    )
    chunks_out.write_text(
        "\n".join(c.model_dump_json() for c in all_children) + "\n",
        encoding="utf-8",
    )

    p_toks = [p.token_count for p in all_parents]
    c_toks = [c.token_count for c in all_children]
    stats = {
        "documents": len(raw_lines) - missing,
        "parents": len(all_parents),
        "children": len(all_children),
        "empty_chunks": sum(1 for c in all_children if not c.text.strip()),
        "parent_median_tokens": int(median(p_toks)) if p_toks else 0,
        "child_median_tokens": int(median(c_toks)) if c_toks else 0,
        "child_max_tokens": max(c_toks) if c_toks else 0,
        "missing_files": missing,
    }
    print(f"Wrote {len(all_parents)} parents -> {parents_out}")
    print(f"Wrote {len(all_children)} children -> {chunks_out}")
    print("Summary:", stats)
    return stats


def main() -> None:
    """CLI entrypoint to chunk all docs or inspect sample chunks for a matching document."""
    parser = argparse.ArgumentParser(description="Heading-aware Parent-Child chunker")
    parser.add_argument("--clean-dir", type=Path, default=Path("data/clean"))
    parser.add_argument("--parent-tokens", type=int, default=900)
    parser.add_argument("--child-tokens", type=int, default=250)
    parser.add_argument("--overlap-tokens", type=int, default=25)
    parser.add_argument("--inspect", type=str, help="Print sample chunks matching URL substring")
    args = parser.parse_args()

    chunk_all_documents(
        clean_dir=args.clean_dir,
        parent_max_tokens=args.parent_tokens,
        child_max_tokens=args.child_tokens,
        child_overlap_tokens=args.overlap_tokens,
    )

    if args.inspect:
        chunks_path = args.clean_dir / "chunks.jsonl"
        matches = [
            json.loads(ln)
            for ln in chunks_path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and args.inspect.lower() in json.loads(ln)["doc_url"].lower()
        ]
        print(f"\nFound {len(matches)} child chunks matching {args.inspect!r} (showing first 3):")
        for ch in matches[:3]:
            hdr = f"\n--- {ch['chunk_id']} (parent={ch['parent_id']}, ~{ch['token_count']} tok) ---"
            print(hdr)
            print(ch["text"][:450])


if __name__ == "__main__":
    main()
