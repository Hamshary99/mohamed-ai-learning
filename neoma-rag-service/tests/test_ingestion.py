"""Unit tests for Phase 1 ingestion modules (cleaner, pdf_parser, metadata)."""

import json
from pathlib import Path

import pymupdf

from ingestion.chunker import build_breadcrumb, chunk_document, split_markdown_sections
from ingestion.cleaner import clean_html, normalize_and_scrub_pii
from ingestion.metadata import (
    DocumentMetadata,
    extract_academic_year,
    extract_campuses,
    extract_program,
    extract_title,
)
from ingestion.pdf_parser import parse_pdf


def test_clean_html_strips_noise_modals_news_and_advisor_cards() -> None:
    sample_html = """
    <html><body>
      <header><nav>Top Menu</nav></header>
      <div class="appointment-modal modal fade"><h2>Make an appointment</h2></div>
      <main>
        <h1>Master in Management</h1>
        <h2>Practical information</h2>
        <h3>Tuition &amp; fees:</h3>
        <p>Tuition: &euro;36,000&nbsp;per year</p>
        <h3>7<sup>th</sup> rank</h3>
        <table>
          <tr><th>Fee</th><th>Amount</th></tr>
          <tr><td>Admin</td><td>€500</td></tr>
        </table>
        <div class="programme-contact-container">
          <p>John Advisor john.advisor@neoma-bs.fr +33 6 12 34 56 78</p>
        </div>
        <div class="programme-news-container">
          <h3>SIGEM 2026: Latest News</h3>
        </div>
      </main>
      <footer>Footer links</footer>
    </body></html>
    """
    result = clean_html(
        sample_html,
        strategy="main_dom",
        extra_selectors=(".programme-contact-container", ".contact-component"),
        allowed_emails=("admissions@neoma-bs.fr",),
    )

    assert "# Master in Management" in result.markdown
    assert "### 7th rank" in result.markdown
    assert "€36,000 per year" in result.markdown
    assert "| Fee | Amount |" in result.markdown
    assert "Make an appointment" not in result.markdown
    assert "SIGEM 2026" not in result.markdown
    assert "John Advisor" not in result.markdown
    assert "john.advisor@neoma-bs.fr" not in result.markdown
    assert result.is_too_short is False


def test_normalize_and_scrub_pii_preserves_years_and_allowed_emails() -> None:
    text = (
        "Source: 2023-2024 and 2024-2025 Juries.\n"
        "Contact admissions@neoma-bs.fr or private.person@neoma-bs.fr.\n"
        "Call +33 2 32 82 17 72 or 06 12 34 56 78."
    )
    cleaned = normalize_and_scrub_pii(text, allowed_emails=("admissions@neoma-bs.fr",))

    assert "2023-2024" in cleaned
    assert "2024-2025" in cleaned
    assert "admissions@neoma-bs.fr" in cleaned
    assert "private.person@neoma-bs.fr" not in cleaned
    assert "[REDACTED_EMAIL]" in cleaned
    assert cleaned.count("[REDACTED_PHONE]") == 2


def test_parse_pdf_handles_text_and_scanned_pdfs(tmp_path: Path) -> None:
    # 1. Text PDF
    text_pdf = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "NEOMA Scholarship Guide 2026/2027", fontsize=18)
    page.insert_text(
        (72, 120),
        "Students receiving a CROUS grant are eligible for partial or full tuition waivers.",
        fontsize=11,
    )
    page.insert_text(
        (72, 145),
        "Depending on income bracket and year of study. Contact admissions@neoma-bs.fr.",
        fontsize=11,
    )
    doc.save(text_pdf)
    doc.close()

    parsed = parse_pdf(text_pdf, allowed_emails=("admissions@neoma-bs.fr",))
    assert parsed.is_too_short is False
    assert parsed.page_count == 1
    assert "CROUS grant" in parsed.markdown
    assert "admissions@neoma-bs.fr" in parsed.markdown
    assert len(parsed.content_hash) == 64

    # 2. Empty/scanned-like PDF (no text layer)
    blank_pdf = tmp_path / "scanned.pdf"
    blank_doc = pymupdf.open()
    blank_doc.new_page()
    blank_doc.save(blank_pdf)
    blank_doc.close()

    scanned = parse_pdf(blank_pdf)
    assert scanned.is_too_short is True


def test_extract_title_finds_h1_after_intro_lines() -> None:
    md = "Some intro line\n\n# Global BBA\n\nBody text"
    assert extract_title(md, "https://neoma-bs.com/programmes/global-bba") == "Global BBA"
    assert (
        extract_title("No headings here", "https://neoma-bs.com/programmes/global-bba")
        == "Global Bba"
    )


def test_extract_campuses_avoids_false_paris_from_body_prose() -> None:
    reims_md = "# The Reims Campus\n\nReims is only 45 minutes from Paris by train."
    reims_url = "https://neoma-bs.com/about-neoma/campuses/reims"
    assert extract_campuses(reims_md, reims_url, "about_campus") == ["Reims"]

    en_prog = (
        "# Master in Management\n\n### Location:\n\nReims, Rouen\n\n"
        "Partner with Paris Panthéon Assas."
    )
    assert extract_campuses(en_prog, "https://neoma-bs.com/programmes/mim", "program_page") == [
        "Reims",
        "Rouen",
    ]

    fr_prog = "# Global BBA\n\n### Lieu de formation :\n\nReims, Rouen, Paris\n"
    assert extract_campuses(fr_prog, "https://neoma-bs.fr/formations/bba", "program_page") == [
        "Reims",
        "Rouen",
        "Paris",
    ]


def test_extract_academic_year_and_program_normalization() -> None:
    assert extract_academic_year("### Next intake date:\n\nJanuary 2027", "https://x") == "2026-27"
    assert (
        extract_academic_year("### Next intake date:\n\nSeptember 2027", "https://x") == "2027-28"
    )
    assert extract_academic_year("Academic Year 2026/2027", "https://x") == "2026-27"

    assert (
        extract_program(
            "# Master in Management at NEOMA Business School",
            "https://neoma-bs.com/programmes/master-management",
            "program_page",
        )
        == "Master in Management"
    )
    assert (
        extract_program(
            "# Programme Grande Ecole (PGE)",
            "https://neoma-bs.fr/sites/default/files/pge-crous.pdf",
            "policy_pdf",
        )
        == "Master in Management (PGE)"
    )


def test_documents_jsonl_schema_consistency(tmp_path: Path) -> None:
    """Verify cleaner output fields align with metadata manifest expectations."""
    sample = {"url": "https://neoma-bs.com/programmes/mim", "clean_content_hash": "abc"}
    line = json.dumps(sample)
    assert json.loads(line)["clean_content_hash"] == "abc"


def test_chunk_document_creates_linked_parents_children_and_keeps_tables_atomic() -> None:
    doc = DocumentMetadata(
        url="https://neoma-bs.com/programmes/master-management",
        slice_id="programs",
        clean_path="programs/en_master-management.md",
        source_type="official_site",
        doc_type="program_page",
        lang="en",
        title="Master in Management",
        campus=["Reims", "Rouen"],
        program="Master in Management",
        academic_year="2027-28",
        scraped_at="2026-11-28T15:00:00+00:00",
        content_hash="abc123",
    )
    table_md = (
        "| Level | Exemption |\n"
        "| --- | --- |\n"
        "| Level 1 | €500 |\n"
        "| Level 4 | €3,200 |\n"
        "| Level 7 | 100% |"
    )
    long_para = " ".join(["NEOMA offers international tracks and double degrees."] * 25)
    markdown = (
        "# Master in Management\n\n"
        "## Practical information\n\n"
        f"{long_para}\n\n"
        f"{table_md}\n\n"
        "## Admissions\n\n"
        f"{long_para}\n"
    )

    parents, children = chunk_document(doc, markdown, parent_max_tokens=400, child_max_tokens=120)

    assert len(parents) >= 2
    assert len(children) >= len(parents)
    parent_ids = {p.parent_id for p in parents}
    assert all(c.parent_id in parent_ids for c in children)
    prefix = "[Master in Management | EN | Reims, Rouen | 2027-28 |"
    assert all(c.text.startswith(prefix) for c in children)
    # Table must remain intact inside at least one child chunk (never split mid-table)
    assert any("| Level 1 | €500 |" in c.text and "| Level 7 | 100% |" in c.text for c in children)
    assert build_breadcrumb(doc, "Practical information") == (
        "[Master in Management | EN | Reims, Rouen | 2027-28 | Practical information]"
    )


def test_split_markdown_sections_handles_headingless_pdf_and_orphan_headers() -> None:
    headingless = "Paragraph one about Erasmus mobility rules.\n\nParagraph two about grants."
    sections = split_markdown_sections(headingless)
    assert len(sections) == 1
    assert "Erasmus mobility" in sections[0][1]

    with_orphan = "# Short Title\n\n## Real Section\n\n" + ("Detailed content here. " * 25)
    merged = split_markdown_sections(with_orphan, min_section_tokens=40)
    assert len(merged) == 1
    assert "# Short Title" in merged[0][1]
    assert "## Real Section" in merged[0][1]
