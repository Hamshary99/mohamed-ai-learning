"""retrieval/filters.py - Step 17 query metadata extraction and Qdrant payload filtering.

Wiring:
  Input:  raw user query (str)
  Action: extract explicit metadata signals (lang, campus, academic_year, program) and build
          Qdrant `models.Filter` objects against our indexed keyword payload fields
  Output: QueryFilters dataclass + Qdrant Filter for targeted retrieval without breaking
          cross-lingual queries (EN-only onboarding / FR-only policy PDFs)
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from qdrant_client import models

# Known NEOMA campuses matching the normalized `campus` payload values in Qdrant.
CAMPUS_PATTERNS: tuple[tuple[str, str], ...] = (
    ("Reims", r"\breims\b"),
    ("Rouen", r"\brouen\b"),
    ("Paris", r"\bparis\b"),
)

# Canonical program hints mapped to lowercase substrings present in Qdrant `program` / URLs.
PROGRAM_PATTERNS: tuple[tuple[str, str], ...] = (
    ("global-bba", r"\b(?:global\s+bba|gbba)\b"),
    ("master-management", r"\b(?:master\s+in\s+management|programme\s+grande\s+ecole|mim|pge)\b"),
    ("global-emba", r"\b(?:global\s+executive\s+mba|global\s+emba|emba)\b"),
    ("tema", r"\btema\b"),
    ("msc-international-finance", r"\bmsc\s+international\s+finance\b"),
    ("msc-artificial-intelligence", r"\bmsc\s+artificial\s+intelligence\b"),
    ("phd", r"\bphd\b"),
)

_FRENCH_CUES = frozenset(
    {
        "quel", "quels", "quelle", "quelles", "comment", "combien", "ou", "quand", "pourquoi",
        "est", "sont", "les", "des", "du", "pour", "dans", "sur", "avec", "frais", "bourse",
        "bourses", "boursiers", "etudiant", "etudiants", "logement", "tarifs", "demarches",
        "rentree", "classement", "procedure", "signalement", "numero", "billet", "se", "deroule",
    }
)
_ENGLISH_CUES = frozenset(
    {
        "what", "how", "where", "when", "does", "do", "is", "are", "the", "for", "with", "from",
        "tuition", "fees", "scholarship", "students", "ranking", "weather", "forecast", "which",
    }
)


@dataclass(frozen=True)
class QueryFilters:
    """Structured metadata constraints inferred from a user question."""

    lang: str  # "fr" or "en" (matches Qdrant payload `lang` lowercase)
    campus: str | None = None
    academic_year: str | None = None
    program_hint: str | None = None


def _fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()


def detect_lang_code(question: str) -> str:
    """Return lowercase 'fr' or 'en' matching Qdrant's `lang` keyword payload field."""
    has_fr_accent = bool(re.search(r"[àâçéèêëîïôùûüœ]|(?:^|\s)[ldjnsqu]'", question.lower()))
    words = re.findall(r"[a-z]+", _fold(question))
    fr_score = sum(1 for w in words if w in _FRENCH_CUES) + (2 if has_fr_accent else 0)
    en_score = sum(1 for w in words if w in _ENGLISH_CUES)
    return "fr" if fr_score > en_score else "en"


def extract_academic_year(question: str) -> str | None:
    """Normalize explicit academic year mentions (e.g. '2026/2027' -> '2026-27')."""
    folded = _fold(question)
    # Explicit range: 2026/2027, 2026-2027, 2026-27, 2021-2027.
    m_range = re.search(r"\b(20\d{2})\s*[-/]\s*(?:20)?(\d{2})\b", folded)
    if m_range:
        return f"{m_range.group(1)}-{m_range.group(2)}"
    # Intake month + year: "mars 2027" -> 2026-27, "octobre 2027" / "septembre 2027" -> 2027-28.
    m_intake = re.search(
        r"\b(janvier|january|mars|march|septembre|september|octobre|october)\s+(20\d{2})\b",
        folded,
    )
    if m_intake:
        month, year = m_intake.group(1), int(m_intake.group(2))
        if month in {"janvier", "january", "mars", "march"}:
            return f"{year - 1}-{str(year)[-2:]}"
        return f"{year}-{str(year + 1)[-2:]}"
    return None


def extract_query_filters(question: str) -> QueryFilters:
    """Extract language, single campus, academic year, and program hint from a user question."""
    folded = _fold(question)
    lang = detect_lang_code(question)

    matched_campuses = [
        name for name, pattern in CAMPUS_PATTERNS if re.search(pattern, folded)
    ]
    # Only pin campus when the user asked about ONE specific campus (not "Reims vs Paris").
    campus = matched_campuses[0] if len(matched_campuses) == 1 else None

    program_hint = next(
        (slug for slug, pattern in PROGRAM_PATTERNS if re.search(pattern, folded)),
        None,
    )
    academic_year = extract_academic_year(question)
    return QueryFilters(
        lang=lang,
        campus=campus,
        academic_year=academic_year,
        program_hint=program_hint,
    )


def build_qdrant_filter(
    *,
    lang: str | None = None,
    campus: str | None = None,
    academic_year: str | None = None,
    doc_type: str | None = None,
) -> models.Filter | None:
    """Build a Qdrant Filter over our indexed keyword payload fields (returns None if empty)."""
    must: list[models.Condition] = []
    if lang:
        must.append(models.FieldCondition(key="lang", match=models.MatchValue(value=lang)))
    if campus:
        must.append(models.FieldCondition(key="campus", match=models.MatchValue(value=campus)))
    if academic_year:
        must.append(
            models.FieldCondition(
                key="academic_year",
                match=models.MatchValue(value=academic_year),
            )
        )
    if doc_type:
        must.append(
            models.FieldCondition(key="doc_type", match=models.MatchValue(value=doc_type))
        )
    return models.Filter(must=must) if must else None
