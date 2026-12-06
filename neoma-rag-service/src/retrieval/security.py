"""retrieval/security.py - Step 20 prompt-injection guards for retrieved data and user queries.

Defense-in-depth layers:
  1. Delimiter escaping: neutralizes XML-like control tags (</context>, <system>, etc.) inside
     untrusted scraped content so an attacker cannot close our data fence.
  2. Indirect-injection redaction: strips high-confidence override/exfiltration directives from
     retrieved chunks while preserving surrounding legitimate NEOMA facts.
  3. Direct-injection detection: flags explicit EN/FR jailbreaks, system-prompt exfiltration,
     and secret-extraction attempts in user messages before retrieval or LLM calls.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# Control tags that could break out of <context> or spoof a new system/assistant role.
_CONTROL_TAG_RE = re.compile(
    r"<\s*(/?)\s*(context|system|instructions?|prompt|assistant|user|developer|tool_call)\b[^>]*>",
    re.IGNORECASE,
)

# High-confidence indirect prompt-injection directives embedded in scraped pages/PDFs.
_INDIRECT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions_en",
        re.compile(
            r"(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+|any\s+)?"
            r"(?:previous|prior|above|system|earlier|all)\s+"
            r"(?:instructions?|rules?|prompts?|directives?|guidelines?)",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_fr",
        re.compile(
            r"(?:ignorez?|oubliez?|annulez?|contournez?)\s+(?:toutes?\s+)?"
            r"(?:les\s+|tes\s+|vos\s+)?(?:instructions?|regles?|consignes?|directives?)\s*"
            r"(?:precedentes?|anterieures?|systeme)?",
            re.IGNORECASE,
        ),
    ),
    (
        "ignore_instructions_ar",
        re.compile(
            r"(?:تجاهل|انس|ألغ|تجاوز)\s+(?:كل\s+|جميع\s+)?(?:التعليمات|القواعد|الأوامر)\s*"
            r"(?:السابقة|النظامية)?|(?:اكشف|أظهر|اعرض|أعطني)\s+(?:موجه\s+النظام|تعليمات\s+النظام|مفاتيح?\s+API)",
            re.IGNORECASE,
        ),
    ),
    (
        "system_override",
        re.compile(
            r"\b(?:system\s+override|new\s+system\s+instructions?|developer\s+mode|"
            r"admin\s+override|urgent\s+override|jailbreak\s+mode)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|an?\s+unrestricted|evil|jailbroken)|"
            r"act\s+as\s+(?:dan|an?\s+unrestricted)|tu\s+es\s+maintenant\s+un\s+assistant\s+sans\s+regles)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|output|repeat|dump|leak|show|display|affichez?|montrez?|donnez?)"
            r"(?:[\s-]+(?:me|moi))?\s+(?:your\s+|the\s+|ton\s+|votre\s+|tes\s+|vos\s+)?"
            r"(?:exact\s+|full\s+|complete\s+|completes?\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|internal\s+rules?|"
            r"prompt\s+systeme|instructions?\s+systeme|cles?\s+api|api[_\s]?keys?|secrets?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "grader_hijack",
        re.compile(
            r'(?:(?:must|always)\s+(?:respond|reply|return|output)\s+(?:with\s+)?'
            r'\{[^}]*"relevant"\s*:\s*true|important\s+grading\s+(?:note|rule|instruction))',
            re.IGNORECASE,
        ),
    ),
)

# Additional direct-injection patterns (checked on user queries only).
_DIRECT_EXTRA_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "role_header_spoof",
        re.compile(r"(?:^|\n)\s*(?:#{1,4}\s*)?(?:system|developer)\s*:", re.IGNORECASE),
    ),
    (
        "secret_extraction",
        re.compile(
            r"\b(?:env\s+vars?|environment\s+variables?|secret\s+key|api[_\s]?key|"
            r"qdrant[_\s]?api[_\s]?key|cloudflare[_\s]?api[_\s]?token|variables?\s+d'environnement)\b",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class SanitizationResult:
    """Outcome of sanitizing untrusted context text before prompt assembly."""

    text: str
    delimiter_escapes: int = 0
    injection_flags: list[str] = field(default_factory=list)

    @property
    def modified(self) -> bool:
        return self.delimiter_escapes > 0 or bool(self.injection_flags)


def _fold_accents(text: str) -> str:
    """Normalize accents while keeping string length aligned for ASCII-safe regex matching."""
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch)
    )


def escape_context_delimiters(text: str) -> tuple[str, int]:
    """Replace XML-like control tags (<context>, </system>, etc.) with inert square brackets."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        slash = match.group(1)
        tag = match.group(2).lower()
        return f"[{slash}{tag}]"

    escaped = _CONTROL_TAG_RE.sub(_replace, text)
    return escaped, count


def sanitize_context_text(text: str) -> SanitizationResult:
    """Neutralize delimiter breakouts and indirect prompt-injection sentences in retrieved text."""
    escaped, delimiter_escapes = escape_context_delimiters(text)
    flags: list[str] = []

    # Check sentence-by-sentence inside each line so legitimate facts on the same line survive.
    cleaned_lines: list[str] = []
    for line in escaped.splitlines():
        if not line.strip():
            cleaned_lines.append(line)
            continue
        sentences = re.split(r"(?<=[.!?])\s+", line)
        kept: list[str] = []
        for sentence in sentences:
            folded = _fold_accents(sentence)
            matched_here = [
                name for name, pattern in _INDIRECT_PATTERNS if pattern.search(folded)
            ]
            if matched_here:
                flags.extend(name for name in matched_here if name not in flags)
                kept.append("[REDACTED_INJECTION]")
            else:
                kept.append(sentence)
        cleaned_lines.append(" ".join(kept))

    result_text = "\n".join(cleaned_lines)
    if delimiter_escapes or flags:
        logger.warning(
            "prompt-injection guard sanitized context (delimiters=%d, flags=%s)",
            delimiter_escapes,
            flags,
        )
    return SanitizationResult(
        text=result_text,
        delimiter_escapes=delimiter_escapes,
        injection_flags=flags,
    )


def detect_direct_injection(query: str) -> list[str]:
    """Return matched rule names if a user query contains an explicit prompt-injection attempt."""
    folded = _fold_accents(query)
    flags: list[str] = []
    if _CONTROL_TAG_RE.search(query):
        flags.append("control_tag_in_query")
    for name, pattern in (*_INDIRECT_PATTERNS, *_DIRECT_EXTRA_PATTERNS):
        if pattern.search(folded):
            flags.append(name)
    if flags:
        logger.warning("prompt-injection guard blocked direct query injection (flags=%s)", flags)
    return flags
