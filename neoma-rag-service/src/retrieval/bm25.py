"""retrieval/bm25.py - Step 15 French + English accent-folded BM25 lexical index.

Wiring (Express analogy: an in-memory inverted search index built once at startup):
  Input:  data/clean/chunks.jsonl (3,528 child chunks)
  Action: accent-fold, split French elisions (l'aide -> aide), drop FR+EN stopwords,
          build term -> [(doc_idx, tf)] inverted index, score queries with Okapi BM25
  Output: top-N (bm25_score, chunk_record) lexical matches in ~5 ms (zero PyTorch/network)
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

# Combined French + English stopwords so rare domain terms (Global BBA, CROUS, TEMA) dominate IDF.
BILINGUAL_STOPWORDS = frozenset(
    {
        # French
        "le", "la", "les", "un", "une", "des", "du", "de", "d", "l", "et", "ou", "a", "au",
        "aux", "en", "dans", "pour", "par", "sur", "avec", "sans", "ce", "cet", "cette", "ces",
        "qui", "que", "quoi", "quel", "quels", "quelle", "quelles", "est", "sont", "etre",
        "son", "sa", "ses", "mon", "ma", "mes", "se", "ne", "pas", "plus", "comment", "elle",
        "il", "ils", "elles", "nous", "vous", "on", "y", "tout", "tous", "toute", "toutes",
        "quand", "dont", "mais", "comme", "leurs", "leur", "apres", "avant", "entre",
        "tant", "existe", "existent", "propose", "deroule", "situe",
        # English
        "the", "an", "and", "or", "of", "to", "in", "for", "with", "at", "by",
        "from", "is", "are", "was", "were", "be", "been", "what", "how", "does", "do", "can",
        "it", "its", "this", "that", "these", "those", "as", "into", "about", "there", "their",
        "which", "when", "where", "who", "will", "get", "have", "has", "not", "all", "any",
    }
)


def _light_stem(token: str) -> str:
    """Apply conservative FR/EN plural trimming without mangling short acronyms (bba, pge, caf)."""
    if len(token) > 5 and token.endswith("es") and not token.endswith(("ies", "sses")):
        return token[:-1]
    if len(token) > 4 and token.endswith("s") and not token.endswith(("us", "is", "ss")):
        return token[:-1]
    if len(token) > 4 and token.endswith("x"):
        return token[:-1]
    return token


def tokenize_bilingual(text: str) -> list[str]:
    """Accent-fold, lowercase, split French apostrophes, drop FR/EN stopwords & light-stem."""
    # NFKD splits accented characters (e.g. 'é' -> 'e' + accent mark); ASCII encoding drops marks.
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    raw_tokens = re.findall(r"[a-z0-9]+", folded)
    tokens: list[str] = []
    for tok in raw_tokens:
        if len(tok) <= 1 or tok in BILINGUAL_STOPWORDS:
            continue
        stemmed = _light_stem(tok)
        if stemmed not in BILINGUAL_STOPWORDS:
            tokens.append(stemmed)
    return tokens


class BM25Index:
    """Fast inverted-index Okapi BM25 scorer (k1=1.5, b=0.75) over child chunks."""

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        """Tokenize chunks and precompute IDF + inverted posting lists once at startup."""
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.n_docs = len(chunks)
        self._doc_lens: list[int] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)

        for idx, chunk in enumerate(chunks):
            toks = tokenize_bilingual(str(chunk.get("text", "")))
            self._doc_lens.append(len(toks))
            for term, tf in Counter(toks).items():
                self._postings[term].append((idx, tf))

        self._avgdl = sum(self._doc_lens) / max(self.n_docs, 1)
        self._idf = {
            term: math.log(1.0 + (self.n_docs - len(postings) + 0.5) / (len(postings) + 0.5))
            for term, postings in self._postings.items()
        }

    @classmethod
    def from_jsonl(cls, chunks_path: Path = Path("data/clean/chunks.jsonl")) -> BM25Index:
        """Load all child chunk records from chunks.jsonl into an in-memory BM25Index."""
        chunks: list[dict[str, Any]] = []
        if chunks_path.exists():
            with chunks_path.open(encoding="utf-8") as fh:
                for line in fh:
                    if line.strip():
                        chunks.append(json.loads(line))
        return cls(chunks)

    def search(self, query: str, limit: int = 25) -> list[tuple[float, dict[str, Any]]]:
        """Score only chunks sharing at least one query token and return top-N (score, chunk)."""
        q_tokens = tokenize_bilingual(query)
        if not q_tokens or self.n_docs == 0:
            return []

        scores: dict[int, float] = defaultdict(float)
        # Walk inverted posting lists instead of scanning all 3,528 documents.
        for term in q_tokens:
            postings = self._postings.get(term)
            if not postings:
                continue
            idf = self._idf[term]
            for doc_idx, tf in postings:
                dl = self._doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * (dl / self._avgdl))
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom

        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)[:limit]
        return [(score, self.chunks[doc_idx]) for doc_idx, score in ranked]

    def __len__(self) -> int:
        return self.n_docs
