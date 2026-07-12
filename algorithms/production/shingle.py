"""VERBATIM COPY of the pure functions in api/ingestion/deduplication/shingle.py
(lines ~21-78 — stopword lists, _SHINGLE_SIZE, _DEFAULT_THRESHOLD, _normalize_title,
compute_shingles, jaccard). Names, constants, and bodies are unchanged. Not
copied: the ShingleChecker class (lines 84-141), which issues a SQL SELECT
against `clusters`/`articles` — that data access is reimplemented as a plain
Python loop in production/cascade.py, but the comparison logic below is
exactly what ShingleChecker calls.

To apply a change: copy the edited constant/function body back into
api/ingestion/deduplication/shingle.py at the same name.
"""
from __future__ import annotations

import re

_SK_STOPWORDS = frozenset({
    "a", "aj", "ak", "ale", "alebo", "ani", "aký", "čo", "či", "ďalší",
    "ho", "i", "ich", "je", "jeho", "jej", "ju", "k", "kde", "keď",
    "ktorý", "len", "na", "nad", "nie", "no", "o", "od", "po", "pod",
    "pri", "s", "sa", "si", "sú", "ta", "tak", "ten", "to", "u", "v",
    "vo", "z", "za", "zo", "sme", "ste", "som", "bude", "boli", "bol",
    "bola", "bolo",
})

_CS_STOPWORDS = frozenset({
    "a", "ale", "ani", "co", "i", "je", "jen", "jej", "ji", "jsem",
    "jsou", "k", "kde", "kdo", "když", "na", "nad", "ne", "nebo", "no",
    "od", "po", "pod", "také", "tak", "ten", "to", "u", "v", "ve",
    "z", "za", "ze", "bylo", "byl", "byla",
})

_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for",
    "from", "had", "has", "have", "he", "her", "him", "his", "i", "in",
    "is", "it", "its", "of", "on", "or", "she", "that", "the", "their",
    "them", "they", "this", "to", "was", "we", "were", "which", "who",
    "will", "with", "you", "your",
})

_STOPWORDS: dict[str, frozenset[str]] = {
    "sk": _SK_STOPWORDS,
    "cs": _CS_STOPWORDS,
    "en": _EN_STOPWORDS,
}

_SHINGLE_SIZE = 3
_DEFAULT_THRESHOLD = 0.55


def _normalize_title(title: str, language: str) -> list[str]:
    """Lowercase, strip punctuation, remove stopwords."""
    stopwords = _STOPWORDS.get(language, _EN_STOPWORDS)
    tokens = re.sub(r"[^\w\s]", " ", title.lower()).split()
    return [t for t in tokens if t not in stopwords and len(t) > 1]


def compute_shingles(tokens: list[str], size: int = _SHINGLE_SIZE) -> frozenset[tuple[str, ...]]:
    if len(tokens) < size:
        return frozenset({tuple(tokens)}) if tokens else frozenset()
    return frozenset(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def jaccard(a: frozenset[tuple[str, ...]], b: frozenset[tuple[str, ...]]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)
