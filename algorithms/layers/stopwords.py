"""Layer 2: stopword removal — operates on LEMMA tokens (output of layers/lemmatize.py).

Why the Slovak stopword set is lemmatized, not reused as-is: the surface-form
list in algorithms/production/shingle.py (_SK_STOPWORDS) contains inflected
forms like "je", "sú", "som", "ste", "sme", "bol", "bola", "bolo", "boli",
"bude" (all lemmatize to "byť") and "ho", "jeho", "jej", "ju", "ich" (lemmatize
to "on"/"ona"/"oni"). If Layer 1 already converted a token to "byť" and this
layer still filtered against the surface-form set, "byť" would NOT be in that
set and would silently survive as a false "content word". So the Slovak set
is lemmatized once (cached) at first use via the same Layer-1 pipeline —
that's also the actual payoff of lemmatizing before stopword removal: one
"byť" entry now catches every conjugated form instead of needing all of them
listed by hand.

Czech/English sets are reused as-is (not lemmatized here): no Czech lemma
model is wired up in this playground, and English inflection is minimal
enough that the existing surface-form list is a reasonable approximation.
"""
from __future__ import annotations

from algorithms.layers.lemmatize import lemmatize
from algorithms.production.shingle import _CS_STOPWORDS, _EN_STOPWORDS, _SK_STOPWORDS

_lemma_stopword_cache: frozenset[str] | None = None


def _sk_lemma_stopwords() -> frozenset[str]:
    global _lemma_stopword_cache
    if _lemma_stopword_cache is None:
        lemmas: set[str] = set()
        for word in _SK_STOPWORDS:
            lemmas.update(lemmatize(word))
        _lemma_stopword_cache = frozenset(lemmas)
    return _lemma_stopword_cache


_STOPWORDS_BY_LANGUAGE: dict[str, frozenset[str]] = {
    "cs": _CS_STOPWORDS,
    "en": _EN_STOPWORDS,
}


def remove_stopwords(tokens: list[str], language: str = "sk") -> list[str]:
    """Drop stopwords + single-char tokens from a lemmatized token list.

    For "sk", filters against the lemmatized stopword set (see module
    docstring for why). Other languages fall back to the surface-form sets
    from algorithms/production/shingle.py, unchanged.
    """
    stopwords = _sk_lemma_stopwords() if language == "sk" else _STOPWORDS_BY_LANGUAGE.get(language, _EN_STOPWORDS)
    return [t for t in tokens if t not in stopwords and len(t) > 1]
