"""Composes the normalization layers in order:

    raw text --[Layer 1: lemmatize.py]--> lemma tokens
              --[Layer 2: stopwords.py]--> lemma tokens, stopwords removed

Layer 1 must run before Layer 2 — see stopwords.py's docstring for why
running it the other way around (or lemmatizing but matching against the old
surface-form stopword list) silently under-removes.

This is an experimental alternative to
algorithms/production/shingle.py::_normalize_title, which never lemmatizes.
Nothing here is wired into algorithms/production/, algorithms/baseline.py, or
the cascade — use it from algorithms/my_clustering.py to try it out, and see
README's "Plugging a validated change back" before treating a result as
production-ready.
"""
from __future__ import annotations

from algorithms.layers.lemmatize import lemmatize
from algorithms.layers.stopwords import remove_stopwords


def normalize(text: str, language: str = "sk") -> list[str]:
    """Layer 1 then Layer 2: text -> lemmatized, stopword-free tokens."""
    return remove_stopwords(lemmatize(text), language=language)
