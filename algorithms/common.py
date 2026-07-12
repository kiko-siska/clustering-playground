"""Shared types + convenience wrappers for playground clustering algorithms.

The actual verbatim-ported production logic lives in algorithms/production/
(shingle.py, ner.py, embedding.py, cascade.py) — see that package's docstring
for what "verbatim" means here. This module just re-exports the pieces used
across the playground (evaluate.py, app.py, my_clustering.py) plus a couple
of small convenience wrappers that aren't themselves copy-paste-back targets.
"""
from __future__ import annotations

from algorithms.production.cascade import ClusteringResult, Decision, decide_pair
from algorithms.production.embedding import cosine_similarity
from algorithms.production.ner import entities_confirm_same_story
from algorithms.production.shingle import _normalize_title as normalize_title
from algorithms.production.shingle import compute_shingles, jaccard

__all__ = [
    "ClusteringResult",
    "Decision",
    "decide_pair",
    "cosine_similarity",
    "entities_confirm_same_story",
    "normalize_title",
    "compute_shingles",
    "jaccard",
    "title_shingle_similarity",
]


def title_shingle_similarity(title_a: str, title_b: str, language: str = "sk") -> float:
    """Convenience wrapper: normalize + shingle + jaccard two raw titles."""
    a = compute_shingles(normalize_title(title_a, language))
    b = compute_shingles(normalize_title(title_b, language))
    return jaccard(a, b)
