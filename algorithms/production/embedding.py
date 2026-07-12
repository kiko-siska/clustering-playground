"""Mirrors api/ingestion/deduplication/embedding.py.

_SIMILARITY_THRESHOLD = 0.85 is copied verbatim (embedding.py:18).

There is no pure-Python function to copy for the comparison itself — production
computes it inside a raw SQL query via pgvector's `<=>` (cosine distance)
operator: `1 - (a.embedding <=> CAST(:vec AS vector)) >= :threshold`. That
`1 - cosine_distance` is exactly cosine similarity, so `cosine_similarity()`
below is the mathematical equivalent, not a paraphrase — for identically
normalized vectors, `cosine_similarity(a, b) == 1 - (a <=> b)`. If you change
the threshold here, copy the number back to embedding.py's _SIMILARITY_THRESHOLD;
there's no function body to sync since production's comparison lives in SQL.
"""
from __future__ import annotations

import numpy as np

_SIMILARITY_THRESHOLD = 0.85


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)
