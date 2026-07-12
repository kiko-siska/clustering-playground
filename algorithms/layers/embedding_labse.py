"""Experimental alternative to production's Step 4 embedding.

Production's real embedding pipeline (api/ai/embedder.py) already uses
intfloat/multilingual-e5-large — a genuinely multilingual model that handles
Slovak natively, trained on ~100 languages. This module is not "fixing" an
English-only model; it's an alternative signal (LaBSE — Language-agnostic
BERT Sentence Embedding, sentence-transformers/LaBSE, trained explicitly for
cross-lingual sentence similarity across 109 languages) to compare against it.

Computed LIVE from title+body text, matching production's exact input
construction (api/clusters/service.py:90 — f"{article.original_title}
{article.original_body}"), rather than reading the precomputed `embedding`
field on the article dict. This means it also works on datasets exported
with --no-embeddings, where Step 4 is otherwise skipped entirely.

768-dim — NOT comparable to e5-large's 1024-dim vectors, never mix the two
spaces. cosine_similarity() itself (production/embedding.py) is dimension-
agnostic and reused as-is; it's only meaningful between two vectors from the
SAME model.

Threshold does not transfer: production's 0.85 is calibrated for e5-large's
score distribution (see ADR-009 — same-story pairs there ranged 0.87-0.98,
confirmed-different pairs scored up to 0.87). A same/different spot check on
real data for THIS model: a confirmed same-story pair (the Trnave train
collision) scored ~0.85 cosine, a clearly-different pair scored ~0.21 —
reasonable separation, but don't reuse 0.85 as if it means the same thing
here; recalibrate before trusting a threshold in this space.
"""
from __future__ import annotations

from functools import lru_cache

_MODEL_NAME = "sentence-transformers/LaBSE"
_model = None


def _get_model():
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer

        _model = SentenceTransformer(_MODEL_NAME)
    return _model


@lru_cache(maxsize=4096)
def _embed_cached(text: str) -> tuple[float, ...]:
    """Cached: run_stream compares one article against every active cluster
    candidate, so the same representative's text gets embedded repeatedly
    across a full-dataset replay — model inference is too slow to redo."""
    vector = _get_model().encode(text, normalize_embeddings=True)
    return tuple(vector.tolist())


def embed_article(title: str, body: str | None) -> list[float]:
    """Embed title+body exactly like production constructs its embedding
    input (api/clusters/service.py: f"{title} {body}")."""
    text = f"{title} {body or ''}".strip()
    return list(_embed_cached(text))
