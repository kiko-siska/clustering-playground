"""Your clustering experiment goes here.

This file is the one you're meant to edit. It's pre-filled with a working
example (agglomerative clustering over embedding cosine distance) so the
playground runs end-to-end out of the box — replace `run()` with whatever
you actually want to try. Keep the same signature (list[dict] articles in,
ClusteringResult out) and both evaluate.py and app.py will pick it up
automatically.

NOTE: this example is embedding-only. data/articles.json is generated WITHOUT
embeddings by default (see README) — run against that default and every
article gets its own singleton "cluster" (0 real signal, not a bug). Either
generate/export a with-embeddings dataset first, or edit `run()` to use
title/text/timestamp signals instead (see algorithms/production/shingle.py
and ner.py for the exact production primitives to build on).

Each article dict has (see data/articles.json / README.md for full schema):
    id, original_title, original_body, language, ingested_ts,
    agency_external_id, source_url, content_hash, embedding (list[float] | None),
    cluster_id (PRODUCTION ground truth — don't feed this into your algorithm,
    only use it afterwards for comparison), is_cluster_representative
"""
from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from algorithms.common import ClusteringResult

DEFAULT_DISTANCE_THRESHOLD = 0.15  # 1 - cosine_similarity; smaller = stricter


def run(
    articles: list[dict],
    *,
    distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD,
) -> ClusteringResult:
    """Example: single-pass agglomerative clustering on embedding cosine
    distance, ignoring title/entity signals entirely (unlike the production
    cascade). Articles without an embedding become their own singleton
    cluster. This is a deliberately simple starting point, not a proposal —
    edit freely.
    """
    with_embedding = [a for a in articles if a.get("embedding") is not None]
    without_embedding = [a for a in articles if a.get("embedding") is None]

    assignments: dict[str, str] = {}

    if with_embedding:
        vectors = np.array([a["embedding"] for a in with_embedding])
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms

        clustering = AgglomerativeClustering(
            n_clusters=None,
            distance_threshold=distance_threshold,
            metric="cosine",
            linkage="average",
        )
        labels = clustering.fit_predict(vectors)
        for article, label in zip(with_embedding, labels, strict=True):
            assignments[article["id"]] = f"my-{label}"

    next_label = (max(labels) + 1) if with_embedding else 0
    for i, article in enumerate(without_embedding):
        assignments[article["id"]] = f"my-singleton-{next_label + i}"

    return ClusteringResult(
        assignments=assignments,
        params={"distance_threshold": distance_threshold},
        name="my_clustering",
    )
