"""Public entry point for the production-cascade replay. Thin wrapper around
algorithms/production/cascade.py::run_stream — see that module for the actual
step-by-step logic (verbatim-ported from api/clusters/service.py::find_cluster_for
and api/ingestion/deduplication/*.py). Kept as a separate module so
evaluate.py/app.py can pick between this and my_clustering.py by name
(`importlib.import_module(f"algorithms.{algo_name}")`).
"""
from __future__ import annotations

from algorithms.production.cascade import ClusteringResult, run_stream


def run(
    articles: list[dict],
    *,
    shingle_threshold: float = 0.55,
    embedding_threshold: float = 0.85,
    ner_min_overlap: int = 2,
    ner_window_hours: float = 2.0,
    active_window_hours: float = 72.0,
    use_ner: bool = False,
    use_embedding: bool = True,
    use_lemma_shingles: bool = False,
    use_labse_embedding: bool = False,
    evaluate_all_layers: bool = False,
    entities_by_article_id: dict[str, object] | None = None,
) -> ClusteringResult:
    return run_stream(
        articles,
        shingle_threshold=shingle_threshold,
        embedding_threshold=embedding_threshold,
        ner_min_overlap=ner_min_overlap,
        ner_window_hours=ner_window_hours,
        active_window_hours=active_window_hours,
        use_ner=use_ner,
        use_embedding=use_embedding,
        use_lemma_shingles=use_lemma_shingles,
        use_labse_embedding=use_labse_embedding,
        evaluate_all_layers=evaluate_all_layers,
        entities_by_article_id=entities_by_article_id,
    )
