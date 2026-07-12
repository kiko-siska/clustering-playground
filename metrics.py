"""Metrics for comparing a playground ClusteringResult against the production
cluster_id assignments loaded from data/articles.json.

Important caveat (see docs/ADRs/ADR-009.md): production clustering itself is
known to have both false positives (wrongly merged) and false negatives
(wrongly split) stories, especially in the 0.80-0.88 embedding-similarity
band. High agreement with production is NOT the same as "correct" — always
sanity-check flagged mismatches by reading the actual titles in the GUI
before trusting a metric.
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.metrics import (
    adjusted_rand_score,
    completeness_score,
    homogeneity_score,
    v_measure_score,
)
from sklearn.metrics.cluster import pair_confusion_matrix

from algorithms.common import ClusteringResult


@dataclass
class ClusterSummary:
    num_clusters: int
    num_articles: int
    avg_cluster_size: float
    max_cluster_size: int
    singleton_count: int


@dataclass
class AgreementMetrics:
    adjusted_rand_index: float
    homogeneity: float
    completeness: float
    v_measure: float


@dataclass
class PairwiseEvaluation:
    """Answers "is this pair of articles the same story or not" as a binary
    classification problem, evaluated over every pair in the dataset against
    production's cluster_id as ground truth. This is the metric to use when
    you want to know how good the cluster/no-cluster DECISION is, as opposed
    to the cluster-level ARI/V-measure above (which score the whole
    partition). precision = of the pairs you said were the same story, how
    many production also grouped together. recall = of the pairs production
    grouped together, how many you caught."""

    true_positive_pairs: int
    false_positive_pairs: int
    false_negative_pairs: int
    true_negative_pairs: int
    precision: float
    recall: float
    f1: float


def pairwise_evaluation(result: ClusteringResult, articles: list[dict]) -> PairwiseEvaluation:
    article_ids = [a["id"] for a in articles if a["id"] in result.assignments]
    predicted = [result.assignments[aid] for aid in article_ids]
    by_id = {a["id"]: a for a in articles}
    truth = [by_id[aid]["cluster_id"] for aid in article_ids]

    # pair_confusion_matrix: C[1,1] = pairs together in both, C[0,1] = pairs
    # together in `predicted` only (false positive), C[1,0] = together in
    # `truth` only (false negative), C[0,0] = together in neither.
    c = pair_confusion_matrix(truth, predicted)
    tn, fp, fn, tp = int(c[0, 0]), int(c[0, 1]), int(c[1, 0]), int(c[1, 1])
    # pair_confusion_matrix counts ordered pairs (i,j) and (j,i) separately;
    # halve for a human-readable unordered-pair count.
    tn, fp, fn, tp = tn // 2, fp // 2, fn // 2, tp // 2

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

    return PairwiseEvaluation(
        true_positive_pairs=tp,
        false_positive_pairs=fp,
        false_negative_pairs=fn,
        true_negative_pairs=tn,
        precision=precision,
        recall=recall,
        f1=f1,
    )


def summarize(result: ClusteringResult) -> ClusterSummary:
    from collections import Counter

    sizes = Counter(result.assignments.values())
    n = len(result.assignments)
    return ClusterSummary(
        num_clusters=len(sizes),
        num_articles=n,
        avg_cluster_size=(n / len(sizes)) if sizes else 0.0,
        max_cluster_size=max(sizes.values()) if sizes else 0,
        singleton_count=sum(1 for v in sizes.values() if v == 1),
    )


def agreement_with_production(
    result: ClusteringResult, articles: list[dict]
) -> AgreementMetrics:
    """Compare against each article's production `cluster_id`."""
    article_ids = [a["id"] for a in articles if a["id"] in result.assignments]
    predicted = [result.assignments[aid] for aid in article_ids]
    truth = [
        next(a["cluster_id"] for a in articles if a["id"] == aid) for aid in article_ids
    ]
    return AgreementMetrics(
        adjusted_rand_index=adjusted_rand_score(truth, predicted),
        homogeneity=homogeneity_score(truth, predicted),
        completeness=completeness_score(truth, predicted),
        v_measure=v_measure_score(truth, predicted),
    )


def mismatched_clusters(
    result: ClusteringResult, articles: list[dict]
) -> list[dict]:
    """Group articles by predicted cluster label and flag any predicted
    cluster whose members span more than one production cluster_id (a
    potential over-merge), or any production cluster split across multiple
    predicted labels (a potential over-split). Returns a list of dicts ready
    for display in the GUI/CLI.
    """
    by_id = {a["id"]: a for a in articles}

    from collections import defaultdict

    predicted_groups: dict[str, list[str]] = defaultdict(list)
    for article_id, label in result.assignments.items():
        predicted_groups[label].append(article_id)

    rows: list[dict] = []
    for label, member_ids in predicted_groups.items():
        if len(member_ids) < 2:
            continue
        truth_labels = {by_id[m]["cluster_id"] for m in member_ids}
        if len(truth_labels) > 1:
            rows.append({
                "predicted_cluster": label,
                "issue": "over-merge (spans multiple production clusters)",
                "members": [
                    {"id": m, "title": by_id[m]["original_title"], "production_cluster_id": by_id[m]["cluster_id"]}
                    for m in member_ids
                ],
            })

    production_groups: dict[str, set[str]] = defaultdict(set)
    for article_id, article in by_id.items():
        if article_id in result.assignments:
            production_groups[article["cluster_id"]].add(result.assignments[article_id])
    for prod_cluster_id, predicted_labels in production_groups.items():
        if len(predicted_labels) > 1:
            member_ids = [
                aid for aid, a in by_id.items()
                if a["cluster_id"] == prod_cluster_id and aid in result.assignments
            ]
            if len(member_ids) > 1:
                rows.append({
                    "predicted_cluster": None,
                    "issue": f"over-split (production cluster {prod_cluster_id} split across {len(predicted_labels)} predicted clusters)",
                    "members": [
                        {"id": m, "title": by_id[m]["original_title"], "predicted_cluster": result.assignments[m]}
                        for m in member_ids
                    ],
                })

    return rows
