#!/usr/bin/env python3
"""CLI: run a clustering algorithm over data/articles.json and print metrics.

Usage:
    python evaluate.py --algo baseline
    python evaluate.py --algo my_clustering --data data/articles.json
"""
from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from algorithms.production.cascade import decide_pair
from metrics import agreement_with_production, mismatched_clusters, pairwise_evaluation, summarize


def load_dataset(path: Path) -> tuple[list[dict], dict, dict]:
    """Returns (articles, own_entities_by_article, cluster_entities_by_cluster_id).

    own_entities_by_article: article_id -> entities_json, ONLY for articles
    that are their cluster's representative — a representative's cluster
    entities_json was genuinely derived from classifying that exact article,
    a faithful non-circular proxy for "this article's own fresh entities"
    (what production's incoming-article side of Step 3 uses). Everyone else
    gets no entry here -> Step 3 skipped for them as the INCOMING article,
    same graceful degradation production applies pre-classification.

    cluster_entities_by_cluster_id: cluster_id -> entities_json, unrestricted
    — a cluster's entities_json is a property of the CLUSTER, available
    regardless of which member you're comparing against (what production's
    candidate side of Step 3 uses)."""
    payload = json.loads(path.read_text())
    clusters_by_id = {c["id"]: c for c in payload.get("clusters", [])}
    own_entities_by_article = {
        a["id"]: clusters_by_id.get(a.get("cluster_id"), {}).get("entities_json")
        for a in payload["articles"]
        if a.get("is_cluster_representative")
    }
    cluster_entities_by_cluster_id = {cid: c.get("entities_json") for cid, c in clusters_by_id.items()}
    return payload["articles"], own_entities_by_article, cluster_entities_by_cluster_id


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algo", default="baseline", help="module name under algorithms/ (baseline | my_clustering)")
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data" / "articles.json")
    parser.add_argument("--show-mismatches", action="store_true", help="print over-merge/over-split groups")
    parser.add_argument(
        "--pair", nargs=2, metavar=("ARTICLE_ID_A", "ARTICLE_ID_B"),
        help="skip clustering entirely; run the cascade decision for exactly this pair and print the verdict",
    )
    args = parser.parse_args()

    if not args.data.exists():
        raise SystemExit(
            f"{args.data} not found — run export_data.py (real data) or "
            f"generate_sample_data.py (synthetic data) first."
        )

    articles, own_entities_by_article, cluster_entities_by_cluster_id = load_dataset(args.data)

    if args.pair:
        by_id = {a["id"]: a for a in articles}
        id_a, id_b = args.pair
        if id_a not in by_id or id_b not in by_id:
            raise SystemExit(f"article id not found in {args.data} (check --pair values)")
        article_a, article_b = by_id[id_a], by_id[id_b]
        decision = decide_pair(
            article_a, article_b,
            article_entities=own_entities_by_article.get(id_a),
            candidate_entities=cluster_entities_by_cluster_id.get(article_b.get("cluster_id")),
        )
        print(f"A: {article_a['original_title']!r}")
        print(f"B: {article_b['original_title']!r}")
        print(f"\nverdict: {'SAME STORY' if decision.matched else 'different stories'} "
              f"(step: {decision.step or 'none matched'})")
        print(f"scores: {decision.scores}")
        print(f"production ground truth: {'same cluster' if article_a['cluster_id'] == article_b['cluster_id'] else 'different clusters'}")
        return
    algo = importlib.import_module(f"algorithms.{args.algo}")
    run_kwargs = {"entities_by_article_id": own_entities_by_article} if args.algo == "baseline" else {}
    result = algo.run(articles, **run_kwargs)

    summary = summarize(result)
    print(f"=== {result.name} ===")
    print(f"params: {result.params}")
    print(f"clusters: {summary.num_clusters}  articles: {summary.num_articles}  "
          f"avg size: {summary.avg_cluster_size:.2f}  max size: {summary.max_cluster_size}  "
          f"singletons: {summary.singleton_count}")

    agreement = agreement_with_production(result, articles)
    print(
        "vs production — ARI: %.3f  homogeneity: %.3f  completeness: %.3f  v-measure: %.3f"
        % (
            agreement.adjusted_rand_index,
            agreement.homogeneity,
            agreement.completeness,
            agreement.v_measure,
        )
    )
    print("(Note: production clustering has known false positives/negatives — see ADR-009. "
          "High agreement isn't proof of correctness.)")

    pw = pairwise_evaluation(result, articles)
    print(
        "\npairwise same-cluster decision — precision: %.3f  recall: %.3f  f1: %.3f  "
        "(TP=%d FP=%d FN=%d TN=%d)"
        % (pw.precision, pw.recall, pw.f1, pw.true_positive_pairs, pw.false_positive_pairs,
           pw.false_negative_pairs, pw.true_negative_pairs)
    )
    print("(This is the \"is this pair a cluster or not\" evaluation — precision: of the pairs "
          "you merged, how many production also merged; recall: of the pairs production merged, "
          "how many you caught.)")

    if args.show_mismatches:
        mismatches = mismatched_clusters(result, articles)
        print(f"\n{len(mismatches)} mismatched group(s):")
        for row in mismatches:
            print(f"  - {row['issue']}")
            for m in row["members"]:
                print(f"      {m}")


if __name__ == "__main__":
    main()
