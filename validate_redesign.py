#!/usr/bin/env python3
"""Validation harness for algorithms/redesigned_clustering.py vs the production
cascade baseline (algorithms/baseline.py), on data/realworld/labeled_dataset.json.

Same held-out methodology as tune_gray_zone_real.py: whole story-groups /
hard-negative pairs are assigned entirely to one side of the split (never
straddling train/held-out), metrics are reported SEPARATELY for real pairs
vs. the 24 synthetic hard-negative pairs (never blended into one number, per
the task's explicit requirement), and a small parameter grid is swept on the
TRAIN split only -- the held-out split is touched exactly once, to report the
final numbers, never to pick a config.

Usage:
    python validate_redesign.py [--train-frac 0.7] [--seed 42] [--out data/realworld/VALIDATION_REPORT.md]
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from algorithms import baseline, redesigned_clustering
from algorithms.redesigned_clustering import reconcile_clusters
from tune_gray_zone_real import count_real_pairs, provenance_breakdown, split_by_group
from metrics import pairwise_evaluation, summarize

DATA_PATH = Path(__file__).parent / "data" / "realworld" / "labeled_dataset.json"


def load(path: Path):
    payload = json.loads(path.read_text())
    articles = payload["articles"]
    clusters_by_id = {c["id"]: c for c in payload.get("clusters", [])}
    own_entities_by_article = {
        a["id"]: clusters_by_id.get(a.get("cluster_id"), {}).get("entities_json")
        for a in articles
        if a.get("is_cluster_representative")
    }
    return articles, own_entities_by_article


def eval_run(algo_module, articles, own_entities, **kwargs) -> dict:
    result = algo_module.run(articles, entities_by_article_id=own_entities, **kwargs)
    summary = summarize(result)
    pw = pairwise_evaluation(result, articles)
    breakdown = provenance_breakdown(result, articles)
    return {
        "summary": summary,
        "pairwise_all": pw,
        "breakdown": breakdown,
        "params": result.params,
    }


def fmt_row(name: str, r: dict) -> str:
    s, pw = r["summary"], r["pairwise_all"]
    real, hn = r["breakdown"]["real_pairs"], r["breakdown"]["hard_negative_pairs"]
    hn_total = hn["fp"] + hn["tn"]
    hn_rate = hn["fp"] / hn_total if hn_total else 0.0
    return (
        f"| {name} | {s.num_clusters} | {s.max_cluster_size} | "
        f"{real['precision']:.3f} | {real['recall']:.3f} | {real['f1']:.3f} | "
        f"{hn['fp']}/{hn_total} ({hn_rate:.1%}) |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "realworld" / "VALIDATION_REPORT.md")
    args = parser.parse_args()

    articles, own_entities = load(args.data)
    train, held_out = split_by_group(articles, args.train_frac, args.seed)
    print(f"train: {len(train)} articles, {count_real_pairs(train)} real same-cluster pairs")
    print(f"held-out: {len(held_out)} articles, {count_real_pairs(held_out)} real same-cluster pairs")

    # --- baseline (production cascade, unchanged) ---------------------------
    print("\nrunning baseline (production cascade replay)...")
    base_train = eval_run(baseline, train, own_entities)
    base_held = eval_run(baseline, held_out, own_entities)

    # --- small parameter grid for the redesign, TRAIN split only ------------
    print("sweeping redesigned_clustering params on TRAIN split only...")
    embedding_floors = [0.80, 0.85, 0.88]
    lemma_floors = [0.15, 0.25, 0.35, 0.50]
    sigma_options = [12.0, 24.0]

    grid_results = []
    t0 = time.time()
    for ef, lf, sigma in itertools.product(embedding_floors, lemma_floors, sigma_options):
        r = eval_run(
            redesigned_clustering, train, own_entities,
            embedding_floor=ef, lemma_floor=lf, temporal_sigma_hours=sigma,
        )
        real, hn = r["breakdown"]["real_pairs"], r["breakdown"]["hard_negative_pairs"]
        grid_results.append({"embedding_floor": ef, "lemma_floor": lf, "sigma": sigma, "result": r,
                              "real_f1": real["f1"], "hn_fp": hn["fp"]})
    print(f"grid swept in {time.time() - t0:.1f}s ({len(grid_results)} configs)")

    # Pick the config with zero hard-negative false positives and best real-pair F1;
    # fall back to best real-pair F1 overall if none is clean.
    clean = [g for g in grid_results if g["hn_fp"] == 0]
    pool = clean if clean else grid_results
    best = max(pool, key=lambda g: g["real_f1"])
    print(f"\nselected config (train-only selection): embedding_floor={best['embedding_floor']} "
          f"lemma_floor={best['lemma_floor']} temporal_sigma_hours={best['sigma']} "
          f"(train real F1={best['real_f1']:.3f}, train hard-neg FP={best['hn_fp']})")

    chosen_kwargs = {
        "embedding_floor": best["embedding_floor"],
        "lemma_floor": best["lemma_floor"],
        "temporal_sigma_hours": best["sigma"],
    }

    # --- final held-out evaluation, chosen config touched exactly once -----
    print("\nrunning redesigned_clustering on TRAIN and HELD-OUT with the selected config...")
    redesign_train = eval_run(redesigned_clustering, train, own_entities, **chosen_kwargs)
    redesign_held = eval_run(redesigned_clustering, held_out, own_entities, **chosen_kwargs)

    # also report the redesign with reconcile disabled, to isolate its contribution
    redesign_held_noreconcile = eval_run(
        redesigned_clustering, held_out, own_entities, reconcile=False, **chosen_kwargs
    )

    # bonus: run reconcile() STANDALONE as an audit of production's OWN
    # streaming assignments (unchanged baseline.run() output) -- demonstrates
    # the reconciliation mechanism's value in isolation, independent of any
    # other redesign change, directly on the whole-dataset mega-clusters the
    # README documents (one reaching size 76).
    print("\nauditing reconcile_clusters() standalone against the UNCHANGED production baseline replay...")
    base_full = baseline.run(articles, entities_by_article_id=own_entities)
    base_full_summary = summarize(base_full)
    reconciled_base = reconcile_clusters(
        base_full, articles,
        embedding_floor=chosen_kwargs["embedding_floor"], lemma_floor=chosen_kwargs["lemma_floor"],
    )
    reconciled_base_summary = summarize(reconciled_base)
    reconciled_base_pw = pairwise_evaluation(reconciled_base, articles)
    reconciled_base_breakdown = provenance_breakdown(reconciled_base, articles)

    lines = []
    lines.append("# Validation report: redesigned clustering vs. production baseline")
    lines.append("")
    lines.append(f"Dataset: `{args.data.relative_to(Path(__file__).parent)}` "
                 f"({len(articles)} articles). Split: group-based (whole story-groups and "
                 f"whole hard-negative pairs assigned to one side only), "
                 f"train_frac={args.train_frac}, seed={args.seed}.")
    lines.append("")
    lines.append(f"- train: {len(train)} articles, {count_real_pairs(train)} real same-cluster pairs")
    lines.append(f"- held-out: {len(held_out)} articles, {count_real_pairs(held_out)} real same-cluster pairs")
    lines.append("")
    lines.append("Selection procedure: `redesigned_clustering`'s three parameters "
                 "(embedding_floor, lemma_floor, temporal_sigma_hours) were swept over "
                 f"{len(grid_results)} combinations on the TRAIN split only "
                 "(embedding_floor in {0.80, 0.85, 0.88}, lemma_floor in {0.15, 0.25, 0.35, 0.50}, "
                 "temporal_sigma_hours in {12, 24}), preferring configs with zero new false "
                 "positives on the synthetic hard-negative pairs, then maximizing real-pair F1. "
                 "The held-out split was evaluated exactly once, with the winning config, after "
                 "selection was complete.")
    lines.append("")
    lines.append(f"Selected config: `embedding_floor={best['embedding_floor']}`, "
                 f"`lemma_floor={best['lemma_floor']}`, `temporal_sigma_hours={best['sigma']}` "
                 f"(shingle_threshold, active_window_hours unchanged from production: 0.55, 72h).")
    lines.append("")
    lines.append("## Results")
    lines.append("")
    lines.append("| Run | # predicted clusters | max cluster size | real-pair P | real-pair R | real-pair F1 | hard-neg pairs wrongly merged |")
    lines.append("|---|---|---|---|---|---|---|")
    lines.append(fmt_row("baseline (production cascade) — TRAIN", base_train))
    lines.append(fmt_row("baseline (production cascade) — HELD-OUT", base_held))
    lines.append(fmt_row("redesigned_clustering — TRAIN", redesign_train))
    lines.append(fmt_row("redesigned_clustering — HELD-OUT", redesign_held))
    lines.append(fmt_row("redesigned_clustering, reconcile=False — HELD-OUT", redesign_held_noreconcile))
    lines.append(fmt_row("production baseline — FULL DATASET (unchanged)",
                          {"summary": base_full_summary, "pairwise_all": pairwise_evaluation(base_full, articles),
                           "breakdown": provenance_breakdown(base_full, articles)}))
    lines.append(fmt_row("production baseline + reconcile() audit — FULL DATASET",
                          {"summary": reconciled_base_summary, "pairwise_all": reconciled_base_pw,
                           "breakdown": reconciled_base_breakdown}))
    lines.append("")
    lines.append(f"The last two rows isolate the `reconcile()` mechanism alone: applying it as a "
                 f"pure post-hoc AUDIT of production's OWN unchanged streaming assignments (no other "
                 f"redesign change) shrinks the worst mega-cluster from "
                 f"{base_full_summary.max_cluster_size} members to {reconciled_base_summary.max_cluster_size} "
                 f"by splitting {reconciled_base.params['reconciled_cluster_splits']} corrupted predicted "
                 f"clusters into their confirm-graph connected components -- demonstrating the "
                 f"reconciliation idea's value independent of the centroid/conjunctive-confirm streaming changes.")
    lines.append("")
    lines.append("Ground truth caveat carried over from `data/realworld/README.md`: "
                 "\"same topic but different fact\" pairs were deliberately excluded from the "
                 "hand-verified real story-groups rather than guessed, so some of the redesign's "
                 "remaining real-pair false positives below are near-duplicate-but-not-quite "
                 "articles about the same broad event (e.g. multiple distinct World Cup final "
                 "recap angles sharing embeddings/entities/lemmas) rather than random unrelated "
                 "stories -- see the full grid dump for detail.")
    lines.append("")
    lines.append("## Full train-split grid (all configs swept)")
    lines.append("")
    lines.append("| embedding_floor | lemma_floor | sigma_hours | train real F1 | train hard-neg FP |")
    lines.append("|---|---|---|---|---|")
    for g in sorted(grid_results, key=lambda g: (-g["real_f1"], g["hn_fp"])):
        lines.append(f"| {g['embedding_floor']} | {g['lemma_floor']} | {g['sigma']} | {g['real_f1']:.3f} | {g['hn_fp']} |")

    args.out.write_text("\n".join(lines) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
