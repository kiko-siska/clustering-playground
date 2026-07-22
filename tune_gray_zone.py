#!/usr/bin/env python3
"""2026-07-20 follow-up: grid search for a gray-zone confirm signal, with a
train/held-out split so results aren't reported on the same data they were
tuned on.

Split: whole PRODUCTION CLUSTERS (not individual articles) are randomly
assigned to train or held-out, so no same-cluster pair straddles the split.

Design note (v2): the first version of this script called
algorithms.my_clustering.run() once per grid point, which re-did the full
O(n^2) pairwise embedding/lemma/entity comparison from scratch every time —
over 1000 grid points x a full stream replay each, it never finished in
reasonable time. This version computes every pairwise signal (cosine,
lemma-bag jaccard, entity confirm, hours-apart, baseline shingle/embedding
hit) ONCE per split, then sweeps the grid as cheap boolean masking over
those precomputed arrays. This is a PAIRWISE APPROXIMATION — it ignores the
streaming algorithm's transitive "join the best-scoring active cluster"
effects (e.g. A merging into B's cluster via a fresh rule can change what C
sees as its best candidate later). The final chosen candidate(s) are always
re-validated with a real algorithms.my_clustering.run() replay (the actual
streaming algorithm), on both train and held-out, before being reported.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from pathlib import Path

import numpy as np

from algorithms import my_clustering
from algorithms.production.ner import entities_confirm_same_story
from algorithms.production.shingle import _DEFAULT_THRESHOLD, _normalize_title, compute_shingles, jaccard
from metrics import pairwise_evaluation


def load(path: Path):
    payload = json.loads(path.read_text())
    all_articles = payload["articles"]
    articles = [a for a in all_articles if a.get("cluster_id") is not None]
    dropped = len(all_articles) - len(articles)
    if dropped:
        print(f"(dropped {dropped} article(s) with cluster_id IS NULL — dev/QA fixtures, not real data)", flush=True)
    clusters_by_id = {c["id"]: c for c in payload.get("clusters", [])}
    own_entities_by_article = {
        a["id"]: clusters_by_id.get(a.get("cluster_id"), {}).get("entities_json")
        for a in articles
        if a.get("is_cluster_representative")
    }
    return articles, own_entities_by_article


def split_by_cluster(articles: list[dict], train_frac: float, seed: int):
    cluster_ids = sorted({a["cluster_id"] for a in articles if a.get("cluster_id")})
    rng = random.Random(seed)
    rng.shuffle(cluster_ids)
    n_train = int(len(cluster_ids) * train_frac)
    train_clusters = set(cluster_ids[:n_train])
    train, held_out = [], []
    for a in articles:
        (train if a["cluster_id"] in train_clusters else held_out).append(a)
    return train, held_out


def count_pairs(articles: list[dict]) -> int:
    from collections import Counter
    sizes = Counter(a["cluster_id"] for a in articles if a.get("cluster_id"))
    return sum(s * (s - 1) // 2 for s in sizes.values())


class PrecomputedSplit:
    """All pairwise signals for one split, computed once."""

    def __init__(self, articles: list[dict], entities_by_article_id: dict):
        from datetime import datetime

        self.articles = articles
        n = len(articles)
        self.n = n

        emb = np.array([a["embedding"] for a in articles], dtype=np.float64)
        emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        self.cosine = emb @ emb.T

        ts = [datetime.fromisoformat(a["ingested_ts"]) for a in articles]
        self.hours = np.zeros((n, n))
        for i in range(n):
            for j in range(n):
                self.hours[i, j] = abs((ts[i] - ts[j]).total_seconds()) / 3600.0

        cids = [a["cluster_id"] for a in articles]
        self.same_cluster = np.array([[cids[i] == cids[j] for j in range(n)] for i in range(n)])

        shingles = [compute_shingles(_normalize_title(a.get("original_title", ""), a.get("language", "sk"))) for a in articles]
        self.shingle_hit = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                s = jaccard(shingles[i], shingles[j]) if shingles[i] else 0.0
                if s >= _DEFAULT_THRESHOLD:
                    self.shingle_hit[i, j] = True

        lemma_bags = [my_clustering._lemma_bag(a.get("original_title", ""), a.get("language", "sk")) for a in articles]
        self.lemma_jaccard = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                s = my_clustering._lemma_bag_jaccard(lemma_bags[i], lemma_bags[j])
                self.lemma_jaccard[i, j] = self.lemma_jaccard[j, i] = s

        own_ent = [entities_by_article_id.get(a["id"]) for a in articles]
        self.entity_confirm = np.zeros((n, n), dtype=object)  # True/False/None
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                self.entity_confirm[i, j] = entities_confirm_same_story(own_ent[i], own_ent[j])

        self.baseline_hit = self.shingle_hit | (self.cosine >= 0.85)
        # candidate-eligible per production's 72h active window
        self.eligible = (self.hours <= 72.0) & ~np.eye(n, dtype=bool)

    def grid_score(self, mode: str, low: float, high: float, lemma_floor: float, same_day: float | None):
        in_gray = (self.cosine >= low) & (self.cosine < high) & self.eligible
        if same_day is not None:
            in_gray = in_gray & (self.hours <= same_day)

        lemma_confirms = self.lemma_jaccard >= lemma_floor
        entity_confirms = self.entity_confirm == True  # noqa: E712 (elementwise mask, not identity on a scalar)

        if mode == "gray_zone_confirm":
            fires = in_gray & lemma_confirms
        elif mode == "gray_zone_entity_confirm":
            fires = in_gray & entity_confirms
        elif mode == "gray_zone_lemma_or_entity":
            fires = in_gray & (lemma_confirms | entity_confirms)
        elif mode == "gray_zone_lemma_and_entity":
            fires = in_gray & lemma_confirms & entity_confirms
        else:
            raise ValueError(mode)

        new_fires = fires & ~self.baseline_hit
        new_fires = np.triu(new_fires, k=1)  # unordered pairs only
        new_tp = int((new_fires & self.same_cluster).sum())
        new_fp = int((new_fires & ~self.same_cluster).sum())
        return new_tp, new_fp


def real_run_eval(articles, entities_by_article_id, **kwargs) -> tuple:
    result = my_clustering.run(articles, entities_by_article_id=entities_by_article_id, **kwargs)
    pw = pairwise_evaluation(result, articles)
    return pw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "data" / "articles_full.json")
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    articles, own_entities = load(args.data)
    train, held_out = split_by_cluster(articles, args.train_frac, args.seed)
    print(f"train: {len(train)} articles, {count_pairs(train)} same-cluster pairs", flush=True)
    print(f"held-out: {len(held_out)} articles, {count_pairs(held_out)} same-cluster pairs", flush=True)
    print("precomputing pairwise signals for train split...", flush=True)
    pc_train = PrecomputedSplit(train, own_entities)
    print("precomputing pairwise signals for held-out split...", flush=True)
    pc_held = PrecomputedSplit(held_out, own_entities)
    print("precompute done.\n", flush=True)

    modes = [
        "gray_zone_confirm",
        "gray_zone_entity_confirm",
        "gray_zone_lemma_or_entity",
        "gray_zone_lemma_and_entity",
    ]
    gray_lows = [0.75, 0.78, 0.80, 0.82]
    gray_highs = [0.85, 0.87, 0.90, 0.93]
    lemma_floors = [0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
    same_day_options = [None, 24.0, 48.0]

    results = []
    for mode in modes:
        for low, high in itertools.product(gray_lows, gray_highs):
            if low >= high:
                continue
            floors = lemma_floors if mode != "gray_zone_entity_confirm" else [lemma_floors[0]]
            for lemma_floor in floors:
                for same_day in same_day_options:
                    tp, fp = pc_train.grid_score(mode, low, high, lemma_floor, same_day)
                    results.append({
                        "mode": mode, "low": low, "high": high, "lemma_floor": lemma_floor,
                        "same_day": same_day, "new_tp": tp, "new_fp": fp,
                    })

    print(f"grid points evaluated (approximate, pairwise): {len(results)}", flush=True)
    max_tp_config = max(results, key=lambda r: r["new_tp"])
    print(f"\nmax new_tp found ANYWHERE in the grid (any fp cost): {max_tp_config}", flush=True)
    nonzero_tp = [r for r in results if r["new_tp"] > 0]
    print(f"configs with ANY new_tp > 0 (regardless of fp): {len(nonzero_tp)} / {len(results)}", flush=True)
    for r in sorted(nonzero_tp, key=lambda r: -r['new_tp'])[:10]:
        print(f"  {r}", flush=True)

    strictly_better = [r for r in results if r["new_tp"] > 0 and r["new_fp"] == 0]
    print(f"\nconfigs with new TP and ZERO new FP (approximate pairwise screen): {len(strictly_better)}", flush=True)
    for r in sorted(strictly_better, key=lambda r: -r["new_tp"])[:20]:
        print(f"  {r}", flush=True)

    print("\ntop 20 configs by new_tp - new_fp (any tradeoff):", flush=True)
    for r in sorted(results, key=lambda r: -(r["new_tp"] - r["new_fp"]))[:20]:
        print(f"  {r}", flush=True)

    # baseline (real run, mode inert)
    base_train = real_run_eval(train, own_entities, mode="conjunction",
                                conjunction_embedding_floor=1.1, conjunction_lemma_floor=1.1)
    base_held = real_run_eval(held_out, own_entities, mode="conjunction",
                               conjunction_embedding_floor=1.1, conjunction_lemma_floor=1.1)
    print(f"\n[real run] train baseline: P={base_train.precision:.3f} R={base_train.recall:.3f} F1={base_train.f1:.3f} "
          f"TP={base_train.true_positive_pairs} FP={base_train.false_positive_pairs} FN={base_train.false_negative_pairs}", flush=True)
    print(f"[real run] held-out baseline: P={base_held.precision:.3f} R={base_held.recall:.3f} F1={base_held.f1:.3f} "
          f"TP={base_held.true_positive_pairs} FP={base_held.false_positive_pairs} FN={base_held.false_negative_pairs}", flush=True)

    if strictly_better:
        candidates = sorted(strictly_better, key=lambda r: -r["new_tp"])[:5]
        print(f"\n--- validating top {len(candidates)} zero-new-FP (approximate) candidates with REAL run() ---", flush=True)
        for r in candidates:
            pw_train_real = real_run_eval(
                train, own_entities, mode=r["mode"], gray_zone_low=r["low"], gray_zone_high=r["high"],
                gray_zone_lemma_floor=r["lemma_floor"], require_same_day_hours=r["same_day"],
            )
            pw_held_real = real_run_eval(
                held_out, own_entities, mode=r["mode"], gray_zone_low=r["low"], gray_zone_high=r["high"],
                gray_zone_lemma_floor=r["lemma_floor"], require_same_day_hours=r["same_day"],
            )
            print(f"config: {r}", flush=True)
            print(f"  REAL train: P={pw_train_real.precision:.3f} R={pw_train_real.recall:.3f} F1={pw_train_real.f1:.3f} "
                  f"TP={pw_train_real.true_positive_pairs} FP={pw_train_real.false_positive_pairs} FN={pw_train_real.false_negative_pairs}", flush=True)
            print(f"  REAL held-out: P={pw_held_real.precision:.3f} R={pw_held_real.recall:.3f} F1={pw_held_real.f1:.3f} "
                  f"TP={pw_held_real.true_positive_pairs} FP={pw_held_real.false_positive_pairs} FN={pw_held_real.false_negative_pairs}", flush=True)
            print(flush=True)
    else:
        print("\nNo config produced new true positives with zero new false positives in the "
              "approximate pairwise screen. Nothing worth validating with a real run.", flush=True)


if __name__ == "__main__":
    main()
