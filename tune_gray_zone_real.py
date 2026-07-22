#!/usr/bin/env python3
"""2026-07-20 follow-up #3: re-run the SAME gray-zone grid search as
tune_gray_zone.py, but against data/realworld/labeled_dataset.json --
78 REAL cross-source duplicate pairs (35 hand-verified story groups across
sita, aktuality.sk, sme.sk, teraz.sk/TASR, ceskenoviny.cz/CTK, Reuters, AP,
pravda.sk) plus 24 deliberately adversarial SYNTHETIC hard-negative pairs
(shared boilerplate phrasing, different real events) plus ~355 real singleton
articles as true-negative filler. See data/realworld/build_dataset.py,
story_groups.py, synthetic_hard_negatives.py for exactly how this was built,
and README.md's dev-DB caveat (100% of its 966 clusters have
unique_agency_count=1 -- this file is what replaces that unusable ground
truth with real positive examples).

Same method as tune_gray_zone.py: precompute every pairwise signal once per
split, sweep thresholds as cheap boolean masking, then re-validate the best
candidates with a REAL algorithms.my_clustering.run() streaming replay. NEW
here: the split keeps hard-negative PAIRS together (both members on the same
side) using the same group-based logic as cluster-based splitting, and every
metric is reported separately for real_collected vs synthetic_hard_negative
provenance, per the task's requirement not to blend a real-world finding with
an adversarial one.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from algorithms import my_clustering
from algorithms.production.ner import entities_confirm_same_story
from algorithms.production.shingle import _DEFAULT_THRESHOLD, _normalize_title, compute_shingles, jaccard
from metrics import pairwise_evaluation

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


def split_group_key(article: dict) -> str:
    """Group key for train/held-out assignment. Real articles group by
    cluster_id (a whole duplicate-group never straddles the split, same as
    tune_gray_zone.py). Synthetic hard-negative articles group by their
    hard_negative_pair_key instead of cluster_id (each is its own singleton
    cluster) so a designed adversarial PAIR is always evaluated together on
    one side -- splitting a hard-negative pair across train/held-out would
    make it untestable on either side."""
    if article.get("provenance") == "synthetic_hard_negative":
        return f"hn:{article['hard_negative_pair_key']}"
    return f"cl:{article['cluster_id']}"


def split_by_group(articles: list[dict], train_frac: float, seed: int):
    group_ids = sorted({split_group_key(a) for a in articles})
    rng = random.Random(seed)
    rng.shuffle(group_ids)
    n_train = int(len(group_ids) * train_frac)
    train_groups = set(group_ids[:n_train])
    train, held_out = [], []
    for a in articles:
        (train if split_group_key(a) in train_groups else held_out).append(a)
    return train, held_out


def count_real_pairs(articles: list[dict]) -> int:
    sizes = Counter(a["cluster_id"] for a in articles if a.get("provenance") == "real_collected")
    return sum(s * (s - 1) // 2 for s in sizes.values())


class PrecomputedSplit:
    """All pairwise signals for one split, computed once (mirrors
    tune_gray_zone.py's class of the same name)."""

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

        provenance = [a.get("provenance") for a in articles]
        self.both_real = np.array([[provenance[i] == provenance[j] == "real_collected" for j in range(n)] for i in range(n)])
        hn_key = [a.get("hard_negative_pair_key") for a in articles]
        self.hard_neg_pair = np.array([
            [bool(hn_key[i]) and hn_key[i] == hn_key[j] and i != j for j in range(n)] for i in range(n)
        ])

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
        self.entity_confirm = np.zeros((n, n), dtype=object)
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                self.entity_confirm[i, j] = entities_confirm_same_story(own_ent[i], own_ent[j])

        self.baseline_hit = self.shingle_hit | (self.cosine >= 0.85)
        self.eligible = (self.hours <= 72.0) & ~np.eye(n, dtype=bool)

    def grid_score(self, mode: str, low: float, high: float, lemma_floor: float, same_day: float | None):
        in_gray = (self.cosine >= low) & (self.cosine < high) & self.eligible
        if same_day is not None:
            in_gray = in_gray & (self.hours <= same_day)

        lemma_confirms = self.lemma_jaccard >= lemma_floor
        entity_confirms = self.entity_confirm == True  # noqa: E712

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
        new_fires = np.triu(new_fires, k=1)
        new_tp = int((new_fires & self.same_cluster).sum())
        new_fp = int((new_fires & ~self.same_cluster).sum())
        new_fp_hard_neg = int((new_fires & self.hard_neg_pair).sum())
        return new_tp, new_fp, new_fp_hard_neg


def provenance_breakdown(result, articles: list[dict]) -> dict:
    """Pairwise precision/recall/F1, computed separately for:
      - real_pairs: both articles are real_collected (this is where the 78
        genuine duplicate pairs AND the large real-singleton true-negative
        pool live)
      - hard_negative_pairs: exactly the 24 designed adversarial pairs (all
        should be DIFFERENT clusters -- any merge is a false positive by
        construction)
    Cross real/synthetic pairs are excluded from both (not a meaningful
    comparison -- a real article and a synthetic one were never going to be
    the same story, that's a trivial true negative, not informative)."""
    by_id = {a["id"]: a for a in articles}
    ids = [a["id"] for a in articles if a["id"] in result.assignments]

    def eval_subset(predicate) -> dict:
        tp = fp = fn = tn = 0
        for i in range(len(ids)):
            ai = by_id[ids[i]]
            for j in range(i + 1, len(ids)):
                aj = by_id[ids[j]]
                if not predicate(ai, aj):
                    continue
                same_truth = ai["cluster_id"] == aj["cluster_id"]
                same_pred = result.assignments[ids[i]] == result.assignments[ids[j]]
                if same_truth and same_pred:
                    tp += 1
                elif same_truth and not same_pred:
                    fn += 1
                elif not same_truth and same_pred:
                    fp += 1
                else:
                    tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1}

    real_pred = lambda a, b: a.get("provenance") == "real_collected" and b.get("provenance") == "real_collected"
    hard_neg_pred = lambda a, b: (
        a.get("hard_negative_pair_key") and a.get("hard_negative_pair_key") == b.get("hard_negative_pair_key")
    )
    return {
        "real_pairs": eval_subset(real_pred),
        "hard_negative_pairs": eval_subset(hard_neg_pred),
    }


def real_run_eval(articles, entities_by_article_id, **kwargs):
    result = my_clustering.run(articles, entities_by_article_id=entities_by_article_id, **kwargs)
    pw = pairwise_evaluation(result, articles)
    breakdown = provenance_breakdown(result, articles)
    return pw, breakdown


def print_breakdown(label: str, breakdown: dict) -> None:
    r = breakdown["real_pairs"]
    h = breakdown["hard_negative_pairs"]
    print(f"  [{label}] REAL pairs (genuine dup + real filler): "
          f"P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} "
          f"TP={r['tp']} FP={r['fp']} FN={r['fn']} TN={r['tn']}", flush=True)
    print(f"  [{label}] SYNTHETIC hard-negative pairs (should NEVER merge): "
          f"{h['fp']} incorrectly merged / {h['fp'] + h['tn']} total "
          f"(false-positive rate={h['fp']/(h['fp']+h['tn']) if (h['fp']+h['tn']) else 0:.3f})", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    articles, own_entities = load(args.data)
    train, held_out = split_by_group(articles, args.train_frac, args.seed)
    print(f"train: {len(train)} articles, {count_real_pairs(train)} real same-cluster pairs", flush=True)
    print(f"held-out: {len(held_out)} articles, {count_real_pairs(held_out)} real same-cluster pairs", flush=True)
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
                    tp, fp, fp_hard_neg = pc_train.grid_score(mode, low, high, lemma_floor, same_day)
                    results.append({
                        "mode": mode, "low": low, "high": high, "lemma_floor": lemma_floor,
                        "same_day": same_day, "new_tp": tp, "new_fp": fp, "new_fp_hard_neg": fp_hard_neg,
                    })

    print(f"grid points evaluated (approximate, pairwise, TRAIN split): {len(results)}", flush=True)
    nonzero_tp = [r for r in results if r["new_tp"] > 0]
    print(f"configs with ANY new_tp > 0: {len(nonzero_tp)} / {len(results)}", flush=True)
    for r in sorted(nonzero_tp, key=lambda r: -r["new_tp"])[:10]:
        print(f"  {r}", flush=True)

    strictly_better = [r for r in results if r["new_tp"] > 0 and r["new_fp"] == 0]
    print(f"\nconfigs with new TP and ZERO new FP of ANY kind (real or hard-negative), approximate pairwise screen: {len(strictly_better)}", flush=True)
    for r in sorted(strictly_better, key=lambda r: -r["new_tp"])[:20]:
        print(f"  {r}", flush=True)

    print("\ntop 20 configs by new_tp - new_fp (any tradeoff, TRAIN split):", flush=True)
    for r in sorted(results, key=lambda r: -(r["new_tp"] - r["new_fp"]))[:20]:
        print(f"  {r}", flush=True)

    # baseline (real run, mode inert -- conjunction with impossible floors == production cascade unchanged)
    print("\n=== BASELINE (production cascade unchanged, real streaming replay) ===", flush=True)
    base_train, base_train_bd = real_run_eval(train, own_entities, mode="conjunction",
                                               conjunction_embedding_floor=1.1, conjunction_lemma_floor=1.1)
    base_held, base_held_bd = real_run_eval(held_out, own_entities, mode="conjunction",
                                             conjunction_embedding_floor=1.1, conjunction_lemma_floor=1.1)
    print_breakdown("train", base_train_bd)
    print_breakdown("held-out", base_held_bd)

    if strictly_better:
        candidates = sorted(strictly_better, key=lambda r: -r["new_tp"])[:5]
        print(f"\n--- validating top {len(candidates)} zero-new-FP (approximate) candidates with REAL streaming run() ---", flush=True)
        for r in candidates:
            print(f"\nconfig: {r}", flush=True)
            pw_train, bd_train = real_run_eval(
                train, own_entities, mode=r["mode"], gray_zone_low=r["low"], gray_zone_high=r["high"],
                gray_zone_lemma_floor=r["lemma_floor"], require_same_day_hours=r["same_day"],
            )
            pw_held, bd_held = real_run_eval(
                held_out, own_entities, mode=r["mode"], gray_zone_low=r["low"], gray_zone_high=r["high"],
                gray_zone_lemma_floor=r["lemma_floor"], require_same_day_hours=r["same_day"],
            )
            print(f"  REAL train (all pairs):    P={pw_train.precision:.3f} R={pw_train.recall:.3f} F1={pw_train.f1:.3f} "
                  f"TP={pw_train.true_positive_pairs} FP={pw_train.false_positive_pairs} FN={pw_train.false_negative_pairs}", flush=True)
            print_breakdown("train", bd_train)
            print(f"  REAL held-out (all pairs): P={pw_held.precision:.3f} R={pw_held.recall:.3f} F1={pw_held.f1:.3f} "
                  f"TP={pw_held.true_positive_pairs} FP={pw_held.false_positive_pairs} FN={pw_held.false_negative_pairs}", flush=True)
            print_breakdown("held-out", bd_held)
    else:
        print("\nNo config produced new true positives with zero new false positives (real OR hard-negative) "
              "in the approximate pairwise screen on the TRAIN split. Nothing worth validating with a real run.", flush=True)


if __name__ == "__main__":
    main()
