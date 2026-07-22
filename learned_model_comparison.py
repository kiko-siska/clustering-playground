#!/usr/bin/env python3
"""ADR-012 follow-up: does a learned linear combination of (cosine, lemma
Jaccard, entity overlap count, temporal proximity) beat the hand-tuned
graduated/flat confirm rule?

Rationale for trying this (Miranda et al. 2018's Rank-SVM, Staykovski et al.
2021's Weighted Similarity Model both use a learned linear combination of
exactly these signal families rather than a hand-set boolean gate) -- see
ADR-012 for the full citation and the decision on whether to ship it.

Method: logistic regression (scikit-learn, already a dev dependency of this
playground) on PAIRWISE features, fit on TRAIN pairs only, thresholded and
evaluated on HELD-OUT pairs exactly once -- same split, same discipline as
every other round in this repo. This is a PAIRWISE evaluation (article vs
article), not wired into the streaming replay's cluster-centroid mechanics --
an explicit simplification, flagged here and in the ADR, done for tractability
under this timeline. It answers "does a learned combination separate real
duplicates from hard negatives better than the hand rule, given the same
inputs" -- a fair, if not fully architecture-matched, comparison.

Features per pair (a, b):
  - cosine similarity (embedding)
  - lemma_jaccard(title_a, title_b)
  - entity_overlap_count (raw count of shared entities, production-fidelity:
    only available when BOTH sides have own_entities_by_article; else 0 with
    a separate "entities_known" flag)
  - entities_known (both sides classified) -- because a raw 0-count for
    "unknown" and "confirmed disjoint" must not be conflated (this is the
    same tri-state distinction the whole ADR-012 diagnostic round is about)
  - hours apart (time proximity)

Trained on ALL pairs within the active window (matches real candidate
generation), both real-duplicate and hard-negative pairs from TRAIN, plus a
sample of real true-negative pairs (unrelated real articles) so the model
sees genuine negatives, not just the adversarial ones.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from algorithms.my_clustering import _lemma_bag, _lemma_bag_jaccard
from tune_gray_zone_real import split_by_group

DATA_PATH = Path(__file__).parent / "data" / "realworld" / "labeled_dataset.json"
_ACTIVE_WINDOW_HOURS = 72.0


def load():
    payload = json.loads(DATA_PATH.read_text())
    articles = payload["articles"]
    clusters_by_id = {c["id"]: c for c in payload.get("clusters", [])}
    own_entities = {
        a["id"]: clusters_by_id.get(a.get("cluster_id"), {}).get("entities_json")
        for a in articles
        if a.get("is_cluster_representative")
    }
    return articles, own_entities


def _flatten(entities_json) -> set[str] | None:
    if not isinstance(entities_json, dict):
        return None
    flat: set[str] = set()
    for v in entities_json.values():
        if isinstance(v, list):
            flat.update(str(x).lower() for x in v)
    return flat


_CANDIDATE_COSINE_FLOOR = 0.80  # matches redesigned_clustering.py's DEFAULT_EMBEDDING_FLOOR ballpark


def build_pairwise_dataset(articles: list[dict], own_entities: dict, *, candidates_only: bool = True):
    """Pairs among *articles* within the active window. Label: 1 if same
    ground-truth cluster_id (real duplicate), 0 otherwise (includes hard
    negatives AND ordinary unrelated real articles -- genuine negatives).

    candidates_only=True (default) restricts to pairs that already clear a
    coarse embedding-cosine floor -- mirrors how the confirm gate is actually
    invoked in production/the streaming replay: it never runs on wildly
    unrelated pairs, only on candidates a cheap upstream filter already
    surfaced. Without this restriction, a learned model has to separate 55
    positives from ~57,000 pairs dominated by trivially-unrelated negatives,
    which is a much harder (and unrepresentative) problem than what the
    confirm gate actually solves in practice.
    """
    from datetime import datetime

    n = len(articles)
    ts = [datetime.fromisoformat(a["ingested_ts"]) for a in articles]
    lemma_bags = [_lemma_bag(a.get("original_title", ""), a.get("language", "sk")) for a in articles]
    emb = np.array([a["embedding"] for a in articles], dtype=np.float64)
    emb = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    ent = [_flatten(own_entities.get(a["id"])) for a in articles]

    X, y, meta = [], [], []
    for i in range(n):
        for j in range(i + 1, n):
            hours = abs((ts[i] - ts[j]).total_seconds()) / 3600.0
            if hours > _ACTIVE_WINDOW_HOURS:
                continue
            cosine = float(emb[i] @ emb[j])
            if candidates_only and cosine < _CANDIDATE_COSINE_FLOOR:
                continue
            lemma_score = _lemma_bag_jaccard(lemma_bags[i], lemma_bags[j])
            if ent[i] is not None and ent[j] is not None:
                entities_known = 1.0
                overlap = len(ent[i] & ent[j])
            else:
                entities_known = 0.0
                overlap = 0.0
            same = articles[i]["cluster_id"] == articles[j]["cluster_id"]
            X.append([cosine, lemma_score, overlap, entities_known, hours])
            y.append(1 if same else 0)
            meta.append((articles[i], articles[j]))
    return np.array(X), np.array(y), meta


def evaluate(meta, y_true, y_pred) -> dict:
    real_tp = real_fp = real_fn = 0
    hn_fp = hn_tn = 0
    for (a, b), truth, pred in zip(meta, y_true, y_pred, strict=True):
        both_real = a.get("provenance") == "real_collected" and b.get("provenance") == "real_collected"
        hn_pair = (
            a.get("hard_negative_pair_key")
            and a.get("hard_negative_pair_key") == b.get("hard_negative_pair_key")
        )
        if both_real:
            if truth and pred:
                real_tp += 1
            elif truth and not pred:
                real_fn += 1
            elif not truth and pred:
                real_fp += 1
        if hn_pair:
            if pred:
                hn_fp += 1
            else:
                hn_tn += 1
    precision = real_tp / (real_tp + real_fp) if (real_tp + real_fp) else 1.0
    recall = real_tp / (real_tp + real_fn) if (real_tp + real_fn) else 1.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    hn_total = hn_fp + hn_tn
    return {
        "precision": precision, "recall": recall, "f1": f1,
        "tp": real_tp, "fp": real_fp, "fn": real_fn,
        "hn_fp": hn_fp, "hn_total": hn_total,
    }


def main() -> None:
    articles, own_entities = load()
    train, held_out = split_by_group(articles, 0.7, 42)

    X_train, y_train, meta_train = build_pairwise_dataset(train, own_entities)
    X_held, y_held, meta_held = build_pairwise_dataset(held_out, own_entities)

    print(f"TRAIN pairwise dataset: {len(y_train)} pairs ({int(y_train.sum())} positive)")
    print(f"HELD-OUT pairwise dataset: {len(y_held)} pairs ({int(y_held.sum())} positive)")

    # class_weight="balanced": positives are still a minority even after
    # restricting to candidate pairs -- without rebalancing, a trivial
    # "always predict negative" model would score misleadingly well.
    # StandardScaler: cosine (~0.8-1.0), lemma_jaccard (~0-1), entity_overlap
    # (0-5ish raw count), hours (0-72) are on very different scales, which
    # would otherwise distort the L2-regularized logistic regression's
    # coefficient magnitudes.
    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(X_train, y_train)

    print("\nLearned coefficients (standardized) [cosine, lemma_jaccard, "
          "entity_overlap_count, entities_known, hours_apart]:")
    clf = model.named_steps["logisticregression"]
    print(" ", np.round(clf.coef_[0], 3), "intercept:", round(clf.intercept_[0], 3))

    # Threshold sweep on TRAIN only (predict_proba >= threshold), pick the
    # threshold with the best TRAIN F1 among those with zero TRAIN hard-neg
    # false positives -- same selection discipline as every other round.
    train_proba = model.predict_proba(X_train)[:, 1]
    best_threshold, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.05):
        pred = train_proba >= t
        m = evaluate(meta_train, y_train, pred)
        if m["hn_fp"] == 0 and m["f1"] > best_f1:
            best_f1, best_threshold = m["f1"], t
    print(f"\nSelected threshold (train-only): {best_threshold:.2f} (train F1={best_f1:.3f})")

    held_proba = model.predict_proba(X_held)[:, 1]
    held_pred = held_proba >= best_threshold
    m = evaluate(meta_held, y_held, held_pred)
    print(f"\nHELD-OUT (touched once): P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
          f"real TP={m['tp']} FP={m['fp']} FN={m['fn']}  hard-neg FP={m['hn_fp']}/{m['hn_total']}")

    # Also report at the DEFAULT 0.5 threshold, unselected, for reference.
    held_pred_default = held_proba >= 0.5
    m2 = evaluate(meta_held, y_held, held_pred_default)
    print(f"HELD-OUT @ default 0.5 threshold: P={m2['precision']:.3f} R={m2['recall']:.3f} "
          f"F1={m2['f1']:.3f} hard-neg FP={m2['hn_fp']}/{m2['hn_total']}")


if __name__ == "__main__":
    main()
