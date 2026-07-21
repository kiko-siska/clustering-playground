#!/usr/bin/env python3
"""Diagnostic for the AND-gate recall collapse Natan flagged (ADR-012 follow-up).

For every REAL duplicate pair and every synthetic hard-negative pair in the
HELD-OUT split (same split as every prior validation round: train_frac=0.7,
seed=42), compute the two raw signals the confirm gate combines:
  - lemma_jaccard(title_a, title_b)  (pairwise, mirrors the cluster-union
    comparison closely when a cluster has few members, which is the case for
    nearly every real story-group in this dataset)
  - entity overlap, using PRODUCTION-FIDELITY entities (own_entities_by_article
    -- i.e. each article's OWN classification result, not the free
    heuristic-for-every-article proxy the earlier, more optimistic playground
    rounds relied on -- see redesigned_clustering.py's production_fidelity_mode
    docstring for why that distinction matters)

...and buckets each pair into exactly one of: lemma-only, entity-only, both,
neither. This tells us precisely how much recall the AND-gate is discarding
(pairs that pass exactly one signal) versus how much of the hard-negative
resistance depends on requiring both.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from algorithms.my_clustering import _lemma_bag, _lemma_bag_jaccard
from algorithms.production.ner import entities_confirm_same_story
from tune_gray_zone_real import split_by_group

DATA_PATH = Path(__file__).parent / "data" / "realworld" / "labeled_dataset.json"
_LEMMA_FLOOR = 0.20
_MIN_ENTITY_OVERLAP = 2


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


def real_pairs(articles: list[dict]) -> list[tuple[dict, dict]]:
    by_cluster: dict[str, list[dict]] = {}
    for a in articles:
        if a.get("provenance") == "real_collected":
            by_cluster.setdefault(a["cluster_id"], []).append(a)
    pairs = []
    for members in by_cluster.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append((members[i], members[j]))
    return pairs


def hard_negative_pairs(articles: list[dict]) -> list[tuple[dict, dict]]:
    by_key: dict[str, list[dict]] = {}
    for a in articles:
        key = a.get("hard_negative_pair_key")
        if key:
            by_key.setdefault(key, []).append(a)
    pairs = []
    for members in by_key.values():
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                pairs.append((members[i], members[j]))
    return pairs


def bucket(pairs: list[tuple[dict, dict]], own_entities: dict) -> dict:
    counts = Counter()
    detail = []
    for a, b in pairs:
        lemma_a = _lemma_bag(a.get("original_title", ""), a.get("language", "sk"))
        lemma_b = _lemma_bag(b.get("original_title", ""), b.get("language", "sk"))
        lemma_score = _lemma_bag_jaccard(lemma_a, lemma_b)
        lemma_ok = lemma_score >= _LEMMA_FLOOR

        ent_a = own_entities.get(a["id"])
        ent_b = own_entities.get(b["id"])
        entity_confirm = entities_confirm_same_story(ent_a, ent_b, min_overlap=_MIN_ENTITY_OVERLAP)
        entity_ok = entity_confirm is True
        entity_veto = entity_confirm is False

        if lemma_ok and entity_ok:
            bucket_name = "both"
        elif lemma_ok and not entity_ok:
            bucket_name = "lemma_only"
        elif entity_ok and not lemma_ok:
            bucket_name = "entity_only"
        else:
            bucket_name = "neither"
        counts[bucket_name] += 1
        if entity_veto:
            counts["entity_explicit_veto"] += 1
        if entity_confirm is None:
            counts["entity_unavailable"] += 1
        detail.append((a["id"], b["id"], round(lemma_score, 3), entity_confirm, bucket_name))
    return {"counts": counts, "detail": detail, "total": len(pairs)}


def main() -> None:
    articles, own_entities = load()
    _, held_out = split_by_group(articles, 0.7, 42)

    real = real_pairs(held_out)
    hard_neg = hard_negative_pairs(held_out)

    print(f"HELD-OUT split (train_frac=0.7, seed=42): {len(real)} real duplicate pairs, "
          f"{len(hard_neg)} hard-negative pairs\n")

    for label, pairs in (("REAL DUPLICATE", real), ("HARD-NEGATIVE", hard_neg)):
        result = bucket(pairs, own_entities)
        c = result["counts"]
        total = result["total"]
        print(f"=== {label} pairs (n={total}) ===")
        print(f"  both (lemma AND entity confirm)     : {c['both']:3d}  ({c['both']/total:.1%})" if total else "  n/a")
        print(f"  lemma-only (entity fails/unavailable): {c['lemma_only']:3d}  ({c['lemma_only']/total:.1%})" if total else "")
        print(f"  entity-only (lemma below floor)      : {c['entity_only']:3d}  ({c['entity_only']/total:.1%})" if total else "")
        print(f"  neither                              : {c['neither']:3d}  ({c['neither']/total:.1%})" if total else "")
        print(f"  (of which explicit entity veto=False): {c['entity_explicit_veto']:3d}")
        print(f"  (of which entity unavailable=None)   : {c['entity_unavailable']:3d}")
        print(f"  AND-gate would confirm (both)        : {c['both']}/{total} = {c['both']/total:.1%} recall-eligible" if total else "")
        print(f"  OR-gate would confirm (lemma or ent)  : {c['both']+c['lemma_only']+c['entity_only']}/{total} = "
              f"{(c['both']+c['lemma_only']+c['entity_only'])/total:.1%}" if total else "")
        print()


if __name__ == "__main__":
    main()
