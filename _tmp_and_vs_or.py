#!/usr/bin/env python3
"""Ad hoc: compare OR-gate (validated default) vs AND-gate (require_both_signals)
on the held-out split, using the already-selected TRAIN config. Answers Natan's
question of whether an even tighter conjunction helps. Not committed to the repo
long-term -- a quick side-by-side for the report."""
from __future__ import annotations

import json
from pathlib import Path

from algorithms import redesigned_clustering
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


def eval_run(articles, own_entities, **kwargs) -> dict:
    result = redesigned_clustering.run(articles, entities_by_article_id=own_entities, **kwargs)
    summary = summarize(result)
    pw = pairwise_evaluation(result, articles)
    breakdown = provenance_breakdown(result, articles)
    return {"summary": summary, "pairwise_all": pw, "breakdown": breakdown}


def fmt_row(name, r):
    s = r["summary"]
    real, hn = r["breakdown"]["real_pairs"], r["breakdown"]["hard_negative_pairs"]
    hn_total = hn["fp"] + hn["tn"]
    hn_rate = hn["fp"] / hn_total if hn_total else 0.0
    print(f"{name:55s} clusters={s.num_clusters:4d} max_size={s.max_cluster_size:3d} "
          f"real P={real['precision']:.3f} R={real['recall']:.3f} F1={real['f1']:.3f}  "
          f"hard-neg FP={hn['fp']}/{hn_total} ({hn_rate:.1%})")


articles, own_entities = load(DATA_PATH)
train, held_out = split_by_group(articles, 0.7, 42)

chosen = dict(embedding_floor=0.85, lemma_floor=0.15, temporal_sigma_hours=12.0)

print("--- selected config (embedding_floor=0.85 lemma_floor=0.15 sigma=12.0) ---")
fmt_row("OR-gate (validated default) -- HELD-OUT", eval_run(held_out, own_entities, **chosen))
fmt_row("AND-gate (require_both_signals) -- HELD-OUT", eval_run(held_out, own_entities, require_both_signals=True, **chosen))

print()
print("--- tighter embedding floor 0.90, same lemma/sigma ---")
tight = dict(embedding_floor=0.90, lemma_floor=0.15, temporal_sigma_hours=12.0)
fmt_row("OR-gate, floor=0.90 -- HELD-OUT", eval_run(held_out, own_entities, **tight))
fmt_row("AND-gate, floor=0.90 -- HELD-OUT", eval_run(held_out, own_entities, require_both_signals=True, **tight))

print()
print("--- tighter lemma floor 0.35, same embedding/sigma ---")
tight2 = dict(embedding_floor=0.85, lemma_floor=0.35, temporal_sigma_hours=12.0)
fmt_row("OR-gate, lemma_floor=0.35 -- HELD-OUT", eval_run(held_out, own_entities, **tight2))
fmt_row("AND-gate, lemma_floor=0.35 -- HELD-OUT", eval_run(held_out, own_entities, require_both_signals=True, **tight2))
