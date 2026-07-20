#!/usr/bin/env python3
"""Build data/realworld/labeled_dataset.json — the real-world duplicate/hard-
negative dataset for the 2026-07-20 follow-up (see tune_gray_zone.py's
docstring for why the dev-DB ground truth was unusable: 100% of its 966
clusters have unique_agency_count=1, zero genuine cross-agency duplicates).

Combines three sources into ONE file, same schema evaluate.py/my_clustering.py/
tune_gray_zone.py already expect ({"articles": [...], "clusters": [...]}):

  1. REAL cross-source duplicate groups (story_groups.py) — hand-verified by
     reading data/realworld/raw_feeds.json (453 items from sita, aktuality.sk,
     sme.sk, teraz.sk/TASR, ceskenoviny.cz/CTK, Reuters, AP, pravda.sk).
  2. All OTHER real fetched items NOT in a duplicate group, as singleton
     clusters — real true-negative filler, exactly like production's
     mostly-singleton corpus, so pairwise precision is measured against a
     realistic negative pool, not just the hand-picked hard negatives.
  3. SYNTHETIC hard-negative pairs (synthetic_hard_negatives.py) — each
     member its own singleton cluster (they are NOT the same story), tagged
     with a shared hard_negative_pair_key + category for reporting.

Every article gets a REAL intfloat/multilingual-e5-large embedding, using the
exact same input construction as production
(api/ai/embedder.py: `f"query: {title} {body}"`, normalize_embeddings=True) —
not a synthetic/toy vector, so gray-zone thresholds tuned against this file
transfer honestly to the real embedding-similarity distribution.

`provenance` field on every article: "real_collected" | "synthetic_hard_negative".
Downstream evaluation scripts split metrics by this field per the task's
"report separately" requirement.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from data.realworld.story_groups import GROUPS
from data.realworld.synthetic_hard_negatives import HARD_NEGATIVES

RAW_PATH = Path(__file__).parent / "raw_feeds.json"
OUT_PATH = Path(__file__).parent / "labeled_dataset.json"

# Base timestamp for synthetic hard-negative pairs — placed in the same
# general window as the real collected data (2026-07-20 collection run) but
# offset per-pair by hours_apart so pairs don't all collide on one instant.
SYNTH_BASE_TS = datetime(2026, 7, 20, 12, 0, 0, tzinfo=timezone.utc)


def _article_id(source: str, title: str) -> str:
    h = hashlib.sha1(f"{source}|{title}".encode("utf-8")).hexdigest()[:16]
    return f"real-{h}"


_CAP_WORD = re.compile(r"\b[A-ZÁČĎÉÍĹĽŇÓŔŠŤÚÝŽ][\wÁČĎÉÍĹĽŇÓŔŠŤÚÝŽáčďéíĺľňóŕšťúýž-]{2,}\b")


def _heuristic_entities(title: str) -> list[str]:
    """Cheap proxy for the real EPIC-4 NER classifier: capitalized-token
    extraction (skipping the sentence-initial word, which is capitalized
    regardless of being a proper noun). NOT real NER -- Stanza's Slovak model
    has no NER processor available in this playground (only tokenize/pos/
    lemma, see algorithms/layers/lemmatize.py) -- this is a rough stand-in
    good enough to exercise the entity-overlap SIGNAL/threshold logic
    (entities_confirm_same_story), not a claim about classification quality.
    """
    words = title.split()
    tail = " ".join(words[1:]) if len(words) > 1 else ""
    return sorted(set(_CAP_WORD.findall(tail)))


def _clean_title(source: str, title: str) -> str:
    """Strip the outlet-name suffix Google News' site:-scoped RSS mirror
    appends to every title (" - Reuters", " - AP News", " - <breadcrumb> -
    Pravda") -- discovered via evaluate.py --show-mismatches on an earlier
    build of this dataset: EVERY ap_via_googlenews title ends in the
    identical two literal tokens "AP News" (same for "Reuters"/"Pravda"),
    which forms a trivially-shared 3-word shingle across every pair of
    otherwise-unrelated AP articles -- production's real Step 2 (title
    shingle Jaccard) then "correctly" fired on this artifact and merged ~40
    completely unrelated AP stories into one cluster. That was a bug in THIS
    dataset's collection method (an aggregator-mirror artifact), not a
    production finding -- real per-outlet RSS (what sita/aktuality.sk/sme.sk/
    teraz.sk/ceskenoviny.cz already give directly) never appends the outlet
    name to the title text itself. Cleaning here, once, before any
    downstream signal computation, so evaluation reflects production's real
    input shape."""
    if source == "reuters_via_googlenews":
        return re.sub(r"\s*-\s*Reuters\s*$", "", title)
    if source == "ap_via_googlenews":
        return re.sub(r"\s*-\s*AP News\s*$", "", title)
    if source == "pravda.sk_via_googlenews":
        return re.sub(r"\s*-(?:\s*[^-]+-)*\s*Pravda\s*$", "", title)
    return title


def load_raw() -> list[dict]:
    raw = json.loads(RAW_PATH.read_text())
    for item in raw:
        item["title"] = _clean_title(item["source"], item["title"])
    return raw


def build_real_articles() -> tuple[list[dict], list[dict]]:
    raw = load_raw()
    by_key = {}
    for item in raw:
        by_key.setdefault((item["source"], item["title"]), item)

    articles: list[dict] = []
    clusters: list[dict] = []
    used_keys: set[tuple[str, str]] = set()

    cluster_seq = 0
    for label, members in GROUPS:
        cluster_seq += 1
        cluster_id = f"story-{cluster_seq:03d}-{label}"
        member_articles = []
        for source, title in members:
            key = (source, title)
            if key not in by_key:
                raise SystemExit(f"story_groups.py mismatch: {key!r} not found in raw_feeds.json — re-run fetch_feeds.py or fix the title text")
            used_keys.add(key)
            item = by_key[key]
            aid = _article_id(source, title)
            member_articles.append((aid, item))

        for i, (aid, item) in enumerate(member_articles):
            articles.append({
                "id": aid,
                "original_title": item["title"],
                "original_body": item["summary"],
                "language": item["language"],
                "ingested_ts": item["published_iso"],
                "source": item["source"],
                "source_url": item["link"],
                "content_hash": None,
                "agency_external_id": None,
                "cluster_id": cluster_id,
                "is_cluster_representative": i == 0,
                "provenance": "real_collected",
                "story_group": label,
            })
        rep_item = member_articles[0][1]
        clusters.append({
            "id": cluster_id,
            "entities_json": {"heuristic_capitalized_tokens": _heuristic_entities(rep_item["title"])},
        })

    # All remaining real items -> singleton clusters (true-negative filler,
    # exactly one article each -- matches production's typical corpus shape
    # where most clusters are size 1).
    singleton_seq = 0
    for (source, title), item in by_key.items():
        if (source, title) in used_keys:
            continue
        singleton_seq += 1
        aid = _article_id(source, title)
        cluster_id = f"singleton-{singleton_seq:04d}"
        articles.append({
            "id": aid,
            "original_title": item["title"],
            "original_body": item["summary"],
            "language": item["language"],
            "ingested_ts": item["published_iso"],
            "source": item["source"],
            "source_url": item["link"],
            "content_hash": None,
            "agency_external_id": None,
            "cluster_id": cluster_id,
            "is_cluster_representative": True,
            "provenance": "real_collected",
            "story_group": None,
        })
        clusters.append({
            "id": cluster_id,
            "entities_json": {"heuristic_capitalized_tokens": _heuristic_entities(item["title"])},
        })

    return articles, clusters


def build_synthetic_hard_negative_articles() -> tuple[list[dict], list[dict]]:
    articles: list[dict] = []
    clusters: list[dict] = []
    for i, pair in enumerate(HARD_NEGATIVES):
        for side in ("a", "b"):
            lang, title, body = pair[side]
            aid = f"synth-{pair['pair_key']}-{side}"
            cluster_id = f"synth-cluster-{pair['pair_key']}-{side}"
            offset_hours = pair["hours_apart"] if side == "b" else 0
            ts = SYNTH_BASE_TS + timedelta(hours=offset_hours) + timedelta(minutes=i)
            articles.append({
                "id": aid,
                "original_title": title,
                "original_body": body,
                "language": lang,
                "ingested_ts": ts.isoformat(),
                "source": f"synthetic_{side}",
                "source_url": None,
                "content_hash": None,
                "agency_external_id": None,
                "cluster_id": cluster_id,
                "is_cluster_representative": True,
                "provenance": "synthetic_hard_negative",
                "story_group": None,
                "hard_negative_pair_key": pair["pair_key"],
                "hard_negative_category": pair["category"],
                "hard_negative_hours_apart": pair["hours_apart"],
            })
            clusters.append({
                "id": cluster_id,
                "entities_json": {"heuristic_capitalized_tokens": _heuristic_entities(title)},
            })
    return articles, clusters


def embed_all(articles: list[dict]) -> None:
    """Attach a REAL intfloat/multilingual-e5-large embedding to every
    article in place, matching production's exact input construction
    (api/ai/embedder.py: `f"query: {title} {body}"`, normalize_embeddings=True)."""
    from sentence_transformers import SentenceTransformer

    print(f"loading intfloat/multilingual-e5-large for {len(articles)} articles...", flush=True)
    model = SentenceTransformer("intfloat/multilingual-e5-large")
    texts = [f"query: {a['original_title']} {a['original_body'] or ''}".strip() for a in articles]
    batch_size = 32
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=batch_size, show_progress_bar=True)
    for a, v in zip(articles, vectors):
        a["embedding"] = v.tolist()


def main() -> None:
    real_articles, real_clusters = build_real_articles()
    synth_articles, synth_clusters = build_synthetic_hard_negative_articles()

    all_articles = real_articles + synth_articles
    all_clusters = real_clusters + synth_clusters

    embed_all(all_articles)

    OUT_PATH.write_text(json.dumps({"articles": all_articles, "clusters": all_clusters}, ensure_ascii=False, indent=2))

    n_real_grouped = sum(1 for a in real_articles if a["story_group"])
    n_real_singleton = sum(1 for a in real_articles if not a["story_group"])
    print(f"\nwrote {OUT_PATH}")
    print(f"  real collected: {len(real_articles)} articles ({n_real_grouped} in {len(GROUPS)} duplicate groups, {n_real_singleton} singleton filler)")
    print(f"  synthetic hard negatives: {len(synth_articles)} articles ({len(HARD_NEGATIVES)} pairs)")
    print(f"  total: {len(all_articles)} articles, {len(all_clusters)} clusters")

    def count_pairs(arts):
        from collections import Counter
        sizes = Counter(a["cluster_id"] for a in arts)
        return sum(s * (s - 1) // 2 for s in sizes.values())

    print(f"  real same-cluster (genuine duplicate) pairs: {count_pairs(real_articles)}")


if __name__ == "__main__":
    main()
