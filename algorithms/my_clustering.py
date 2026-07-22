"""Your clustering experiment goes here.

EXPERIMENT (2026-07-20, exploratory only — see README's "Plugging a validated
change back" and the note at the bottom of this docstring before treating any
number from this file as production-ready):

Hypothesis: production's Step 2 (title shingle Jaccard, 3-word shingles on
SURFACE-FORM tokens) structurally cannot catch reordered paraphrases, even
independent of stopwords/casing, because n-gram shingles are position-
dependent. Confirmed on the ADR-009-adjacent false-negative case already on
file (the Trnava train-collision pair, embedding cosine 0.823, i.e. below the
0.85 threshold): even feeding LEMMATIZED tokens (algorithms/layers/pipeline.py
— Stanza SK model) into compute_shingles() still scores jaccard=0.000 for
every pairing of the three Trnava paraphrases, because the lemmas appear in a
different ORDER across agencies ("trnava zraziť dva vlak ..." vs "zrážka vlak
trnava ..."). Lemmatization alone doesn't fix this — it's an order problem,
not a surface-form problem.

This version tries an order-INDEPENDENT text signal instead: bag-of-lemmas
Jaccard (plain set overlap, no shingling) combined with embedding cosine as a
weighted average, in addition to (not instead of) the existing production
thresholds. Both the existing per-signal thresholds (shingle 0.55, embedding
0.85) still apply and can each independently trigger a merge; the combined
score is a NEW, additional way to merge when neither signal alone crosses its
own bar but both are moderately positive together.

Measured on data/articles.json (16 synthetic articles, `python evaluate.py
--algo my_clustering`): the 50/50 combined score cleanly separates this
dataset's same-cluster pairs (min combined score 0.494) from cross-cluster
pairs (max combined score 0.092) — a threshold of e.g. 0.3 catches every
same-story pair here, including the previously-missed Trnava pair (combined
0.599), with zero false positives on this dataset.

READ THIS BEFORE TRUSTING THAT NUMBER: the clean separation above is
suspiciously good, and there's a concrete, checkable reason to distrust it —
the synthetic generator draws each "unrelated story" a fresh random unit
vector in 1024-dim space, so cross-cluster synthetic embeddings land near
cosine 0 (max observed here: 0.061) purely by the curse of dimensionality.
ADR-009 documents the real e5-large model producing confirmed-DIFFERENT-story
cosines up to 0.87 on actual STVR corpus text — nothing here comes close to
exercising that regime, so this experiment has not actually tested the
combined score against the one case that matters (a genuinely different story
that a combined score might wrongly merge). The order-independent-bag-of-
lemmas idea is structurally sound and worth a real-corpus test; the 0.3
number is not validated by anything in this file.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from functools import lru_cache

from algorithms.common import ClusteringResult
from algorithms.layers.pipeline import normalize as normalize_lemma
from algorithms.production.cascade import _exact_keys, _parse_ts
from algorithms.production.embedding import _SIMILARITY_THRESHOLD, cosine_similarity
from algorithms.production.ner import entities_confirm_same_story
from algorithms.production.shingle import _DEFAULT_THRESHOLD, _normalize_title, compute_shingles, jaccard

DEFAULT_SHINGLE_THRESHOLD = _DEFAULT_THRESHOLD  # 0.55, unchanged from production
DEFAULT_EMBEDDING_THRESHOLD = _SIMILARITY_THRESHOLD  # 0.85, unchanged from production
DEFAULT_COMBINED_THRESHOLD = 0.30  # NOT validated against real data — see docstring
DEFAULT_LEMMA_WEIGHT = 0.5
DEFAULT_ACTIVE_WINDOW_HOURS = 72.0

# --- 2026-07-20 real-data follow-up ------------------------------------------
# The weighted-average combined score above was re-tested against 500 REAL
# STVR articles (not the synthetic set the docstring above was written
# against) and collapsed the whole sample into 5 clusters (max size 253) —
# see the evaluation run this same day. Root cause: on real e5-large
# embeddings of real Slovak ticker titles, cross-cluster cosine similarity
# never drops below ~0.73 in this sample (see cosine_dist analysis), so
# `0.5 * lemma_jaccard + 0.5 * embedding` clears the 0.30 threshold from the
# embedding term ALONE whenever embedding > 0.60 — which is essentially
# always. The lemma signal never actually gets to veto anything.
#
# Two more conservative merge rules, selectable via `mode`:
#
# "conjunction" — merge only if BOTH embedding >= conjunction_embedding_floor
# AND lemma_bag_jaccard >= conjunction_lemma_floor are true independently
# (logical AND, not a weighted blend). This removes the "one weak signal
# drags the other over the line" failure mode entirely: a high embedding
# score with zero lexical overlap can no longer merge on its own.
#
# "gray_zone_confirm" — leaves steps 1/2/4 exactly as production runs them
# today (shingle >= 0.55 OR embedding >= 0.85 still merge unconditionally,
# unchanged). The NEW path only fires for pairs whose embedding score falls
# in the ADR-009 gray band [gray_zone_low, gray_zone_high) — i.e. cases
# production's Step 4 alone is not confident about, positive or negative —
# and even then only merges if lemma_bag_jaccard also clears
# gray_zone_lemma_floor. This is the "lemma bag as tiebreaker/confirmation,
# not an independent merge path" framing from the task, and is the
# closest thing here to a real, scoped Step-4 refinement: it never touches
# pairs the cascade is already confident about (>=0.85 or <0.80).
# ------------------------------------------------------------------------

# --- 2026-07-20 follow-up #2: bigger real dataset + new candidate signals ---
# `export_data.py` re-run with --limit 1200 (no server-side date/content
# filtering exists in that script — it only supports "N most recent by
# ingested_ts", see its source) returned ALL 1061 articles / 966 clusters
# currently in the dev DB — the whole corpus is smaller than the requested
# 2000-3000. Checked whether this at least buys more positive (same-cluster)
# pairs to tune against: it does not, meaningfully — 49 multi-article
# clusters yield 148 same-cluster pairs on the full corpus vs. 147 on the
# original 500-article sample. The extra 561 (mostly older) articles are
# almost entirely singletons; this newsroom's clustering, at current volume,
# just doesn't produce many multi-source duplicate clusters, full stop. This
# is a real data-volume ceiling, not a sampling artifact — more of the same
# export doesn't fix it.
#
# Given that, this follow-up focuses on searching for a BETTER signal rather
# than a bigger sample of the same signal, and does it with a proper
# train/held-out split (whole clusters assigned to one side or the other, so
# no same-cluster pair straddles the split) instead of tuning and reporting
# on the same data. See tune_gray_zone.py for the actual grid search and
# split logic; this file only adds the new candidate signals it searches
# over:
#
# "gray_zone_entity_confirm" — same scoped gray-zone gate as above, but the
# confirm signal is named-entity overlap (production's own
# entities_confirm_same_story, tri-state, imported verbatim from
# algorithms/production/ner.py — the exact function late_clustering already
# uses in production to veto high-similarity false merges per ADR-009 §6)
# instead of lemma-bag Jaccard. Only fires on a strict True (>=2 shared
# entities, both sides actually classified); None (not classified — see
# below) or False both fail to fire, matching the conservative "don't add a
# new merge path without real evidence" stance.
#
# "gray_zone_lemma_or_entity" / "gray_zone_lemma_and_entity" — combine the
# two confirms with OR / AND, in case either signal alone is too sparse
# (entities) or too noisy (lemma bag fires on shared boilerplate phrasing
# like "X obetí") to use by itself.
#
# Entity-signal coverage caveat (same one production/cascade.py's docstring
# already documents for Step 3, inherited here unchanged): this playground
# only has entities_json for a CLUSTER, sourced from whichever article was
# that cluster's representative when exported. An incoming article's "own"
# entities are only known here if IT happens to already be flagged
# `is_cluster_representative` in the ground truth — for every other article
# the entity confirm has no data and simply can't fire (identical
# degradation to production's real gap pre-EPIC-4-wiring, not something
# added artificially by this experiment). In this corpus 954/966 clusters
# (99%) have entities_json, so CANDIDATE-side coverage is excellent; it's
# INCOMING-side coverage that's constrained, and that constraint is
# structural, not a tuning choice.
#
# `require_same_day_hours` — optional additional AND-gate on any gray-zone
# mode: the two articles' `ingested_ts` must be within this many hours of
# each other (None disables it). Motivation: the lemma-bag false positives
# seen in the first follow-up (police-salary / suicide / French-renewables /
# Italian-recipe / Netanyahu-Gaza all merged together) were all published on
# different days but happened to share boilerplate phrasing — a same-day (or
# tight-window) requirement is a cheap, content-independent way to rule out
# "unrelated stories that happen to reuse similar wording," since production
# already scopes cluster candidacy to a 72h `active_window_hours` but never
# tightens it further as a function of signal confidence.
# ------------------------------------------------------------------------


def _apply_new_merge_rule(
    mode: str,
    lemma_bag_score: float,
    emb_score: float | None,
    *,
    conjunction_embedding_floor: float,
    conjunction_lemma_floor: float,
    gray_zone_low: float,
    gray_zone_high: float,
    gray_zone_lemma_floor: float,
    combined_threshold: float,
    lemma_weight: float,
    entity_confirm: bool | None = None,
    hours_apart: float | None = None,
    require_same_day_hours: float | None = None,
) -> tuple[bool, float]:
    """Returns (fires, rank_score) for the NEW (non-production) merge path,
    under the given `mode`. rank_score is only used to pick the best
    candidate among several active clusters (mirrors the existing
    best-match-wins selection); it is not a probability.

    `entity_confirm` is the tri-state result of
    entities_confirm_same_story() for this pair (True/False/None — see
    algorithms/production/ner.py); only meaningful for the entity modes.
    `hours_apart`/`require_same_day_hours`: optional extra AND-gate applied
    to any gray_zone_* mode — if require_same_day_hours is not None, the
    rule can only fire when hours_apart <= require_same_day_hours."""
    if emb_score is None:
        return False, 0.0

    if mode == "weighted":
        combined = lemma_weight * lemma_bag_score + (1 - lemma_weight) * emb_score
        return combined >= combined_threshold, combined

    if mode == "conjunction":
        fires = emb_score >= conjunction_embedding_floor and lemma_bag_score >= conjunction_lemma_floor
        # rank on embedding score so the best-matching candidate still wins
        return fires, emb_score if fires else 0.0

    if mode in (
        "gray_zone_confirm",
        "gray_zone_entity_confirm",
        "gray_zone_lemma_or_entity",
        "gray_zone_lemma_and_entity",
    ):
        in_gray_zone = gray_zone_low <= emb_score < gray_zone_high
        if not in_gray_zone:
            return False, 0.0
        if require_same_day_hours is not None:
            if hours_apart is None or hours_apart > require_same_day_hours:
                return False, 0.0

        lemma_confirms = lemma_bag_score >= gray_zone_lemma_floor
        entity_confirms = entity_confirm is True  # None/False both fail to confirm

        if mode == "gray_zone_confirm":
            fires = lemma_confirms
        elif mode == "gray_zone_entity_confirm":
            fires = entity_confirms
        elif mode == "gray_zone_lemma_or_entity":
            fires = lemma_confirms or entity_confirms
        else:  # gray_zone_lemma_and_entity
            fires = lemma_confirms and entity_confirms

        return fires, emb_score if fires else 0.0

    raise ValueError(f"unknown mode: {mode!r}")


@lru_cache(maxsize=4096)
def _lemma_bag_cached(title: str, language: str) -> frozenset[str]:
    """Cached: run() compares one article's title against every active
    cluster's representative title, so the same representative title is
    looked up repeatedly across a full-dataset replay — Stanza inference is
    far too slow (multi-minute hang observed on the 500-article real-data
    export) to redo per comparison without this (mirrors cascade.py's
    _lemma_shingle_tokens caching for the identical reason)."""
    return frozenset(normalize_lemma(title, language=language))


def _lemma_bag(title: str, language: str) -> set[str]:
    return set(_lemma_bag_cached(title, language))


def _lemma_bag_jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def run(
    articles: list[dict],
    *,
    shingle_threshold: float = DEFAULT_SHINGLE_THRESHOLD,
    embedding_threshold: float = DEFAULT_EMBEDDING_THRESHOLD,
    combined_threshold: float = DEFAULT_COMBINED_THRESHOLD,
    lemma_weight: float = DEFAULT_LEMMA_WEIGHT,
    active_window_hours: float = DEFAULT_ACTIVE_WINDOW_HOURS,
    mode: str = "weighted",  # "weighted" | "conjunction" | "gray_zone_confirm" | "gray_zone_entity_confirm"
    # | "gray_zone_lemma_or_entity" | "gray_zone_lemma_and_entity" — see docstring above
    conjunction_embedding_floor: float = 0.75,
    conjunction_lemma_floor: float = 0.30,
    gray_zone_low: float = 0.80,
    gray_zone_high: float = 0.87,
    gray_zone_lemma_floor: float = 0.15,
    require_same_day_hours: float | None = None,
    entities_by_article_id: dict[str, object] | None = None,
) -> ClusteringResult:
    """Streaming replay (chronological, like production's find_cluster_for),
    steps 1/2/4 unchanged from the cascade (exact match, surface-form shingle
    >= shingle_threshold, embedding >= embedding_threshold; Step 3/NER omitted
    — it's dead code in live ingestion today, see README), PLUS a new
    additional merge path selected by `mode` (weighted lemma/embedding blend,
    AND-conjunction, or a gray-zone-scoped confirm using lemma overlap and/or
    named-entity overlap, optionally gated by `require_same_day_hours`). A
    pair merges if ANY of exact/shingle/embedding/new-rule fires.

    `entities_by_article_id`: article_id -> entities_json, needed for the
    entity-confirm modes to ever fire — same honest coverage caveat as
    production/cascade.py's Step 3 (only populated for articles that are
    their cluster's representative in the ground truth export).
    """
    ordered = sorted(articles, key=lambda a: a.get("ingested_ts") or "")
    active_window = timedelta(hours=active_window_hours)
    entities_by_article_id = entities_by_article_id or {}

    assignments: dict[str, str] = {}
    match_step: dict[str, str] = {}
    match_scores: dict[str, dict[str, object]] = {}

    active: list[dict] = []  # each: label, representative, first_seen_at, exact_keys, entities_json
    next_label = 1

    for article in ordered:
        article_id = article["id"]
        ts = _parse_ts(article.get("ingested_ts"), datetime.now())
        exact_keys = _exact_keys(article)
        candidates = [c for c in active if (ts - c["first_seen_at"]) <= active_window]

        language = article.get("language", "sk")
        a_shingles = compute_shingles(_normalize_title(article.get("original_title", ""), language))
        a_lemma_bag = _lemma_bag(article.get("original_title", ""), language)
        a_emb = article.get("embedding")
        a_entities = entities_by_article_id.get(article_id)

        scores: dict[str, object] = {}
        decided_label: str | None = None
        decided_step: str | None = None

        # Step 1: exact match
        exact_hit = next((c for c in candidates if c["exact_keys"] & exact_keys), None) if exact_keys else None
        if exact_hit is not None:
            decided_label, decided_step = exact_hit["label"], "exact"
            exact_hit["exact_keys"] |= exact_keys

        # Steps 2/new/4 — evaluate all three against every candidate, take the
        # best-scoring candidate on ANY signal that clears its bar (mirrors
        # production's best-match selection, extended with the combined score).
        if decided_label is None:
            best_label, best_step, best_rank = None, None, -1.0
            for c in candidates:
                rep = c["representative"]
                b_shingles = compute_shingles(_normalize_title(rep.get("original_title", ""), rep.get("language", "sk")))
                shingle_score = jaccard(a_shingles, b_shingles) if a_shingles else 0.0

                b_emb = rep.get("embedding")
                emb_score = cosine_similarity(a_emb, b_emb) if (a_emb is not None and b_emb is not None) else None

                b_lemma_bag = _lemma_bag(rep.get("original_title", ""), rep.get("language", "sk"))
                lemma_bag_score = _lemma_bag_jaccard(a_lemma_bag, b_lemma_bag)

                entity_confirm = entities_confirm_same_story(a_entities, c["entities_json"])
                rep_ts = _parse_ts(rep.get("ingested_ts"), ts)
                hours_apart = abs((ts - rep_ts).total_seconds()) / 3600.0

                new_rule_fires, new_rule_rank = _apply_new_merge_rule(
                    mode,
                    lemma_bag_score,
                    emb_score,
                    conjunction_embedding_floor=conjunction_embedding_floor,
                    conjunction_lemma_floor=conjunction_lemma_floor,
                    gray_zone_low=gray_zone_low,
                    gray_zone_high=gray_zone_high,
                    gray_zone_lemma_floor=gray_zone_lemma_floor,
                    combined_threshold=combined_threshold,
                    lemma_weight=lemma_weight,
                    entity_confirm=entity_confirm,
                    hours_apart=hours_apart,
                    require_same_day_hours=require_same_day_hours,
                )

                if shingle_score >= shingle_threshold and shingle_score > best_rank:
                    best_label, best_step, best_rank = c["label"], "shingle", shingle_score
                if emb_score is not None and emb_score >= embedding_threshold and emb_score > best_rank:
                    best_label, best_step, best_rank = c["label"], "embedding", emb_score
                if new_rule_fires and new_rule_rank > best_rank:
                    best_label, best_step, best_rank = c["label"], f"new_rule[{mode}]", new_rule_rank

                scores.setdefault("best_shingle_score", 0.0)
                scores.setdefault("best_embedding_score", 0.0)
                scores.setdefault("best_lemma_score", 0.0)
                scores["best_shingle_score"] = max(scores["best_shingle_score"], shingle_score)
                if emb_score is not None:
                    scores["best_embedding_score"] = max(scores["best_embedding_score"], emb_score)
                scores["best_lemma_score"] = max(scores["best_lemma_score"], lemma_bag_score)

            if best_label is not None:
                decided_label, decided_step = best_label, best_step

        if decided_label is not None:
            assignments[article_id] = decided_label
            match_step[article_id] = decided_step
            match_scores[article_id] = scores
            continue

        label = f"my-{next_label}"
        next_label += 1
        active.append({
            "label": label,
            "representative": article,
            "first_seen_at": ts,
            "exact_keys": set(exact_keys),
            "entities_json": a_entities,
        })
        assignments[article_id] = label
        match_step[article_id] = "new"
        match_scores[article_id] = scores

    return ClusteringResult(
        assignments=assignments,
        match_step=match_step,
        match_scores=match_scores,
        params={
            "shingle_threshold": shingle_threshold,
            "embedding_threshold": embedding_threshold,
            "combined_threshold": combined_threshold,
            "lemma_weight": lemma_weight,
            "active_window_hours": active_window_hours,
            "mode": mode,
            "gray_zone_low": gray_zone_low,
            "gray_zone_high": gray_zone_high,
            "gray_zone_lemma_floor": gray_zone_lemma_floor,
            "require_same_day_hours": require_same_day_hours,
        },
        name="my_clustering (production cascade + new merge-rule experiment)",
    )
