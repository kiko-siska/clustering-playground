"""Redesigned dedup approach (2026-07-20, ADR-011 draft candidate).

Addresses the root-cause finding in data/realworld/README.md: production's
Step 4 (embedding cosine >= 0.85 against a SINGLE best-matching cluster
member) lets unrelated Slovak-language boilerplate (0.82-0.88 cosine
regardless of topic, per ADR-009 sec.6) accrete into mega-clusters during
streaming replay, silently absorbing real duplicates before they ever meet
their true partner. Grid-searching the same single-signal threshold cannot
fix this (see tune_gray_zone_real.py) -- it's an architecture problem, not a
number.

Four changes, each tracing to a specific paper (see task brief /
docs/ADR-011-DRAFT-clustering-redesign.md for full citations):

1. COMPARE TO A CLUSTER REPRESENTATION, NOT THE BEST MEMBER
   (Miranda et al. 2018, "Multilingual Clustering of Streaming News").
   Each active cluster keeps a running mean embedding (a centroid), a union
   of member lemma-bags, and a union of member entities -- comparisons run
   against these aggregates, never against one "best-matching" article. This
   bounds how far a cluster can drift: one lucky high-cosine article can no
   longer single-handedly pull the centroid to accept the next unrelated one,
   because the centroid is an average over every member so far, not whoever
   scored highest last time.

2. CONJUNCTIVE MULTI-FEATURE CONFIRM ON *EVERY* TEXT SIGNAL, NOT A BARE
   THRESHOLD ON ANY ONE OF THEM (Miranda 2018's rank-aggregation principle;
   Staykovski et al. 2021's entity-aware embeddings). Both the shingle path
   AND the embedding path now require the underlying similarity signal above
   its floor AND (lemma-bag overlap OR entity overlap) -- logical AND
   between the raw-similarity family and the lexical/entity family, never a
   weighted blend of one number (my_clustering.py's "weighted" mode already
   proved a low-threshold blend collapses on this exact data), and never an
   unconditional trigger on shingle score alone either.

   THIS SECOND HALF (gating shingle, not just embedding) IS A CORRECTION
   made mid-validation, not part of the original hypothesis -- see
   VALIDATION_REPORT.md and the ADR's "what surprised us" section. Empirical
   check against this dataset's 24 synthetic hard negatives found title
   shingle Jaccard scores of 1.0 (maximum possible) on 16 of them --
   HIGHER than any of the 78 REAL cross-agency duplicate pairs (max 0.5,
   median 0.0) -- because the hard negatives were deliberately written with
   near-identical sentence templates. Production's unconditional
   shingle-match step (never gated by anything) is therefore a real,
   demonstrated false-positive source on adversarial boilerplate, not just
   the bare embedding step the original root-cause finding named. Since
   real duplicates in this corpus never cross the shingle threshold anyway
   (0/78 pairs), gating it behind the same confirm costs nothing measurable
   here and removes a concrete failure mode.

3. TEMPORAL GATING + ORDER-INDEPENDENT RECONCILIATION
   (Staykovski 2021's Gaussian temporal kernel; Linger & Hajaiej 2020's
   batch/mini-batch reassignment as the antidote to streaming order-
   dependence). The streaming pass applies a soft Gaussian time-decay to the
   embedding score on top of the existing hard active-window cutoff, so
   temporally distant "confirms" count for less. A SEPARATE `reconcile()`
   pass runs after the streaming replay (order-independent, can run on any
   batch / the whole dataset / a reconciliation window) and re-checks every
   pair currently in the same predicted cluster with the same conjunctive
   test; anything that fails is split into its own connected component --
   the direct fix for a mega-cluster that already formed. ADR-009's existing
   entity-overlap guard only protects late-clustering's single-article-
   cluster path and can never undo an ingestion-time mega-merge; this
   reconciliation step can, because it revisits full cluster membership.

4. ENTITIES COMPUTED FROM TITLE *AND BODY*, FOR EVERY ARTICLE -- NOT ONLY
   FROM A CLUSTER'S EVENTUAL REPRESENTATIVE'S TITLE.
   This is a second correction found empirically: several synthetic hard
   negatives have an IDENTICAL title on both sides by construction (the only
   distinguishing information -- which country/club/bank/official -- lives
   in the body). The dataset's own `_heuristic_entities()` (build_dataset.py)
   only looks at title tokens and is only attached to a cluster's
   representative, so it cannot see the distinguishing signal for either
   article and cannot help even in principle. This module instead computes
   its own cheap capitalized-token heuristic over TITLE + BODY, for every
   article, not just representatives -- an explicit, in-code model of what
   the ADR requires production to build: real per-article NER/classification
   over full article text, available BEFORE OR DURING clustering, for every
   incoming article, not only for whichever article a cluster's
   representative later turns out to be. See the ADR draft's "ingestion
   sequencing requirement" section -- this is not a free lunch this
   playground gets that production doesn't; it is the literal gap production
   needs to close (EPIC-4 classification running ahead of/inside
   find_cluster_for) for this design to work as validated here.

Steps 1 (exact match) is UNCHANGED from production -- deterministic, cheap,
and not implicated by anything above.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import numpy as np

from algorithms.common import ClusteringResult
from algorithms.my_clustering import _lemma_bag, _lemma_bag_jaccard
from algorithms.production.cascade import _exact_keys, _parse_ts
from algorithms.production.embedding import cosine_similarity
from algorithms.production.shingle import _DEFAULT_THRESHOLD, _normalize_title, compute_shingles, jaccard

DEFAULT_SHINGLE_THRESHOLD = _DEFAULT_THRESHOLD  # 0.55, unchanged from production
DEFAULT_EMBEDDING_FLOOR = 0.80  # lower than production's bare 0.85 -- safe ONLY because it's gated by the confirm below
DEFAULT_LEMMA_FLOOR = 0.15  # same order of magnitude tune_gray_zone_real's grid search favored for the gray-zone confirm
DEFAULT_TEMPORAL_SIGMA_HOURS = 24.0  # Gaussian soft-decay half-scale; hard cutoff still active_window_hours
DEFAULT_ACTIVE_WINDOW_HOURS = 72.0  # unchanged from production's queue_max_age_hours usage
DEFAULT_RECONCILE = True
_ENTITY_MIN_OVERLAP = 2  # matches production's ner.py::_MIN_ENTITY_OVERLAP

# Playground proxy for real per-article NER (see point 4 in the module
# docstring). Deliberately the same style of heuristic as
# data/realworld/build_dataset.py::_heuristic_entities, extended to look at
# BODY text too and computed for every article, not just representatives.
_CAP_WORD = re.compile(r"\b[A-ZÁČĎÉÍĹĽŇÓŔŠŤÚÝŽ][\wÁČĎÉÍĹĽŇÓŔŠŤÚÝŽáčďéíĺľňóŕšťúýž-]{2,}\b")

# Third empirical correction (see VALIDATION_REPORT.md / ADR "what surprised
# us"): extending the heuristic to raw body text surfaced a Google-News-via-
# RSS aggregator artifact the dataset's own title cleaning (build_dataset.py
# _clean_title) never had to handle because it only touched titles -- article
# BODIES from the *_via_googlenews sources carry a long base64-looking
# redirect token (always starts with a capital letter, matches _CAP_WORD) and
# repeated site-chrome/breadcrumb words ("Pravda", "Správy", "Svet", section
# names) that are near-identical across EVERY article from that outlet,
# regardless of topic. Left unfiltered, two totally unrelated pravda.sk
# articles both "share 2+ entities" (breadcrumb words) and confirm a merge --
# reproducing the exact mega-cluster failure mode this redesign targets, just
# moved from the embedding signal to the entity signal. Filtered here the
# same way _clean_title filters titles: strip anything implausibly long
# (the base64 token) and a short, explicit site-chrome stoplist.
_MAX_ENTITY_TOKEN_LEN = 20
_SITE_CHROME_TOKENS = frozenset({
    "Pravda", "Správy", "Svet", "Domáce", "Zahraničie", "Ekonomika", "Kultúra",
    "Šport", "Komerčné", "Video", "Foto", "Aktuálne", "Regióny",
})


def _heuristic_entities(title: str, body: str | None) -> frozenset[str]:
    """Cheap capitalized-token proxy for real NER, over title+body combined,
    skipping the sentence-initial word of the combined text (capitalized
    regardless of being a proper noun), an implausibly long token (aggregator
    redirect blobs, not words), and a short site-chrome stoplist (aggregator
    breadcrumb/section words shared by every article from that outlet
    regardless of topic -- see the comment above). NOT real NER -- see module
    docstring point 4 and the ADR draft for what production actually needs to
    build."""
    text = f"{title} {body or ''}"
    words = text.split()
    tail = " ".join(words[1:]) if len(words) > 1 else ""
    return frozenset(
        w for w in _CAP_WORD.findall(tail)
        if len(w) <= _MAX_ENTITY_TOKEN_LEN and w not in _SITE_CHROME_TOKENS
    )


def _entities_confirm(
    a: frozenset[str] | None, b: frozenset[str] | None, min_overlap: int = _ENTITY_MIN_OVERLAP
) -> bool | None:
    """Tri-state, mirrors production's real entities_confirm_same_story
    (algorithms/production/ner.py) rather than a plain boolean overlap check:

      True  -- both sides have KNOWN entities AND they overlap >= min_overlap.
      False -- both sides have KNOWN entities but they DON'T overlap enough --
               including the case where one or both sides are known to be
               genuinely EMPTY (classified, confirmed zero entities): a
               genuine "these don't share named entities" signal, strong
               enough to VETO a merge even if lemma-bag overlap alone would
               otherwise clear the floor (see the module docstring's point 2
               correction -- an identical/near-identical TITLE trivially
               scores lemma_jaccard=1.0 regardless of what the body says, so
               without this veto a same-boilerplate-title hard negative always
               confirms via lemma no matter what the entities say).
      None  -- at least one side is UNKNOWN (None, not merely empty) -- no
               signal either way, same graceful degradation as production's
               real tri-state function.

    IMPORTANT: checks identity against None, not truthiness -- an empty
    frozenset() is a real, KNOWN "found nothing" result and must NOT be
    treated the same as None ("never checked"). This mirrors a real bug
    ADR-012 found and fixed in TickerAutomation's own
    api/clusters/service.py: a `not a or not b` / `if entities else None`
    truthiness check here previously collapsed "classified, confirmed
    empty" into "unknown", which measurably let several adversarial
    hard-negative pairs with genuinely empty entity sets on both sides slip
    through the confirm gate unchallenged (see diagnose_and_gate_recall.py).
    """
    if a is None or b is None:
        return None
    return len(a & b) >= min_overlap


def _confirm(
    lemma_score: float,
    entities_confirm: bool | None,
    lemma_floor: float,
    *,
    require_both_signals: bool = False,
) -> bool:
    """Conjunctive confirm signal: (lemma-bag overlap OR entity overlap==True),
    but an explicit entity_confirm is False (both sides classified, confirmed
    NOT overlapping) VETOES the merge outright -- it cannot be overridden by a
    passing lemma score. This is what actually stops same-boilerplate-title
    hard negatives (see docstring); a plain OR without the veto does not.

    require_both_signals=True switches from OR to AND semantics: a merge is
    ONLY confirmed when the lemma floor is cleared AND entities explicitly
    overlap (entities_confirm is True) -- ad hoc exploratory option added to
    quantify whether an even tighter conjunction reduces max cluster size /
    hard-negative false-merges further at the cost of real-pair recall
    (Natan's explicit question: is OR still too loose?). Not part of the
    validated default; see VALIDATION_REPORT.md for the AND-vs-OR comparison.
    """
    if entities_confirm is False:
        return False
    if require_both_signals:
        return lemma_score >= lemma_floor and entities_confirm is True
    return lemma_score >= lemma_floor or entities_confirm is True


def _temporal_decay(hours_apart: float, sigma_hours: float) -> float:
    """Gaussian kernel, 1.0 at zero time gap, decaying towards 0 as the gap
    grows -- Staykovski et al. 2021's temporal-kernel idea applied as a
    multiplicative penalty on the embedding score, not a hard cutoff (the
    hard cutoff is active_window_hours, kept separately/unchanged)."""
    if sigma_hours <= 0:
        return 1.0
    return math.exp(-0.5 * (hours_apart / sigma_hours) ** 2)


@dataclass
class _ActiveCluster:
    label: str
    representative: dict  # first member -- kept for reference/debugging only, no longer the sole comparison target
    first_seen_at: datetime
    exact_keys: set[str]
    emb_sum: np.ndarray
    member_count: int
    lemma_union: set[str]
    entity_union: frozenset[str] | None  # None until the first member with KNOWN (possibly empty) entities joins
    min_ts: datetime
    max_ts: datetime
    member_ids: list[str] = field(default_factory=list)

    @property
    def centroid(self) -> np.ndarray:
        v = self.emb_sum / self.member_count
        norm = np.linalg.norm(v)
        return v / norm if norm > 0 else v

    def hours_to_nearest_member(self, ts: datetime) -> float:
        if self.min_ts <= ts <= self.max_ts:
            return 0.0
        return min(abs((ts - self.min_ts).total_seconds()), abs((ts - self.max_ts).total_seconds())) / 3600.0


def run(
    articles: list[dict],
    *,
    shingle_threshold: float = DEFAULT_SHINGLE_THRESHOLD,
    embedding_floor: float = DEFAULT_EMBEDDING_FLOOR,
    lemma_floor: float = DEFAULT_LEMMA_FLOOR,
    temporal_sigma_hours: float = DEFAULT_TEMPORAL_SIGMA_HOURS,
    active_window_hours: float = DEFAULT_ACTIVE_WINDOW_HOURS,
    reconcile: bool = DEFAULT_RECONCILE,
    reconcile_embedding_floor: float | None = None,
    entities_by_article_id: dict[str, object] | None = None,
    require_both_signals: bool = False,
    production_fidelity_mode: bool = False,
) -> ClusteringResult:
    """Streaming replay with the redesign changes described in the module
    docstring, followed by an optional order-independent reconcile() pass
    that can split mega-clusters the streaming pass let form.

    Steps, in order, per incoming article:
      1. exact match (unchanged)
      2. title shingle Jaccard >= shingle_threshold vs cluster representative
         AND (lemma_bag_jaccard OR entity overlap) confirms -- gated, unlike
         production's unconditional Step 2 (see module docstring point 2)
      3. cosine(article, cluster CENTROID) * gaussian_time_decay >= embedding_floor
         AND (lemma_bag_jaccard(article, cluster lemma_union) >= lemma_floor
              OR entity overlap >= 2 with cluster entity_union)
         -- best-scoring candidate among all that satisfy the conjunction wins.
      4. no match -> new cluster

    `entities_by_article_id`, if given, OVERRIDES the self-computed
    title+body heuristic entities for specific article ids (e.g. to plug in
    real classifier output once available) -- optional, not required for the
    design to function, unlike production's Step 3 which is entirely inert
    without it (see cascade.py's docstring on that gap).

    `production_fidelity_mode` (added for the TickerAutomation ADR-012
    validation round): when True, articles with NO entry in
    `entities_by_article_id` get NO entities at all (None) instead of
    falling back to this module's free per-article title+body heuristic.
    This matters because the real production system's CHEAP default (no
    per-article ingestion-time classification call -- see
    settings.epic4_entities_at_ingestion_enabled in TickerAutomation) only
    ever has entities for a cluster once its REPRESENTATIVE has been
    classified -- exactly what `entities_by_article_id` already contains in
    this validation harness (`own_entities_by_article`, representative-only).
    Leaving the heuristic fallback ON (the default, used by every EARLIER
    validation round in this repo) silently gives every article free,
    real-time entities no real deployment has, which inflates apparent
    precision/recall versus what production would actually achieve with its
    cost-free default. Use this flag for an honest "as actually shipped"
    number; leave it off to reproduce prior rounds' reported numbers exactly.

    reconcile_embedding_floor defaults to embedding_floor if not given --
    exposed separately only so validation scripts can sweep them independently.
    """
    reconcile_embedding_floor = embedding_floor if reconcile_embedding_floor is None else reconcile_embedding_floor
    ordered = sorted(articles, key=lambda a: a.get("ingested_ts") or "")
    active_window = timedelta(hours=active_window_hours)
    overrides = entities_by_article_id or {}

    assignments: dict[str, str] = {}
    match_step: dict[str, str] = {}
    match_scores: dict[str, dict[str, object]] = {}

    active: list[_ActiveCluster] = []
    next_label = 1

    for article in ordered:
        article_id = article["id"]
        ts = _parse_ts(article.get("ingested_ts"), datetime.now())
        exact_keys = _exact_keys(article)
        candidates = [c for c in active if (ts - c.first_seen_at) <= active_window and (ts - c.max_ts) <= active_window]

        language = article.get("language", "sk")
        a_shingles = compute_shingles(_normalize_title(article.get("original_title", ""), language))
        a_lemma_bag = _lemma_bag(article.get("original_title", ""), language)
        a_emb = article.get("embedding")
        a_emb_np = np.asarray(a_emb, dtype=np.float64) if a_emb is not None else None
        a_override = _flatten_override(overrides.get(article_id))
        a_entities: frozenset[str] | None
        if a_override is not None:
            a_entities = a_override  # real classified result, possibly empty -- KNOWN
        elif production_fidelity_mode:
            a_entities = None  # genuinely unknown: no classification available for this article
        else:
            heuristic = _heuristic_entities(
                article.get("original_title", ""), article.get("original_body")
            )
            # Preserve the ORIGINAL heuristic-mode semantics unchanged (a weak
            # proxy heuristic finding nothing is treated as "no signal", not
            # as a confident empty result -- unlike a real classifier's
            # empty result under production_fidelity_mode/override above).
            a_entities = heuristic if heuristic else None

        scores: dict[str, object] = {}
        decided_label: str | None = None
        decided_step: str | None = None

        # Step 1: exact match, unchanged
        exact_hit = next((c for c in candidates if c.exact_keys & exact_keys), None) if exact_keys else None
        if exact_hit is not None:
            decided_label, decided_step = exact_hit.label, "exact"
            exact_hit.exact_keys |= exact_keys

        # Step 2: shingle match vs representative, now GATED by the same confirm as Step 3
        if decided_label is None:
            best_c, best_score = None, 0.0
            if a_shingles:
                for c in candidates:
                    rep = c.representative
                    b_shingles = compute_shingles(_normalize_title(rep.get("original_title", ""), rep.get("language", "sk")))
                    s = jaccard(a_shingles, b_shingles)
                    if s > best_score:
                        best_score, best_c = s, c
            scores["best_shingle_score"] = round(best_score, 4)
            if best_c is not None and best_score >= shingle_threshold:
                lemma_score = _lemma_bag_jaccard(a_lemma_bag, best_c.lemma_union) if (a_lemma_bag or best_c.lemma_union) else 0.0
                entity_ok = _entities_confirm(a_entities, best_c.entity_union)
                if _confirm(lemma_score, entity_ok, lemma_floor, require_both_signals=require_both_signals):
                    decided_label, decided_step = best_c.label, "shingle_confirmed"

        # Step 3: centroid embedding + conjunctive lemma/entity confirm + temporal decay
        if decided_label is None and a_emb_np is not None:
            best_c, best_rank = None, -1.0
            for c in candidates:
                cosine = cosine_similarity(a_emb_np, c.centroid)
                hours_apart = c.hours_to_nearest_member(ts)
                decayed = cosine * _temporal_decay(hours_apart, temporal_sigma_hours)
                if decayed < embedding_floor:
                    continue
                lemma_score = _lemma_bag_jaccard(a_lemma_bag, c.lemma_union) if (a_lemma_bag or c.lemma_union) else 0.0
                entity_ok = _entities_confirm(a_entities, c.entity_union)
                if not _confirm(lemma_score, entity_ok, lemma_floor, require_both_signals=require_both_signals):
                    continue
                if decayed > best_rank:
                    best_rank, best_c = decayed, c
            scores["best_confirmed_embedding_score"] = round(best_rank, 4) if best_c is not None else 0.0
            scores["best_raw_cosine_any_candidate"] = round(
                max((cosine_similarity(a_emb_np, c.centroid) for c in candidates), default=0.0), 4
            )
            if best_c is not None:
                decided_label, decided_step = best_c.label, "embedding_confirmed"

        if decided_label is not None:
            assignments[article_id] = decided_label
            match_step[article_id] = decided_step
            match_scores[article_id] = scores
            cluster = next(c for c in active if c.label == decided_label)
            if a_emb_np is not None:
                cluster.emb_sum = cluster.emb_sum + a_emb_np
                cluster.member_count += 1
            cluster.lemma_union |= a_lemma_bag
            if a_entities is not None:
                # `is not None`, not truthy -- a KNOWN empty result must still
                # promote the union from "never checked" (None) to "checked,
                # empty" (frozenset()), so a LATER member's disagreement can
                # register as a real veto instead of deferring as unknown.
                cluster.entity_union = (cluster.entity_union or frozenset()) | a_entities
            cluster.min_ts = min(cluster.min_ts, ts)
            cluster.max_ts = max(cluster.max_ts, ts)
            cluster.member_ids.append(article_id)
            continue

        # No match: new cluster
        label = f"rc-{next_label}"
        next_label += 1
        zero_vec = np.zeros_like(a_emb_np) if a_emb_np is not None else np.zeros(1)
        active.append(
            _ActiveCluster(
                label=label,
                representative=article,
                first_seen_at=ts,
                exact_keys=set(exact_keys),
                emb_sum=(a_emb_np.copy() if a_emb_np is not None else zero_vec),
                member_count=1 if a_emb_np is not None else 0,
                lemma_union=set(a_lemma_bag),
                entity_union=a_entities,  # None ("never checked") is preserved, not coerced to empty
                min_ts=ts,
                max_ts=ts,
                member_ids=[article_id],
            )
        )
        assignments[article_id] = label
        match_step[article_id] = "new"
        match_scores[article_id] = scores

    result = ClusteringResult(
        assignments=assignments,
        match_step=match_step,
        match_scores=match_scores,
        params={
            "shingle_threshold": shingle_threshold,
            "embedding_floor": embedding_floor,
            "lemma_floor": lemma_floor,
            "temporal_sigma_hours": temporal_sigma_hours,
            "active_window_hours": active_window_hours,
            "reconcile": reconcile,
            "reconcile_embedding_floor": reconcile_embedding_floor,
        },
        name="redesigned_clustering (centroid + conjunctive confirm + temporal decay)",
    )

    if reconcile:
        result = reconcile_clusters(
            result,
            articles,
            entities_by_article_id=entities_by_article_id,
            embedding_floor=reconcile_embedding_floor,
            lemma_floor=lemma_floor,
            shingle_threshold=shingle_threshold,
            active_window_hours=active_window_hours,
            require_both_signals=require_both_signals,
            production_fidelity_mode=production_fidelity_mode,
        )

    return result


def _flatten_override(entities_json: object) -> frozenset[str] | None:
    """If a caller passed real entities_json (production shape:
    {"persons": [...], "orgs": [...], "locations": [...]}) for a specific
    article via entities_by_article_id, use that instead of the heuristic.
    Returns None only if NOTHING usable was provided at all (not a dict --
    i.e. this article has no override, "unclassified" from this harness's
    point of view) -- NOT when the override IS a dict that happens to
    flatten to an empty set. Those are different states: a real classifier
    that ran and found zero entities is genuine information ("classified,
    confirmed empty"), not "no data" -- collapsing them was a real bug this
    harness had (mirroring the identical bug ADR-012 found and fixed in
    TickerAutomation's own api/clusters/service.py): a `bool(flat)` check
    here silently turned "both sides classified, both empty, 0 overlap
    possible" into "no signal, don't reject", which measurably let several
    adversarial hard-negative pairs with genuinely empty entity sets slip
    through the confirm gate unchallenged. See
    diagnose_and_gate_recall.py."""
    if not isinstance(entities_json, dict):
        return None
    flat: set[str] = set()
    for values in entities_json.values():
        if isinstance(values, list):
            flat.update(str(v) for v in values)
    return frozenset(flat)


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def reconcile_clusters(
    result: ClusteringResult,
    articles: list[dict],
    *,
    entities_by_article_id: dict[str, object] | None = None,
    embedding_floor: float = DEFAULT_EMBEDDING_FLOOR,
    lemma_floor: float = DEFAULT_LEMMA_FLOOR,
    shingle_threshold: float = DEFAULT_SHINGLE_THRESHOLD,
    active_window_hours: float = DEFAULT_ACTIVE_WINDOW_HOURS,
    require_both_signals: bool = False,
    production_fidelity_mode: bool = False,
) -> ClusteringResult:
    """Order-independent batch reconciliation pass (Linger & Hajaiej 2020's
    antidote to streaming order-dependence): revisit every predicted cluster
    with more than one member and re-check EVERY pair with the same
    conjunctive test used at ingestion (never a single best-matching member,
    and never the arrival-order-dependent centroid the streaming pass had
    available at the time -- this runs after the fact, with full pairwise
    information). Any predicted cluster whose members don't all mutually
    confirm is split into its connected components under the confirm graph
    below. This is what can un-corrupt a mega-cluster that already formed --
    the one thing ADR-009's existing entity-overlap guard cannot do, because
    that guard only ever runs on lonely single-article clusters in
    late_clustering, never on a cluster that already has members.

    Edge rule per pair (i, j) inside the same predicted cluster:
      - exact-match keys overlap -> trusted edge (never split these apart)
      - OR (title shingle Jaccard >= shingle_threshold
            AND (lemma_bag_jaccard OR entity overlap) confirms) -> edge
      - OR (embedding cosine(i, j) >= embedding_floor
            AND within active_window_hours of each other
            AND (lemma_bag_jaccard OR entity overlap) confirms)
        -> edge

    This can also be run standalone (independent of run()'s reconcile=True
    default) against ANY assignment -- e.g. to audit production's own
    replay (algorithms/baseline.py's ClusteringResult) for how many of its
    mega-clusters this reconciliation logic would split, without changing
    how those clusters were formed.
    """
    overrides = entities_by_article_id or {}
    by_id = {a["id"]: a for a in articles}
    active_window = timedelta(hours=active_window_hours)

    def entities_for(article_id: str, article: dict) -> frozenset[str] | None:
        override = _flatten_override(overrides.get(article_id))
        if override is not None:
            return override  # real classified result, possibly empty -- KNOWN
        if production_fidelity_mode:
            return None  # genuinely unknown
        heuristic = _heuristic_entities(article.get("original_title", ""), article.get("original_body"))
        return heuristic if heuristic else None

    groups: dict[str, list[str]] = {}
    for aid, label in result.assignments.items():
        groups.setdefault(label, []).append(aid)

    new_assignments: dict[str, str] = {}
    new_match_step = dict(result.match_step)
    split_count = 0
    next_suffix = 1

    for label, member_ids in groups.items():
        if len(member_ids) < 2:
            new_assignments[member_ids[0]] = label
            continue

        uf = _UnionFind(member_ids)
        for i in range(len(member_ids)):
            ai = by_id[member_ids[i]]
            for j in range(i + 1, len(member_ids)):
                aj = by_id[member_ids[j]]
                if uf.find(member_ids[i]) == uf.find(member_ids[j]):
                    continue

                exact_i, exact_j = _exact_keys(ai), _exact_keys(aj)
                if exact_i & exact_j:
                    uf.union(member_ids[i], member_ids[j])
                    continue

                lang_i, lang_j = ai.get("language", "sk"), aj.get("language", "sk")
                lemma_i = _lemma_bag(ai.get("original_title", ""), lang_i)
                lemma_j = _lemma_bag(aj.get("original_title", ""), lang_j)
                lemma_score = _lemma_bag_jaccard(lemma_i, lemma_j)
                ent_i = entities_for(member_ids[i], ai)
                ent_j = entities_for(member_ids[j], aj)
                entity_ok = _entities_confirm(ent_i, ent_j)
                confirmed = _confirm(lemma_score, entity_ok, lemma_floor, require_both_signals=require_both_signals)

                shingles_i = compute_shingles(_normalize_title(ai.get("original_title", ""), lang_i))
                shingles_j = compute_shingles(_normalize_title(aj.get("original_title", ""), lang_j))
                if shingles_i and jaccard(shingles_i, shingles_j) >= shingle_threshold and confirmed:
                    uf.union(member_ids[i], member_ids[j])
                    continue

                emb_i, emb_j = ai.get("embedding"), aj.get("embedding")
                if emb_i is None or emb_j is None:
                    continue
                ts_i = _parse_ts(ai.get("ingested_ts"), datetime.now())
                ts_j = _parse_ts(aj.get("ingested_ts"), datetime.now())
                if abs(ts_i - ts_j) > active_window:
                    continue
                cosine = cosine_similarity(emb_i, emb_j)
                if cosine < embedding_floor:
                    continue

                if confirmed:
                    uf.union(member_ids[i], member_ids[j])

        components: dict[str, list[str]] = {}
        for aid in member_ids:
            root = uf.find(aid)
            components.setdefault(root, []).append(aid)

        if len(components) == 1:
            for aid in member_ids:
                new_assignments[aid] = label
            continue

        split_count += 1
        for comp_ids in components.values():
            new_label = f"{label}-split{next_suffix}"
            next_suffix += 1
            for aid in comp_ids:
                new_assignments[aid] = new_label
                if new_match_step.get(aid) not in ("exact", "shingle_confirmed"):
                    new_match_step[aid] = "reconciled_split"

    return ClusteringResult(
        assignments=new_assignments,
        match_step=new_match_step,
        match_scores=result.match_scores,
        params={**result.params, "reconciled_cluster_splits": split_count},
        name=f"{result.name} + reconciled",
    )
