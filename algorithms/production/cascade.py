"""Mirrors the cascade orchestration in api/clusters/service.py::find_cluster_for
(lines 27-107) — same 4 steps, same order, same short-circuit behavior. The SQL
queries that fetch candidate clusters from Postgres are replaced with plain
Python filtering over the in-memory dataset; the decision logic per step is
unchanged (imported from the sibling shingle.py/ner.py/embedding.py, which are
themselves verbatim copies).

WHAT'S ACTUALLY PASTE-BACK-ABLE vs. WHAT'S NOT: the threshold constants and
pure functions in shingle.py/ner.py/embedding.py are byte-identical to
production and paste back directly. `decide_pair`, `candidate_matches_entities`,
and `run_stream` in THIS file are not — production's real equivalent
(`find_cluster_for` + the async Checker classes) is async, talks to
AsyncSession/pgvector, and has no single-file counterpart to paste over. If
you reshape the CASCADE (step order, a new step, how candidates are chosen),
that's an architecture-level change to translate by hand into
`find_cluster_for` and the Checker classes — not a copy-paste. See README.md's
"Plugging a validated change back" section.

Two entry points:

  decide_pair(article, candidate, ...) — the per-candidate decision production
  makes for ONE incoming article against ONE existing cluster representative.
  This is "is this a cluster or not" for a single pair — use it to test
  specific article pairs (see the GUI's pairwise inspector) without running
  the whole dataset through the cascade.

  run_stream(articles, ...) — replays the cascade over a whole dataset in
  ingestion order (chronological), maintaining active clusters exactly like
  find_cluster_for does across many incoming articles. This is what
  algorithms/baseline.py calls.

IMPORTANT — Step 3 (NER) is currently DEAD CODE in live ingestion. Checked
both call sites of find_cluster_for: api/ingestion/pipeline.py:42 and
api/editorial/service.py:716 — neither passes an `entities` argument, so it's
always None at the real call sites, meaning Step 3 always no-ops in today's
running system (matches find_cluster_for's own docstring: "Skipped when
entities is None (EPIC-4 not yet available)"). The ONLY place entity-overlap
logic actually executes today is late_clustering's _try_merge, via the
DIFFERENT tri-state entities_confirm_same_story function (see ner.py). So:
if you're asking "what can production catch on text alone, right now, with
no embeddings" — the honest answer is Steps 1+2 only (exact match + shingle
Jaccard); set use_ner=False (or the GUI's "Use NER step" checkbox off) to see
that number. Leaving NER on tests the Step-3 code path in isolation — useful
for validating the logic itself (e.g. before EPIC-4 wires it up), but it is
NOT representative of current production behavior.

Caveat shared by both (see also algorithms/production/ner.py's docstring):
production's Step 3 (NER) compares the INCOMING ARTICLE's freshly-extracted
entities (from EPIC-4 AI classification, computed before clustering, never
persisted per-article) against the CANDIDATE CLUSTER's entities_json. Since
this playground only has cluster-level entities_json (persisted), there is no
ground truth for a given article's own extracted entities unless it happens
to be a cluster representative. Where `article_entities` isn't supplied, Step
3 is skipped for that article/pair, exactly like production skips it when
EPIC-4 classification hasn't run yet (find_cluster_for's own graceful
degradation, clusters/service.py:32-33).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from functools import lru_cache

from algorithms.production.embedding import _SIMILARITY_THRESHOLD, cosine_similarity
from algorithms.production.ner import _MIN_ENTITY_OVERLAP, _TIME_WINDOW, _flatten_entities, candidate_matches_entities
from algorithms.production.shingle import _DEFAULT_THRESHOLD, _normalize_title, compute_shingles, jaccard

DEFAULT_ACTIVE_WINDOW_HOURS = 72  # mirrors settings.queue_max_age_hours usage in clusters/service.py


@lru_cache(maxsize=4096)
def _lemma_shingle_tokens(title: str, language: str) -> tuple[str, ...]:
    """Cached: run_stream compares one article's title against every active
    cluster's representative title, so the same representative title gets
    looked up repeatedly across a full-dataset replay — Stanza inference is
    far too slow to redo per comparison."""
    from algorithms.layers.pipeline import normalize as normalize_lemma

    return tuple(normalize_lemma(title, language=language))


def _title_tokens_for_shingle(article: dict, use_lemma_shingles: bool) -> tuple[str, ...] | list[str]:
    """Tokens fed into compute_shingles() for Step 2. Surface-form path
    (default) is production's exact _normalize_title. Lemma path is lazy-
    imported so surface-form-only callers (CLI, tests, production itself)
    never pay for stanza/the Slovak model."""
    title, language = article.get("original_title", ""), article.get("language", "sk")
    if use_lemma_shingles:
        return _lemma_shingle_tokens(title, language)
    return _normalize_title(title, language)


def _article_embedding(article: dict, use_labse_embedding: bool) -> list[float] | None:
    """Vector fed into cosine_similarity() for Step 4. Precomputed path
    (default) reads production's real e5-large vector off the article dict —
    exactly what find_cluster_for/EmbeddingChecker compares. LaBSE path is
    lazy-imported (algorithms/layers/embedding_labse.py) so precomputed-only
    callers never pay for sentence-transformers/the model download, and
    computes live from title+body text instead of the stored field — this
    means it also works on datasets exported without embeddings."""
    if use_labse_embedding:
        from algorithms.layers.embedding_labse import embed_article

        return embed_article(article.get("original_title", ""), article.get("original_body"))
    return article.get("embedding")


def _exact_keys(article: dict) -> set[str]:
    return {
        k
        for k in (article.get("content_hash"), article.get("agency_external_id"), article.get("source_url"))
        if k
    }


@dataclass
class Decision:
    matched: bool
    step: str | None  # "exact" | "shingle" | "ner" | "embedding" | None
    scores: dict[str, object] = field(default_factory=dict)


def decide_pair(
    article: dict,
    candidate: dict,
    *,
    article_entities: object = None,
    candidate_entities: object = None,
    shingle_threshold: float = _DEFAULT_THRESHOLD,
    embedding_threshold: float = _SIMILARITY_THRESHOLD,
    ner_min_overlap: int = _MIN_ENTITY_OVERLAP,
    skip_exact_match: bool = False,
    use_ner: bool = False,
    use_embedding: bool = True,
    use_lemma_shingles: bool = False,
    use_labse_embedding: bool = False,
    evaluate_all_layers: bool = False,
) -> Decision:
    """Would find_cluster_for's cascade merge `article` into a cluster
    represented by `candidate`? Runs the exact same 4 steps, in order, for
    this one pair. `article_entities`/`candidate_entities` are each the raw
    entities_json dict ({"persons": [...], "orgs": [...], "locations": [...]})
    if you have it, else None (Step 3 is skipped, matching production's
    graceful degradation).

    use_ner defaults to False: Step 3 never fires at ingestion today (see
    cascade.py's module docstring — both call sites of find_cluster_for omit
    `entities`), so the honest default mirrors what's actually live. Pass
    use_ner=True to test Step 3's logic in isolation.

    use_lemma_shingles defaults to False: production's real Step 2
    (api/ingestion/deduplication/shingle.py) shingles SURFACE-FORM title
    tokens, never lemmatized. False here is what's actually live — same
    reasoning as use_ner. Pass True to instead shingle the experimental
    Layer 1+2 lemma pipeline's output (algorithms/layers/pipeline.normalize)
    for that pair; this is a playground-only variant with no production
    equivalent to paste back (unlike the surface-form path, which is
    byte-identical to shingle.py's _normalize_title).

    use_labse_embedding defaults to False: production's real Step 4 compares
    precomputed intfloat/multilingual-e5-large vectors (already multilingual/
    Slovak-capable). False here reads that precomputed `embedding` field —
    what's actually live. Pass True to instead embed title+body LIVE with
    LaBSE (algorithms/layers/embedding_labse.py) for comparison; 0.85 is
    calibrated for e5-large's distribution and does NOT transfer to LaBSE's —
    see that module's docstring before trusting a threshold in this mode.

    evaluate_all_layers defaults to False: production short-circuits, so
    False returns as soon as a step matches (what's actually live). Pass True
    to keep evaluating every ENABLED step (still gated by use_ner/
    use_embedding) even after an earlier one already matched, so `scores`
    carries a value for each layer to compare — diagnostic only, the returned
    `step`/`matched` still reflect the first step to match under the normal
    exact > shingle > ner > embedding precedence.
    """
    scores: dict[str, object] = {}
    decided_matched = False
    decided_step: str | None = None

    # Step 1: exact match — always attempted first, nothing can have decided yet.
    if not skip_exact_match:
        overlap = _exact_keys(article) & _exact_keys(candidate)
        scores["exact_match_keys"] = sorted(overlap) if overlap else None
        if overlap:
            decided_matched, decided_step = True, "exact"
            if not evaluate_all_layers:
                return Decision(True, "exact", scores)

    # Step 2: title shingle Jaccard
    if decided_step is None or evaluate_all_layers:
        a_tokens, b_tokens = _title_tokens_for_shingle(article, use_lemma_shingles), _title_tokens_for_shingle(
            candidate, use_lemma_shingles
        )
        a_shingles = compute_shingles(a_tokens)
        b_shingles = compute_shingles(b_tokens)
        shingle_score = jaccard(a_shingles, b_shingles) if a_shingles else 0.0
        scores["shingle_score"] = round(shingle_score, 4)
        if a_shingles and shingle_score >= shingle_threshold and decided_step is None:
            decided_matched, decided_step = True, "shingle"
            if not evaluate_all_layers:
                return Decision(True, "shingle", scores)

    # Step 3: NER overlap (only if we have entities for the incoming article —
    # mirrors find_cluster_for skipping this step when entities is None)
    if use_ner and article_entities is not None and (decided_step is None or evaluate_all_layers):
        incoming = {e.lower() for values in article_entities.values() if isinstance(values, list) for e in values}
        scores["ner_incoming_entities"] = sorted(incoming)
        if candidate_matches_entities(incoming, candidate_entities, min_overlap=ner_min_overlap) and decided_step is None:
            decided_matched, decided_step = True, "ner"
            if not evaluate_all_layers:
                return Decision(True, "ner", scores)

    # Step 4: embedding cosine similarity
    if decided_step is None or evaluate_all_layers:
        a_emb = _article_embedding(article, use_labse_embedding)
        b_emb = _article_embedding(candidate, use_labse_embedding)
        if use_embedding and a_emb is not None and b_emb is not None:
            emb_score = cosine_similarity(a_emb, b_emb)
            scores["embedding_score"] = round(emb_score, 4)
            if emb_score >= embedding_threshold and decided_step is None:
                decided_matched, decided_step = True, "embedding"
                if not evaluate_all_layers:
                    return Decision(True, "embedding", scores)
        else:
            scores["embedding_score"] = None

    return Decision(decided_matched, decided_step, scores)


@dataclass
class ClusteringResult:
    """Output of a playground clustering run.

    assignments: article_id -> playground cluster label (a fresh id space,
        NOT the production cluster_id — kept separate so comparisons against
        production are honest).
    match_step: article_id -> which step matched ("exact"/"shingle"/"ner"/
        "embedding"/"new").
    match_scores: article_id -> whatever numeric scores were actually
        COMPUTED for that article, one key per step evaluated:
        "exact_match_keys" (list[str] | None), "shingle_score" (float),
        "ner_overlap" (int), "embedding_score" (float). Because the cascade
        short-circuits (matches production's real behavior — a step is never
        reached once an earlier one already matched), a key's absence means
        that step was never evaluated for this article, not that it scored
        zero. Only run_stream populates this (my_clustering.py's algorithm
        isn't required to); empty dict per article if absent.
    """

    assignments: dict[str, str]
    match_step: dict[str, str] = field(default_factory=dict)
    match_scores: dict[str, dict[str, object]] = field(default_factory=dict)
    params: dict[str, object] = field(default_factory=dict)
    name: str = "unnamed"


@dataclass
class _ActiveCluster:
    label: str
    representative: dict
    entities_json: object
    first_seen_at: datetime
    exact_keys: set[str]


def _parse_ts(value: str | None, fallback: datetime) -> datetime:
    if not value:
        return fallback
    return datetime.fromisoformat(value)


def run_stream(
    articles: list[dict],
    *,
    shingle_threshold: float = _DEFAULT_THRESHOLD,
    embedding_threshold: float = _SIMILARITY_THRESHOLD,
    ner_min_overlap: int = _MIN_ENTITY_OVERLAP,
    ner_window_hours: float = _TIME_WINDOW.total_seconds() / 3600,
    active_window_hours: float = DEFAULT_ACTIVE_WINDOW_HOURS,
    use_ner: bool = False,
    use_embedding: bool = True,
    use_lemma_shingles: bool = False,
    use_labse_embedding: bool = False,
    evaluate_all_layers: bool = False,
    entities_by_article_id: dict[str, object] | None = None,
) -> ClusteringResult:
    """Replay find_cluster_for over `articles` in ingestion order, maintaining
    active clusters exactly like production does. Step 2 and Step 4 pick the
    BEST-scoring candidate (matches ShingleChecker/EmbeddingChecker, which
    both explicitly track a running best score / ORDER BY distance). Step 3
    picks the FIRST candidate (within the time window) whose entities overlap
    — matches NerChecker.find_cluster_by_entities, which returns on the first
    hit while iterating query rows with no ORDER BY; this replay iterates
    candidates in cluster-creation order as the closest available proxy for
    "DB row order," which is not itself guaranteed by Postgres without an
    explicit ORDER BY.

    entities_by_article_id: optional article_id -> entities_json. Needed for
    Step 3 to ever fire (see cascade.py module docstring caveat).

    use_ner defaults to False: Step 3 never fires at ingestion in the live
    system today (see module docstring), so the default here matches
    production-as-deployed. Pass use_ner=True to test Step 3's logic
    in isolation — expect it to disagree with the pairwise inspector on
    individual pairs when entities are only available for representatives
    (see README's "Plugging a validated change back" caveats).

    use_lemma_shingles defaults to False for the same reason as use_ner:
    production's Step 2 never lemmatizes, so False is what's actually live.
    Pass True to shingle-match on the experimental Layer 1+2 lemma pipeline
    (algorithms/layers/) instead of surface forms — playground-only, no
    production equivalent.

    use_labse_embedding defaults to False: production compares precomputed
    e5-large vectors, so False reads that field — what's actually live. Pass
    True to embed title+body LIVE with LaBSE instead (algorithms/layers/
    embedding_labse.py); 0.85 does not transfer to LaBSE's score
    distribution, see that module's docstring.

    evaluate_all_layers defaults to False: production's real find_cluster_for
    SHORT-CIRCUITS — once a step matches, later steps never run for that
    article (that's what the default replays). Pass True to keep evaluating
    every ENABLED step (still gated by use_ner/use_embedding — this doesn't
    turn on a disabled step) even after an earlier one already matched, so
    match_scores carries a score for each layer to compare side by side. This
    is diagnostic only: which cluster an article joins and match_step are
    UNCHANGED — the first step to match under the normal exact > shingle >
    ner > embedding precedence still wins, later "would-be" scores are purely
    informational. Recorded scores are each step's best-vs-ANY-active-
    candidate, which may not be the candidate the article was actually
    assigned to.
    """
    ordered = sorted(articles, key=lambda a: a.get("ingested_ts") or "")
    entities_by_article_id = entities_by_article_id or {}

    active_clusters: list[_ActiveCluster] = []
    assignments: dict[str, str] = {}
    match_step: dict[str, str] = {}
    match_scores: dict[str, dict[str, object]] = {}
    next_label = 1

    ner_window = timedelta(hours=ner_window_hours)
    active_window = timedelta(hours=active_window_hours)

    for article in ordered:
        article_id = article["id"]
        ts = _parse_ts(article.get("ingested_ts"), datetime.now())
        exact_keys = _exact_keys(article)
        candidates = [c for c in active_clusters if (ts - c.first_seen_at) <= active_window]
        scores: dict[str, object] = {}
        decided_label: str | None = None
        decided_step: str | None = None

        # Step 1 — always attempted first regardless of evaluate_all_layers,
        # nothing can have "decided" yet.
        exact_hit = next((c for c in candidates if c.exact_keys & exact_keys), None) if exact_keys else None
        if exact_hit is not None:
            scores["exact_match_keys"] = sorted(exact_hit.exact_keys & exact_keys)
            decided_label, decided_step = exact_hit.label, "exact"
            exact_hit.exact_keys |= exact_keys

        # Step 2: best shingle match. Gate: skip entirely once something else
        # already decided, UNLESS evaluate_all_layers asked to keep going —
        # either way, decided_label is only ever SET when still None, so the
        # first step to match (exact > shingle > ner > embedding) always wins.
        if decided_label is None or evaluate_all_layers:
            best_c, best_score = None, 0.0
            a_shingles = compute_shingles(_title_tokens_for_shingle(article, use_lemma_shingles))
            if a_shingles:
                for c in candidates:
                    b_shingles = compute_shingles(_title_tokens_for_shingle(c.representative, use_lemma_shingles))
                    score = jaccard(a_shingles, b_shingles)
                    if score > best_score:
                        best_score, best_c = score, c
                scores["shingle_score"] = round(best_score, 4)
            if best_c is not None and best_score >= shingle_threshold and decided_label is None:
                decided_label, decided_step = best_c.label, "shingle"

        # Step 3: first NER match within window (query/row-order proxy, see docstring)
        if use_ner and (decided_label is None or evaluate_all_layers):
            article_entities = entities_by_article_id.get(article_id)
            if article_entities is not None:
                incoming = {
                    e.lower() for values in article_entities.values() if isinstance(values, list) for e in values
                }
                window_candidates = [c for c in candidates if abs(ts - c.first_seen_at) <= ner_window]
                best_overlap = max(
                    (len(incoming & _flatten_entities(c.entities_json)) for c in window_candidates), default=0
                )
                scores["ner_overlap"] = best_overlap
                ner_hit = next(
                    (c for c in window_candidates if candidate_matches_entities(incoming, c.entities_json, min_overlap=ner_min_overlap)),
                    None,
                )
                if ner_hit is not None and decided_label is None:
                    decided_label, decided_step = ner_hit.label, "ner"

        # Step 4: best embedding match
        if decided_label is None or evaluate_all_layers:
            a_emb = _article_embedding(article, use_labse_embedding)
            if use_embedding and a_emb is not None:
                best_c, best_score = None, 0.0
                for c in candidates:
                    cand_emb = _article_embedding(c.representative, use_labse_embedding)
                    if cand_emb is None:
                        continue
                    score = cosine_similarity(a_emb, cand_emb)
                    if score > best_score:
                        best_score, best_c = score, c
                scores["embedding_score"] = round(best_score, 4)
                if best_c is not None and best_score >= embedding_threshold and decided_label is None:
                    decided_label, decided_step = best_c.label, "embedding"

        if decided_label is not None:
            assignments[article_id] = decided_label
            match_step[article_id] = decided_step
            match_scores[article_id] = scores
            continue

        # No match: new cluster
        label = f"pg-{next_label}"
        next_label += 1
        active_clusters.append(
            _ActiveCluster(
                label=label,
                representative=article,
                entities_json=entities_by_article_id.get(article_id),
                first_seen_at=ts,
                exact_keys=set(exact_keys),
            )
        )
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
            "ner_min_overlap": ner_min_overlap,
            "ner_window_hours": ner_window_hours,
            "active_window_hours": active_window_hours,
            "use_ner": use_ner,
            "use_embedding": use_embedding,
            "use_lemma_shingles": use_lemma_shingles,
            "use_labse_embedding": use_labse_embedding,
            "evaluate_all_layers": evaluate_all_layers,
        },
        name="baseline_replay",
    )
