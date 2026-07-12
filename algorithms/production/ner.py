"""VERBATIM COPY of the logic in api/ingestion/deduplication/ner.py.

Copied unchanged: _MIN_ENTITY_OVERLAP, _TIME_WINDOW, _flatten_entities,
entities_confirm_same_story (lines 19-65).

`candidate_matches_entities()` below is a direct extraction of the per-candidate
loop body inside NerChecker.find_cluster_by_entities (lines 106-115) — the part
that doesn't touch the DB. The surrounding SQL query (fetch active clusters in
a +-2h window with non-null entities_json) is reimplemented as a plain filter
in production/cascade.py; the comparison itself is unchanged.

IMPORTANT — there are two different entity-comparison paths in production and
they are NOT interchangeable:
  - NerChecker.find_cluster_by_entities (candidate_matches_entities here) is
    what runs on every incoming article during normal ingestion (Step 3 of
    find_cluster_for). It has no "confirmed different" concept — insufficient
    overlap just falls through to Step 4.
  - entities_confirm_same_story is tri-state (True/False/None) and is ONLY
    used by late_clustering's _try_merge, where a confirmed mismatch actively
    REJECTS a high-embedding-similarity merge (see ADR-009).
production/cascade.py's decide() mirrors the ingestion path (first one).
"""
from __future__ import annotations

from datetime import timedelta

_MIN_ENTITY_OVERLAP = 2
_TIME_WINDOW = timedelta(hours=2)


def _flatten_entities(entities_json: object) -> set[str]:
    """entities_json is stored as {"persons": [...], "orgs": [...], "locations": [...]}.
    Flatten to a lowercase string set for overlap comparison."""
    if not isinstance(entities_json, dict):
        return set()
    flat: set[str] = set()
    for values in entities_json.values():
        if isinstance(values, list):
            flat.update(str(v).lower() for v in values)
    return flat


def entities_confirm_same_story(
    a_entities_json: object, b_entities_json: object, *, min_overlap: int = _MIN_ENTITY_OVERLAP
) -> bool | None:
    """Compare two clusters'/articles' entities_json for shared named entities.

    Distinguishes "never classified" (entities_json IS NULL — classify() has
    not run yet on this cluster's representative) from "classified but found
    zero entities" (entities_json = {"persons": [], "orgs": [], "locations":
    []} — the AI ran and genuinely extracted nothing, e.g. an abstract policy
    article with no named people/orgs/places). Both look like "no data" if
    only checking for an empty flattened set, but they mean different things:
    the former has no signal at all, the latter is classification output that
    should be trusted like any other — silently treating it as "unknown" lets
    two unrelated but entity-sparse articles (e.g. two abstract social-policy
    stories) merge on embedding similarity alone with no real confirmation.

    Returns:
        True  — both sides classified, overlap >= min_overlap: same story.
        False — both sides classified (entities_json is not None on both,
                even if one/both flatten to empty) but overlap insufficient:
                a genuine signal these are DIFFERENT stories, even at high
                embedding similarity.
        None  — entities_json is None (classification hasn't run) on at
                least one side. Caller should degrade gracefully — a fresh
                article may not have been through the AI classify step yet.
    """
    if a_entities_json is None or b_entities_json is None:
        return None
    a_flat = _flatten_entities(a_entities_json)
    b_flat = _flatten_entities(b_entities_json)
    return len(a_flat & b_flat) >= min_overlap


def candidate_matches_entities(
    incoming: set[str], candidate_entities_json: object, *, min_overlap: int = _MIN_ENTITY_OVERLAP
) -> bool:
    """Extracted from NerChecker.find_cluster_by_entities's loop body
    (api/ingestion/deduplication/ner.py:106-115). `incoming` is already
    lowercased (production does `{e.lower() for e in entities}` once before
    the loop — replicate that at the call site, see cascade.py)."""
    if not isinstance(candidate_entities_json, dict):
        return False
    cluster_entities: set[str] = set()
    for values in candidate_entities_json.values():
        if isinstance(values, list):
            cluster_entities.update(str(v).lower() for v in values)
    overlap = incoming & cluster_entities
    return len(overlap) >= min_overlap
