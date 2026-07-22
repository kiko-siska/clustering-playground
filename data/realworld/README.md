# Real-world dedup dataset

Why this exists: the dev-DB export (`../articles_full.json`, 1061 articles / 966
clusters) has **zero genuine cross-agency duplicates** — every cluster has
`unique_agency_count == 1`. It's useless as ground truth for a dedup fix
because there is nothing to actually recall. This directory builds a real
labeled dataset instead.

## Provenance

1. **`fetch_feeds.py`** — pulls live RSS from public feeds: sita.sk,
   aktuality.sk, sme.sk, teraz.sk (TASR stand-in — TASR itself has no public
   feed), ceskenoviny.cz (ČTK). Reuters, AP, and pravda.sk have no scrapeable
   direct RSS, so those are mirrored via Google News `site:`-scoped RSS
   (documented in the script). Output: `raw_feeds.json`, 453 raw items.
2. **`story_groups.py`** — hand-verified ground truth. Every one of the 453
   items was read; 35 groups (78 pairs) are confirmed the same real-world
   event across multiple sources (e.g. Kevin Keegan's death reported by
   sme.sk/ČTK/Reuters). Ambiguous same-topic-but-different-fact candidates
   were deliberately excluded rather than guessed.
3. **`synthetic_hard_negatives.py`** — 24 hand-written adversarial pairs
   across 4 categories (casualty-count, sports-recap, political-statement,
   economic-indicator) that share near-identical boilerplate phrasing but
   describe different events. These stress the exact failure mode found in
   `algorithms/my_clustering.py`'s docstring (shared surface phrasing across
   unrelated stories).
4. **`build_dataset.py`** — combines the above into `labeled_dataset.json`
   (**not committed** — see below), attaching a real
   `intfloat/multilingual-e5-large` embedding to every article using
   production's exact input construction
   (`f"query: {title} {body}"`, `normalize_embeddings=True`). Also strips
   Google News' `" - Reuters"`/`" - AP News"`/etc. title suffixes, which
   otherwise create false shared shingles across unrelated articles (caught
   and fixed during collection — a collection artifact, not a production
   finding).

`labeled_dataset.json` is **git-ignored** (15MB of embeddings, fully
regenerable): run `python build_dataset.py` to rebuild it from the committed
`raw_feeds.json` + `story_groups.py` + `synthetic_hard_negatives.py`.

Composition: 494 articles — 446 `real_collected` (35 story-group clusters +
355 singleton clusters) + 48 `synthetic_hard_negative` (24 pairs, each its
own singleton cluster).

## Root-cause finding (2026-07-20)

Re-running `tune_gray_zone_real.py`'s grid search against this dataset (same
methodology as `tune_gray_zone.py` on the dev-DB data) found **no threshold or
signal combination fixes production's dedup recall** — and, unlike the dev-DB
run, this time the reason is precisely diagnosable because real positives
exist to check against:

- 47 of 51 "missed" real duplicate pairs already score ≥0.85 pairwise on real
  e5-large embeddings — production's own threshold would catch them
  individually.
- They're missed anyway because unrelated articles accrete into mega-clusters
  during the streaming replay (one reached size 76; an unrelated pravda.sk
  fashion piece and a Miro Žbirka concert piece scored 0.888 cosine). Real
  duplicates get siphoned onto a false representative before ever meeting
  their true partner.
- **Mechanism, confirmed against the production code**: at ingestion,
  `api/ingestion/pipeline.py::ingest_item` never passes `entities` to
  `find_cluster_for()`, so the entity-overlap step (Step 3) is a no-op live —
  Step 4 (single-best embedding cosine ≥ 0.85, **no entity guard**) is the
  real decision-maker at ingestion. `docs/ADRs/ADR-009.md` §6 already measured
  that e5-large similarity for same-language Slovak news "sits in the
  0.82–0.88 range regardless of topic" with "no reliable separation
  threshold." The entity-overlap guard ADR-009 added
  (`entities_confirm_same_story`) only protects the *late-clustering*
  reconciliation path (single-article clusters) — it can never un-corrupt a
  mega-cluster that already accreted at ingestion. That gap is the bug.
- Confirmed **not a dataset artifact**: the identical failure magnitude
  reproduces against the old dev-DB data with the same grid search.
- **Hard negatives**: all 24/24 adversarial pairs would merge in isolation —
  embedding cosine alone cannot separate paraphrase from true duplicate at
  STVR's actual Slovak news-sentence patterns.

This is architecture-level, not a threshold to tune — see the redesign work
tracked against this dataset for the proposed fix and draft ADR-011.
