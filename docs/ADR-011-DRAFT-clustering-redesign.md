# ADR-011 (DRAFT) — Dedup clustering redesign: centroid comparison, conjunctive confirm, order-independent reconciliation

**Status:** Draft — for review, NOT yet a decision. This lives in the
`clustering-playground` sandbox, not `TickerAutomation/docs/ADRs/`. Natan
places it there (renumbered/adjusted as needed) only after reviewing the
validation numbers below.

**Date:** 2026-07-20
**Author:** clustering-playground experiment (branch
`experiment/clustering-redesign-sonnet5`, spun off `data/realworld-dedup-dataset`)
**Jira:** none yet — no story exists for this; it should be scoped before any
implementation work starts against `api/`.

## Context

`docs/ADRs/ADR-009.md` already documented that e5-large embedding similarity
for same-language Slovak news sits in the 0.82–0.88 range "regardless of
topic," with "no reliable separation threshold," and added an entity-overlap
guard (`entities_confirm_same_story`) to `late_clustering`'s reconciliation
path to reject high-similarity false merges there.

That guard cannot fix the failure mode found while building
`data/realworld/labeled_dataset.json` (453 real hand-verified RSS items, 35
duplicate story-groups / 78 real pairs, plus 24 adversarial synthetic
hard-negative pairs — see that directory's `README.md` for full provenance):

- 47 of 51 missed real duplicate pairs already score ≥0.85 pairwise on real
  e5-large embeddings — production's own Step-4 threshold would catch them
  **individually**.
- They're missed anyway because unrelated articles accrete into
  mega-clusters during streaming replay (one reached size 76 in this
  dataset; an unrelated fashion piece and a concert piece scored 0.888
  cosine and shared a cluster). Real duplicates get siphoned onto a false
  representative before ever meeting their true partner.
- **Confirmed mechanism**: `api/ingestion/pipeline.py::ingest_item` (line 40)
  never passes `entities` to `find_cluster_for()`
  (`api/clusters/service.py:27`), so Step 3 (NER overlap) is dead code at
  ingestion — Step 4 (embedding cosine ≥ 0.85 via pgvector, no entity guard)
  is the real decision-maker, and it compares the incoming article against
  **individual active cluster representatives** one at a time (whichever the
  SQL query returns as the best match), never against the cluster as a
  whole.
- This is not a dev-DB artifact: the dev-DB export has zero genuine
  cross-agency duplicates to check against in the first place
  (`unique_agency_count == 1` on all 966 clusters) — the real-world dataset
  exists specifically because that ground truth was unusable.
- Grid-searching the same single embedding threshold cannot fix this (see
  `tune_gray_zone_real.py` — no config in that search produced new true
  positives without also producing new false positives). This is an
  **architecture** problem: comparing against one best-matching individual
  member has no coherence bound. It is not a number to retune.

Industry references consulted (not re-derived here, see full citations in
the task brief this ADR was written against):

1. Miranda et al. 2018 (EMNLP), *Multilingual Clustering of Streaming News* —
   compare to a **cluster representation** (pooled aggregate), never chain
   through individual best-matching members; combine multiple sparse
   representations into one aggregated decision, not a single cosine.
2. Staykovski et al. 2021, *Event-Driven News Stream Clustering using
   Entity-Aware Contextual Embeddings* — entity-aware signals should reflect
   event boundaries, plus a temporal (Gaussian) kernel penalizing cross-time
   merges.
3. Linger & Hajaiej 2020 (ECIR), *Batch Clustering for Multilingual News
   Streaming* — mini-batch / reconciliation passes as the antidote to
   streaming order-dependence; a corrupted cluster can be split later, not
   just prevented at commit time.

## Decision

Adopt four changes, validated against `data/realworld/labeled_dataset.json`
in this playground (`algorithms/redesigned_clustering.py`,
`validate_redesign.py` → `data/realworld/VALIDATION_REPORT.md`):

### 1. Compare to a cluster centroid, not a single best-matching member

Each active cluster maintains a running mean embedding (normalized), a union
of member lemma-bags, and a union of member entities. An incoming article's
embedding is compared to this aggregate, never to whichever single member
scored highest. This bounds cluster drift: no single lucky high-cosine
article can pull the aggregate far enough to admit the next unrelated one on
its own.

### 2. Conjunctive multi-feature confirm on every text-similarity signal

Both the shingle-match path and the embedding path require the raw
similarity score above its floor **AND** (lemma-bag overlap **OR** entity
overlap) — logical AND between the "how similar does this look" family and
the "do these actually share content" family, never a single number and
never a weighted blend of the two (a low-threshold weighted blend was
already shown to collapse on this exact data in
`algorithms/my_clustering.py`'s prior experiment — the embedding term alone
clears the bar whenever it's even moderately positive, so the second signal
never gets to veto anything).

**Correction found mid-validation, and the main reason this decision took
longer than the original hypothesis**: the first version of this design left
production's Step 2 (title shingle Jaccard) unconditional, on the assumption
that it was "already high-precision and not implicated by the root-cause
finding." Empirical check against the 24 synthetic hard negatives falsified
that assumption directly: title shingle Jaccard hit the maximum possible
score, 1.0, on 16 of 24 hard-negative pairs — **higher than any of the 78
real cross-agency duplicate pairs** (max 0.5, median 0.0), because the
adversarial pairs were deliberately written with near-identical sentence
templates differing only in the named specifics. Since real duplicates in
this corpus never cross the shingle threshold on their own anyway, gating
Step 2 behind the same conjunctive confirm cost nothing measurable and
removed a concrete, demonstrated false-positive source production has today
and doesn't currently guard at all.

### 3. Temporal gating + order-independent reconciliation

The streaming pass keeps production's hard `active_window_hours` cutoff
(default 72h, unchanged) and adds a soft Gaussian time-decay on top of the
embedding score (`temporal_sigma_hours`), so temporally distant confirms
count for less even inside the window.

Separately, a `reconcile()` pass runs after the streaming replay (and can
run standalone, against **any** existing assignment, including production's
own unchanged output — see below): it rebuilds each predicted cluster's
membership as connected components of a stricter pairwise confirm graph
(exact match, or shingle+confirm, or embedding+confirm, evaluated pairwise
with full hindsight rather than streaming order) and splits anything that
doesn't hold together. This is the piece that can **undo** an
already-corrupted mega-cluster — ADR-009's existing entity-overlap guard
only ever runs on lonely single-article clusters inside `late_clustering`
and structurally cannot touch a cluster that already has members.

**Standalone reconciliation result, no other change**: running
`reconcile_clusters()` as a pure audit against production's own unchanged
streaming replay (`algorithms/baseline.py::run()`) over the full 494-article
dataset split the worst mega-cluster from 76 members down to 33 and split 58
of the run's predicted clusters total. This is a meaningful result on its
own, independent of items 1/2/4 — see
`data/realworld/VALIDATION_REPORT.md`'s last two rows.

### 4. Entities computed from title AND body, for every article

**Second correction found mid-validation**: several synthetic hard negatives
were written with an **identical title on both sides** by construction (the
only distinguishing information — which country, club, bank, or official —
lives in the body). The dataset's own `_heuristic_entities()`
(`build_dataset.py`) only looks at title tokens and is only attached to a
cluster's eventual representative, so it structurally cannot see the
distinguishing signal for either article in these cases, and a title-only
entity signal cannot help even in principle. `redesigned_clustering.py`
instead computes its own heuristic (same style: capitalized-token
extraction, explicitly NOT real NER) over **title + body, for every
article**, not just representatives.

**Third correction, found while validating point 4**: extending the
heuristic to raw body text surfaced a Google-News-aggregator artifact the
dataset's title cleaning never had to handle (it only touched titles) —
article bodies from `*_via_googlenews` sources carry a long redirect token
and repeated site-chrome words ("Pravda", "Správy", "Svet" section
breadcrumbs) shared by nearly every article from that outlet regardless of
topic. Left unfiltered, this reproduced the exact mega-cluster failure mode
being fixed, just moved from the embedding signal onto the entity signal (a
24-article, multiple-unrelated-topics Slovak-news cluster appeared in an
early validation run, entirely due to shared breadcrumb words satisfying the
entity-overlap confirm). Filtered by excluding implausibly long tokens and a
short explicit site-chrome stoplist, the same way the dataset's own
`_clean_title` already filters titles.

## Ingestion-sequencing requirement (explicit, load-bearing)

Item 4 above is the crux of what production needs to change, and it is
**not** a free validation win this playground gets that production doesn't:
the playground can compute entities per-article, on demand, from a static
dataset with title+body already sitting in memory. Production cannot, today
— per `api/clusters/service.py`'s own docstring, Step 3 (NER) is "skipped
when `entities` is None (EPIC-4 not yet available)," and neither call site
of `find_cluster_for` (`api/ingestion/pipeline.py:42`,
`api/editorial/service.py:716`) ever passes it.

For this design to work in production as validated here, production needs:

1. **Entity/NER classification (EPIC-4) must run BEFORE or DURING
   `find_cluster_for`, not only after the fact on a cluster's eventual
   representative.** Today the only place `entities_json` gets populated at
   all is presumably post-hoc classification of a representative; per-article
   classification for every INCOMING article, ahead of the clustering
   decision, is new work, not a config flip.
2. **Entities need to be computed over the full article body, not only the
   title.** `NerChecker.find_cluster_by_entities` and
   `entities_confirm_same_story` both already accept a flattened entity set
   agnostic to source — the gap is upstream, in what gets extracted and when,
   not in the comparison functions themselves.
3. **`find_cluster_for` needs a cluster-level aggregate to compare against
   (embedding centroid, lemma/entity union), not the single best-matching
   active cluster returned by each Checker's SQL query.** This likely means
   the `clusters` table needs new denormalized aggregate columns (a
   centroid vector, an entity-union array) maintained incrementally as
   members join, or a query-time aggregation over `articles` filtered by
   `cluster_id` — a genuine schema/query change, not a pure Python change.
4. **A reconciliation pass needs to run at cluster-membership granularity,
   not only over lonely singleton clusters.** `api/ingestion/late_clustering.py`
   today only reconciles single-article clusters against merge candidates;
   extending it (or adding a new job) to re-evaluate multi-member cluster
   coherence is new scope, and — per the "no message queue, no separate
   worker" constraint — must fit inside the existing single-process
   APScheduler job model (ADR-003), likely as a scoped, rate-limited sweep
   over recently-active clusters rather than a full-dataset pass every run.

None of this is implemented or applied anywhere in `TickerAutomation`. See
`docs/proposed-prod-patch.diff` in this playground for a draft sketch of
what an approved version might touch — draft only, not applied, and
incomplete without points 1–4 above being scoped as real stories first.

## Validation

See `data/realworld/VALIDATION_REPORT.md` for the full methodology (group-based
train/held-out split so no story-group or hard-negative pair straddles the
split; parameters swept on TRAIN only; held-out touched exactly once) and
numbers. Headline, held-out split (152 articles, 23 real same-cluster pairs,
10 hard-negative pairs):

| | max cluster size | real-pair P | real-pair R | real-pair F1 | hard-neg pairs wrongly merged |
|---|---|---|---|---|---|
| production cascade (baseline, unchanged) | 25 | 0.013 | 0.304 | 0.024 | 6/10 (60.0%) |
| redesigned_clustering | 4 | 0.545 | 0.261 | 0.353 | 1/10 (10.0%) |

Recall drops modestly (0.304 → 0.261) — the conjunctive confirm is
deliberately conservative and does decline a few real merges the bare
embedding threshold caught by luck. Precision improves by roughly 40x and
F1 by roughly 15x, and the worst-case cluster size (the actual mega-cluster
failure mode) drops from 25 to 4 members on held-out, and from 76 to 33 in
the standalone reconciliation-only audit against production's own full-run
assignments.

**Known remaining weakness, reported honestly, not smoothed over**: some of
the redesign's remaining real-pair false positives are near-duplicate-but-
not-quite articles about the same broad event with genuinely overlapping
entities and lemmas (e.g. several distinct World-Cup-final recap angles from
different outlets) — the dataset's own ground truth deliberately excluded
"same topic, different fact" candidates rather than guess at them, so this
redesign currently sits on the permissive side of that exact boundary in a
few cases. This is a graded precision/recall tradeoff at the edge of what
"same story" means, not a repeat of the mega-cluster architecture bug.

## Consequences

**Positive:**

- Directly fixes the demonstrated mega-cluster architecture bug (centroid
  comparison bounds drift; conjunctive confirm removes two concrete
  false-positive sources found empirically, not hypothetically).
- `reconcile()` is independently valuable and can be run as an audit/repair
  tool against production's *existing* clustering without any other change,
  demonstrated on production's own unchanged output in this validation.
- Forces explicit acknowledgment of the EPIC-4 sequencing gap rather than
  quietly working around it — the ADR names exactly what's missing.

**Negative / open questions for Natan:**

- Real-pair recall is lower than the bare-threshold baseline's recall. The
  baseline's recall number is not trustworthy on its own (it comes bundled
  with a 60-93% hard-negative false-merge rate and a 25-76-member
  mega-cluster), but this tradeoff should be a conscious editorial-workflow
  decision (a missed merge is an editor manually merging two ticker items;
  a false merge is a wrong ticker item going out), not just an F1 number.
- Items 1–4 in "ingestion-sequencing requirement" are real, unscoped
  production work (schema changes to `clusters`, new EPIC-4 wiring ahead of
  clustering, a new/extended reconciliation job) — this ADR does not size
  that work, only names it.
- The heuristic capitalized-token entity proxy used for validation is
  explicitly not real NER (documented in `build_dataset.py` and inherited
  here) — real EPIC-4 classifier quality could move these numbers in either
  direction; they should be re-validated once real NER output exists.
- No entity aggregate today exists at the `clusters` table level in
  production — needs a migration + write path if item 3 above is approved
  (module rule: schema changes need a data-migration plan in the PR).

## Alternatives considered

- **Just retune the embedding threshold** — rejected; empirically shown not
  to work (`tune_gray_zone_real.py`, no zero-new-false-positive config
  found). This is the whole reason this ADR exists instead of a one-line
  config change.
- **Weighted blend of embedding + lemma/entity signals** — rejected; already
  falsified on real data in `algorithms/my_clustering.py`'s prior
  experiment (collapses to a handful of mega-clusters because the embedding
  term alone clears a low blended threshold).
- **Only fix Step 4, leave Step 2 (shingle) unconditional** — this was the
  original plan; rejected after the hard-negative shingle-score finding
  above (see item 2's "correction" note) showed Step 2 is itself a
  concrete false-positive source on adversarial boilerplate.
- **Skip the reconciliation pass, rely only on a stricter streaming
  decision** — rejected: order-dependence means the FIRST wrong merge, if it
  ever happens, is permanent under a streaming-only design; a periodic
  reconciliation pass is the only mechanism that can undo one after the
  fact, and it demonstrably helps even against production's own unchanged
  output (76 → 33 max cluster size).
