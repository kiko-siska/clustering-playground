# Validation report: redesigned clustering vs. production baseline

Dataset: `data/realworld/labeled_dataset.json` (494 articles). Split: group-based (whole story-groups and whole hard-negative pairs assigned to one side only), train_frac=0.7, seed=42.

- train: 342 articles, 55 real same-cluster pairs
- held-out: 152 articles, 23 real same-cluster pairs

Selection procedure: `redesigned_clustering`'s three parameters (embedding_floor, lemma_floor, temporal_sigma_hours) were swept over 24 combinations on the TRAIN split only (embedding_floor in {0.80, 0.85, 0.88}, lemma_floor in {0.15, 0.25, 0.35, 0.50}, temporal_sigma_hours in {12, 24}), preferring configs with zero new false positives on the synthetic hard-negative pairs, then maximizing real-pair F1. The held-out split was evaluated exactly once, with the winning config, after selection was complete.

Selected config: `embedding_floor=0.85`, `lemma_floor=0.15`, `temporal_sigma_hours=12.0` (shingle_threshold, active_window_hours unchanged from production: 0.55, 72h).

## Results

| Run | # predicted clusters | max cluster size | real-pair P | real-pair R | real-pair F1 | hard-neg pairs wrongly merged |
|---|---|---|---|---|---|---|
| baseline (production cascade) — TRAIN | 84 | 68 | 0.007 | 0.473 | 0.015 | 13/14 (92.9%) |
| baseline (production cascade) — HELD-OUT | 55 | 25 | 0.013 | 0.304 | 0.024 | 6/10 (60.0%) |
| redesigned_clustering — TRAIN | 309 | 12 | 0.131 | 0.236 | 0.169 | 2/14 (14.3%) |
| redesigned_clustering — HELD-OUT | 143 | 4 | 0.545 | 0.261 | 0.353 | 1/10 (10.0%) |
| redesigned_clustering, reconcile=False — HELD-OUT | 143 | 4 | 0.545 | 0.261 | 0.353 | 1/10 (10.0%) |
| production baseline — FULL DATASET (unchanged) | 107 | 76 | 0.005 | 0.346 | 0.009 | 22/24 (91.7%) |
| production baseline + reconcile() audit — FULL DATASET | 406 | 33 | 0.022 | 0.179 | 0.039 | 3/24 (12.5%) |

The last two rows isolate the `reconcile()` mechanism alone: applying it as a pure post-hoc AUDIT of production's OWN unchanged streaming assignments (no other redesign change) shrinks the worst mega-cluster from 76 members to 33 by splitting 58 corrupted predicted clusters into their confirm-graph connected components -- demonstrating the reconciliation idea's value independent of the centroid/conjunctive-confirm streaming changes.

Ground truth caveat carried over from `data/realworld/README.md`: "same topic but different fact" pairs were deliberately excluded from the hand-verified real story-groups rather than guessed, so some of the redesign's remaining real-pair false positives below are near-duplicate-but-not-quite articles about the same broad event (e.g. multiple distinct World Cup final recap angles sharing embeddings/entities/lemmas) rather than random unrelated stories -- see the full grid dump for detail.

## Full train-split grid (all configs swept)

| embedding_floor | lemma_floor | sigma_hours | train real F1 | train hard-neg FP |
|---|---|---|---|---|
| 0.85 | 0.15 | 12.0 | 0.169 | 2 |
| 0.85 | 0.25 | 12.0 | 0.169 | 2 |
| 0.85 | 0.35 | 12.0 | 0.169 | 2 |
| 0.85 | 0.5 | 12.0 | 0.169 | 2 |
| 0.88 | 0.15 | 12.0 | 0.165 | 2 |
| 0.88 | 0.25 | 12.0 | 0.165 | 2 |
| 0.88 | 0.35 | 12.0 | 0.165 | 2 |
| 0.88 | 0.5 | 12.0 | 0.165 | 2 |
| 0.8 | 0.15 | 24.0 | 0.128 | 2 |
| 0.8 | 0.25 | 24.0 | 0.128 | 2 |
| 0.8 | 0.35 | 24.0 | 0.128 | 2 |
| 0.8 | 0.5 | 24.0 | 0.128 | 2 |
| 0.85 | 0.15 | 24.0 | 0.128 | 2 |
| 0.85 | 0.25 | 24.0 | 0.128 | 2 |
| 0.85 | 0.35 | 24.0 | 0.128 | 2 |
| 0.85 | 0.5 | 24.0 | 0.128 | 2 |
| 0.8 | 0.15 | 12.0 | 0.124 | 2 |
| 0.8 | 0.25 | 12.0 | 0.124 | 2 |
| 0.8 | 0.35 | 12.0 | 0.124 | 2 |
| 0.8 | 0.5 | 12.0 | 0.124 | 2 |
| 0.88 | 0.15 | 24.0 | 0.116 | 2 |
| 0.88 | 0.25 | 24.0 | 0.116 | 2 |
| 0.88 | 0.35 | 24.0 | 0.116 | 2 |
| 0.88 | 0.5 | 24.0 | 0.116 | 2 |

## Round 3 (ADR-012, TickerAutomation production implementation): honest "as-shipped" numbers

The rounds above measured `redesigned_clustering` with entities computed FREE for
every article via this playground's own `_heuristic_entities()` proxy (title+body
capitalized-token heuristic) whenever no override was supplied. That is NOT what
the real TickerAutomation deployment does by default: production has no
per-article ingestion-time classification call (it would multiply LLM calls by
articles-per-cluster, not just clusters -- a real cost change requiring sign-off,
see `settings.epic4_entities_at_ingestion_enabled`). The shipped default only
ever has entities for a cluster AFTER its representative has been classified
(async, whichever article happens to arrive later benefits; zero incremental
cost) -- exactly what this dataset's own `own_entities_by_article` (representative
articles only) already represents.

Added `production_fidelity_mode` to `run()`/`reconcile_clusters()`: when True,
articles with no entry in `entities_by_article_id` get NO entities (matching
production's real availability) instead of the free heuristic fallback every
prior round in this file silently relied on.

Same held-out split as every round above (train_frac=0.7, seed=42, 55 real
same-cluster pairs / 10 hard-negative pairs in the held-out half). All rows use
`embedding_floor=0.85`, `temporal_sigma_hours=12.0` (validated in Round 1);
`lemma_floor=0.20` is the ADR-011-calibrated, already-reviewed value TickerAutomation
actually ships (not the 0.15 Round 1's train-only grid search preferred under
the free-heuristic-entities regime -- that grid search is not valid evidence for
this different entity-availability regime, and this round does not re-run a
train-only sweep for it, to avoid selecting on the held-out split).

| # | Config | clusters | max size | real P | real R | real F1 | hard-neg FP |
|---|---|---|---|---|---|---|---|
| 1 | BEFORE — production baseline, unchanged (bare cosine>=0.85, no lemma/entity gate) | 55 | 25 | 0.013 | 0.304 | 0.024 | 6/10 (60%) |
| 2 | PLAYGROUND PROTOTYPE — OR-gate + free per-article heuristic entities (Round 1, as validated pre-ADR-012) | 143 | 4 | 0.545 | 0.261 | 0.353 | 1/10 (10%) |
| 3 | **NOW — shipped default**: OR-gate, production-fidelity entities (representative-only, zero added cost) | 137 | 4 | 0.583 | 0.304 | 0.400 | 7/10 (70%) |
| 3b | NOW + AND-gate opt-in ONLY (`dedup_require_entity_and_lemma=True`), entities still representative-only | 151 | 2 | 0.000 | 0.000 | 0.000 | 0/10 (0%) |
| 4 | NOW + BOTH opt-ins together (AND-gate + per-article NER — approximated here via the free heuristic proxy standing in for real classification) | 149 | 2 | 1.000 | 0.087 | 0.160 | 1/10 (10%) |

**Headline finding**: row 3 (what TickerAutomation actually ships by default)
has BETTER real-pair F1 than row 2 (0.400 vs 0.353) but WORSE hard-negative
resistance (70% vs 10%) — because row 2's apparent hard-negative robustness came
from free per-article entities no real deployment has at zero cost. The
entity signal is exactly what distinguishes the synthetic hard negatives
(deliberately near-identical boilerplate templates, defeating lemma/shingle
alone); without it available for most incoming articles, those hard negatives
slip through on lemma overlap just like the pre-ADR-012 lemma-only gate did.

Row 3b confirms the caution already written into `settings.dedup_require_entity_and_lemma`'s
docstring empirically: enabling the AND-gate WITHOUT also enabling per-article
entity classification starves Step 4 almost completely (0 real merges, 0 false
merges — the embedding step effectively stops confirming anything). Row 4 shows
the AND-gate DOES deliver the tightest, highest-precision result (max size 2,
P=1.000) once real per-article entities are available, but at a real, paid LLM
cost per article — Natan's explicit sign-off required before enabling either
flag in production (see ADR-012).
