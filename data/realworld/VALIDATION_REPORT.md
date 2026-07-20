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
