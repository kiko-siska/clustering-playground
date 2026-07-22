# Clustering Playground

A standalone sandbox for experimenting with article clustering/deduplication
logic against real (or synthetic) data, with a GUI to visually judge quality,
before touching production code in `TickerAutomation`'s `api/clusters/` and
`api/ingestion/deduplication/`.

This folder is **isolated from the main app** — its own `requirements.txt`,
its own venv, no changes to `TickerAutomation`'s `pyproject.toml`. Nothing
here is imported by the app; it only reads from Postgres (read-only) to get
sample data.

## Status: the redesign in this repo has shipped

`main` previously described production's *old* 4-stage cascade, before this
repo's own experiment (`experiment/clustering-redesign-sonnet5`, see
`docs/ADR-011-DRAFT-clustering-redesign.md`) found and fixed a real
mega-cluster bug in it. That redesign was reviewed, adjusted, and adopted
into production as **ADR-012** (`TickerAutomation/docs/ADRs/ADR-012.md`).
This README now documents what production actually does *today*, post-ADR-012,
plus the experiment that got it there. The experiment branch and its full
validation history are preserved as-is for the record — nothing on it was
squashed or rewritten.

## What production actually does today (post-ADR-012)

`api/clusters/service.py::find_cluster_for()` runs a 4-stage cascade per
incoming article (first match wins):

1. **Exact match** — `content_hash` / `agency_external_id` / `source_url`.
2. **Title shingle Jaccard ≥ 0.55** — 3-word shingles on stopword-stripped,
   lowercased titles — **now gated behind the same conjunctive confirm as
   step 4** (see below), not accepted on its own.
3. **Named-entity overlap ≥ 2**, within a ±2h window.
4. **Embedding cosine similarity ≥ 0.85** via pgvector
   (`intfloat/multilingual-e5-large`, 1024-dim, local, CPU) — compared
   against the cluster's running **centroid**, not a single best-matching
   member, and required to also clear a lemma-overlap **or** entity-overlap
   confirm (`OR`-gate by default; `settings.dedup_require_entity_and_lemma`
   opts into a stricter `AND`-gate — see "Known trade-offs" below).

If nothing matches, a new cluster is created. A periodic reconciliation pass
(`api/ingestion/late_clustering.py`) can also split a cluster whose members
no longer hold together under this stricter pairwise confirm, evaluated with
full hindsight rather than streaming order — not just merge lonely
single-article clusters, which is all it did before ADR-012.

**Why this changed**: the old cascade's step 4 compared an incoming article
against whichever single active-cluster member its SQL query happened to
return, with no coherence bound on the cluster as a whole. Once one lucky
high-cosine article joined a cluster, it pulled in others by proximity to
*it*, not to the story — a real mega-cluster (25-76 unrelated articles) was
found this way on hand-labeled real data, see
`docs/ADR-011-DRAFT-clustering-redesign.md` for the full root-cause writeup
and citations. Comparing to a centroid plus requiring a second, independent
confirm signal (lemma or entity overlap, not embedding score alone) bounds
that drift.

See `TickerAutomation/docs/ADRs/ADR-012.md` for the shipped decision and
`TickerAutomation/docs/ADRs/ADR-009.md` for *why* the original thresholds
were picked (embedding similarity alone isn't reliable for this corpus —
confirmed-different stories score as high as 0.87). Read both before
changing any threshold.

### Known trade-offs (read before touching `dedup_require_entity_and_lemma`)

Production computes entities only for a cluster's already-classified
representative (zero incremental LLM cost) — not per incoming article. That
means the entity signal is essentially never available for the newly-arriving
side of a real duplicate pair. Consequences, validated on the held-out
real-world split (`data/realworld/VALIDATION_REPORT.md`, "Round 3"):

| Config | max cluster size | real-pair F1 | hard-neg false-merges |
|---|---|---|---|
| shipped default (`OR`-gate, representative-only entities) | 4 | 0.400 | 7/10 (70%) |
| `AND`-gate opt-in, entities still representative-only | 2 | 0.000 | 0/10 (0%) |
| `AND`-gate **+** per-article entity classification (paid) | 2 | 0.160 | 1/10 (10%) |

Turning on the `AND`-gate *without* also paying for per-article entity
classification starves step 4 almost completely — it stops confirming real
merges too, not just false ones. The `AND`-gate only pays off once real
per-article NER exists, at a real, ongoing LLM cost per incoming article.
**Don't flip `dedup_require_entity_and_lemma` without Natan's explicit
sign-off** — this is exactly the trade-off ADR-012 flags as an open,
non-free decision, not a knob to tune casually.

`docs/ADR-011-DRAFT-clustering-redesign.md`'s "Future work" section (mirrored
in the shipped `ADR-012.md`) also sketches a possible LLM tie-breaker for
borderline pairs sitting between the two confirm signals — not built, tracked
as `TKR-221`.

## The code in this playground is a verbatim copy, not a reimplementation

`algorithms/production/` mirrors the actual decision logic — same function
names, same constants, same bodies as the files in
`api/ingestion/deduplication/` — copied character-for-character, not
paraphrased:

| Playground file | Verbatim from | What's identical |
|---|---|---|
| `algorithms/production/shingle.py` | `api/ingestion/deduplication/shingle.py` | `_normalize_title`, `compute_shingles`, `jaccard`, `_SHINGLE_SIZE`, `_DEFAULT_THRESHOLD` |
| `algorithms/production/ner.py` | `api/ingestion/deduplication/ner.py` | `_flatten_entities`, `entities_confirm_same_story`, `_MIN_ENTITY_OVERLAP`, `_TIME_WINDOW`, plus `candidate_matches_entities` |
| `algorithms/production/embedding.py` | `api/ingestion/deduplication/embedding.py` | `_SIMILARITY_THRESHOLD`; `cosine_similarity()` stands in for production's raw pgvector query |
| `algorithms/production/cascade.py` | `api/clusters/service.py::find_cluster_for` | Same 4-step order, same short-circuit behavior, offline/DB-free |

If you tune a threshold in one of these files and it works better, paste that
exact block over the matching block in the production file — same name, same
shape, no translation needed. `algorithms/redesigned_clustering.py` is where
the ADR-011/012 redesign itself lives (centroid comparison, conjunctive
confirm, temporal gating, `reconcile()`) — read its module docstring for the
full mechanism before extending it further.

## Setup

```bash
cd clustering-playground
python3 -m venv .venv
source .venv/bin/activate        # or `uv venv && source .venv/bin/activate`
pip install -r requirements.txt  # or `uv pip install -r requirements.txt`
```

## Get test data

### Real-world hand-labeled dataset (what the redesign was validated against)

`data/realworld/` holds the dataset the ADR-011/012 redesign was actually
validated on: 494 real RSS articles across 8 Slovak/Czech/international
agencies, 35 hand-verified duplicate story-groups (78 real cross-agency
pairs), plus 24 deliberately adversarial synthetic hard-negative pairs (shared
boilerplate phrasing, different real events). See `data/realworld/README.md`
for full provenance and `data/realworld/VALIDATION_REPORT.md` for the numbers.
This is the dataset to use for anything threshold- or algorithm-related — the
dev-DB export below has **zero genuine cross-agency duplicates**
(`unique_agency_count == 1` on every cluster) and cannot exercise real recall
at all.

### Synthetic or dev-DB data (for kicking the tyres on the GUI)

Both generators default to **pure articles — no embeddings**: id, title, body
text, timestamps, language, agency/source identifiers, and the ground-truth
`cluster_id`. Enough to test steps 1-3 (exact match, shingle, NER) end to end.

**Option A — synthetic (no DB needed, works immediately):**

```bash
python generate_sample_data.py --no-embeddings   # data/articles.json — default, pure articles
python generate_sample_data.py                   # data/articles_with_embeddings.json — with synthetic embeddings
```

The with-embeddings variant uses synthetic vectors tuned to behave roughly
like the real model (near-duplicates ~0.85-0.99 cosine, unrelated ~0.0-0.4) —
good for the GUI/embedding-step interface, but **not** a substitute for real
data when validating a threshold or algorithm change.

**Option B — real articles from the dev DB:**

```bash
# from the TickerAutomation repo root, if not already running:
make up            # or: docker compose up -d postgres

cd clustering-playground
python export_data.py --limit 500 --no-embeddings   # data/real_articles.json — default, pure articles
python export_data.py --limit 500                   # data/real_articles_with_embeddings.json — with real embeddings
```

Dumps the N most recent articles (read-only `SELECT`s, never writes) plus
their clusters into `data/`, using the same `POSTGRES_*` env vars as the main
app (reads the repo-root `.env`).

**Real article data may contain unpublished newsroom content — `data/*.json`
is gitignored, never commit it.**

## Run the GUI

```bash
streamlit run app.py
```

- Pick a dataset from `data/`. If it has no embeddings, the sidebar says so
  and step 4 is skipped automatically.
- Choose `baseline` (the production replay, with sliders for each threshold),
  `redesigned_clustering` (the shipped ADR-012 redesign, with its own
  parameters), or `my_clustering` (your own algorithm — see below).
- By default, **"Compare against production cluster_id" is off** — production
  clustering has known history of errors (ADR-009, ADR-011) and shouldn't be
  treated as ground truth on its own. With it off, the page is just: cluster
  count → **the cluster browser** → size histogram → PCA scatter → pairwise
  inspector.
- **Pairwise inspector** — pick any two articles and it runs the actual
  cascade decision (`decide_pair`, same steps/order/thresholds) for that one
  pair, showing the verdict (MERGE at step X, or no match) plus raw scores.

## Write your own clustering

Edit `algorithms/my_clustering.py` (a working agglomerative-clustering example
is pre-filled so the playground runs end-to-end immediately) or start from
`algorithms/redesigned_clustering.py` if you're iterating on the shipped
approach rather than starting over. Keep the signature:

```python
def run(articles: list[dict], **params) -> ClusteringResult:
    ...
```

`articles` is the list loaded from `data/articles.json` (see
`export_data.py`/`generate_sample_data.py` for the exact schema). Don't read
`cluster_id` inside your algorithm — that's the production *answer*, only
used afterwards by `metrics.py` for comparison.

`algorithms/common.py` re-exports the verbatim helpers from
`algorithms/production/` (`normalize_title`, `compute_shingles`, `jaccard`,
`cosine_similarity`, `entities_confirm_same_story`, `decide_pair`) in case you
want to reuse production's exact primitives rather than starting from
scratch.

Command-line evaluation (no GUI):

```bash
python evaluate.py --algo my_clustering
python evaluate.py --algo my_clustering --show-mismatches

# test one specific pair without running the whole dataset:
python evaluate.py --pair <article-id-a> <article-id-b>
python evaluate.py --pair <article-id-a> <article-id-b> --data data/real_articles.json
```

Validate a change against the real-world held-out split the same way the
redesign itself was validated (train-only parameter search, held-out touched
once):

```bash
python validate_redesign.py
```

## Plugging a validated change back into the codebase

This playground is for exploration — nothing here is wired into the app.
Once you have a change you're confident about, **stop and read this before
touching production code**:

0. **Know what's actually paste-able.** The threshold constants and pure
   functions in `algorithms/production/shingle.py`, `ner.py`, and
   `embedding.py` are byte-identical to production and paste back directly,
   same name, same body. `decide_pair`, `candidate_matches_entities`, and
   `run_stream` in `cascade.py` are NOT — they're offline, DB-free reshapes
   of `find_cluster_for` and the async Checker classes. A threshold tweak is
   a copy-paste. A change to the cascade's shape has to be hand-translated
   back into async/SQLAlchemy code.

1. **Talk to Natan first.** Per the root `AGENTS.md`, any deviation from
   existing behavior in `ingestion/deduplication/*` needs sign-off — this
   module has a 90%-coverage target and its thresholds are the subject of two
   specific incident writeups (ADR-009, ADR-011/012). A change here isn't a
   normal bugfix; it can silently change which stories get merged in the live
   editorial queue.

2. **If it's a threshold tweak**: the constant lives at the top of the
   matching file in `algorithms/production/` — copy the new value into the
   identically-named constant in `api/ingestion/deduplication/*.py`. Justify
   the new number with a false-positive/false-negative scan over
   `data/realworld/labeled_dataset.json` (`validate_redesign.py`,
   `evaluate.py --show-mismatches`), the way ADR-009 and ADR-011/012 both did
   — not just the synthetic/dev-DB data, which can't exercise real
   cross-agency recall.

3. **If it's a new stage or a different algorithm shape**: this is an
   architecture-level change. It affects `docs/ARCHITECTURE.md` /
   `docs/ADRs/` and needs a new or amended ADR per repo convention.

4. **Keep production code's shape**: async, `AsyncSession`, raw SQL only for
   the pgvector `<=>` operator, and — per the ADR-009 postmortem's own lesson
   — if your change creates/splits/merges clusters, make sure
   `entities_json` propagates correctly; a past cleanup script forgot this
   and reopened the exact gap ADR-009 was written to close. Also watch for
   truthiness-vs-identity bugs on entity results (`if not entities` treats a
   genuinely-classified-but-empty result the same as "unknown, don't
   reject") — this exact bug was independently found and fixed in both this
   playground and production during the ADR-012 work.

5. **Tests**: update/add cases in `api/tests/ingestion/deduplication/` and
   `api/tests/clusters/test_cluster_service.py`. Run the `@pytest.mark.live`
   integration tests in `api/tests/integration/test_tkr_4_7_4_8_3_10.py`
   (`RUN_LIVE_TESTS=1`) if you touched embedding behavior.

6. **Branch/PR as normal**: `feature/tkr-X.Y-short-name` off `main`, small
   commits, PR references the story ID, per the root `AGENTS.md`/`CLAUDE.md`
   workflow. This playground and its `data/*.json` never get committed to the
   main app — they're a local tool.

## Files

| File | Purpose |
|---|---|
| `export_data.py` | Dump real articles+clusters (and optionally embeddings) from Postgres (read-only) |
| `generate_sample_data.py` | Generate synthetic data, no DB required |
| `data/realworld/` | Hand-labeled real-world dedup dataset (494 articles, 35 story-groups, 24 hard-negatives) — see its own `README.md` |
| `algorithms/production/shingle.py` | Verbatim copy of `api/ingestion/deduplication/shingle.py`'s pure functions |
| `algorithms/production/ner.py` | Verbatim copy of `api/ingestion/deduplication/ner.py`'s pure functions + the real ingestion-path entity check |
| `algorithms/production/embedding.py` | `_SIMILARITY_THRESHOLD` + the pure-Python cosine equivalent of production's pgvector query |
| `algorithms/production/cascade.py` | `decide_pair()` (single-pair verdict) and `run_stream()` (whole-dataset replay), mirroring `find_cluster_for` |
| `algorithms/common.py` | Re-exports from `production/` for convenience + shared `ClusteringResult` type |
| `algorithms/baseline.py` | Thin `run()` wrapper around `production.cascade.run_stream` |
| `algorithms/redesigned_clustering.py` | The shipped ADR-011/012 redesign: centroid comparison, conjunctive confirm, temporal gating, `reconcile()` |
| `algorithms/my_clustering.py` | **Edit this** — your own experiment |
| `validate_redesign.py` | Train/held-out validation harness, `redesigned_clustering` vs. production baseline, on the real-world dataset |
| `diagnose_and_gate_recall.py` | Diagnostic for why the `AND`-gate collapses recall without per-article entity classification |
| `learned_model_comparison.py` | Logistic-regression baseline vs. the hand-tuned confirm rule (rejected — overfits on ~55 positive examples) |
| `tune_gray_zone.py` / `tune_gray_zone_real.py` | Earlier grid-search follow-ups on synthetic / real data respectively, superseded by `validate_redesign.py`'s methodology |
| `metrics.py` | Cluster summary, ARI/V-measure vs. production, pairwise precision/recall/F1, mismatch detection |
| `evaluate.py` | CLI runner — whole dataset (`--algo`) or one pair (`--pair id1 id2`) |
| `app.py` | Streamlit GUI |
| `docs/ADR-011-DRAFT-clustering-redesign.md` | Full redesign writeup: root cause, decision, validation numbers, alternatives considered |
| `docs/proposed-prod-patch.diff` | Draft sketch of a production patch (not applied — see ADR-012 for what actually shipped) |
