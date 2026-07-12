# Clustering Playground

A standalone sandbox for experimenting with article clustering/deduplication
logic against real (or synthetic) data, with a GUI to visually judge quality,
before touching the production code in `api/clusters/` and
`api/ingestion/deduplication/`.

This folder is **isolated from the main `api/` project** — its own
`requirements.txt`, its own venv, no changes to the root `pyproject.toml`.
Nothing here is imported by the app; it only reads from Postgres (read-only)
to get sample data.

## What production actually does today

`api/clusters/service.py::find_cluster_for()` runs a 4-stage cascade per
incoming article (first match wins):

1. **Exact match** — `content_hash` / `agency_external_id` / `source_url`.
2. **Title shingle Jaccard ≥ 0.55** — 3-word shingles on stopword-stripped,
   lowercased titles.
3. **Named-entity overlap ≥ 2**, within a ±2h window — skipped if entities
   aren't classified yet.
4. **Embedding cosine similarity ≥ 0.85** via pgvector, using
   `intfloat/multilingual-e5-large` (1024-dim, local, CPU).

If nothing matches, a new cluster is created.

**Step 3 (NER) is currently dead code in live ingestion.** Neither call site
of `find_cluster_for` (`api/ingestion/pipeline.py:42`,
`api/editorial/service.py:716`) passes an `entities` argument, so it's always
`None` there and Step 3 always no-ops today — `find_cluster_for`'s own
docstring says as much ("Skipped when entities is None (EPIC-4 not yet
available)"). The only place entity-overlap logic runs in the live system
today is `late_clustering`'s reconciliation job, via a *different* function
(`entities_confirm_same_story`, tri-state, used as a guard against
high-embedding-similarity false merges — see ADR-009). **If you're testing
"what can production actually catch without embeddings today," turn NER off**
(`use_ner=False` / the GUI checkbox) — the honest current answer is exact
match + shingle Jaccard only. Leaving NER on tests Step 3's logic in
isolation, which is useful groundwork but not what's live right now.

See `docs/ADRs/ADR-009.md` for
*why* those specific thresholds were picked — short version: embedding
similarity alone is not reliable for this corpus (confirmed-different stories
have scored as high as 0.87), which is why the NER guard exists. Read it
before changing any threshold.

### The code in this playground is a verbatim copy, not a reimplementation

`algorithms/production/` contains the actual decision logic — same function
names, same constants, same bodies as the files in
`api/ingestion/deduplication/` — copied character-for-character, not
paraphrased:

| Playground file | Verbatim from | What's identical |
|---|---|---|
| `algorithms/production/shingle.py` | `api/ingestion/deduplication/shingle.py` | `_normalize_title`, `compute_shingles`, `jaccard`, `_SHINGLE_SIZE`, `_DEFAULT_THRESHOLD` |
| `algorithms/production/ner.py` | `api/ingestion/deduplication/ner.py` | `_flatten_entities`, `entities_confirm_same_story`, `_MIN_ENTITY_OVERLAP`, `_TIME_WINDOW`, plus `candidate_matches_entities` (extracted from `NerChecker.find_cluster_by_entities`'s loop body) |
| `algorithms/production/embedding.py` | `api/ingestion/deduplication/embedding.py` | `_SIMILARITY_THRESHOLD`; the comparison itself has no Python equivalent to copy (production does it in a raw SQL `pgvector` query) — `cosine_similarity()` is the mathematically identical substitute |
| `algorithms/production/cascade.py` | `api/clusters/service.py::find_cluster_for` | Same 4-step order, same short-circuit behavior. The SQL candidate-fetch queries are replaced with plain list filtering; the decision logic per step is unchanged |

**The point:** if you tune a threshold or tweak a comparison in one of these
files and it works better, select that exact block and paste it directly over
the matching block in the production file — same name, same shape, no
translation. `algorithms/baseline.py` and `algorithms/common.py` are just
thin wrappers/re-exports around this package for the CLI/GUI to call.

`algorithms/production/cascade.py` exposes two entry points:

- **`decide_pair(article, candidate, ...)`** — the decision for exactly ONE
  pair: "would production consider these two the same story?" This is what
  the GUI's pairwise inspector and `evaluate.py --pair` use — the direct
  answer to "is this a cluster or not."
- **`run_stream(articles, ...)`** — replays the cascade over a whole dataset
  in ingestion order, maintaining active clusters like `find_cluster_for`
  does across many incoming articles.

One unavoidable approximation, documented in `cascade.py`'s docstring:
production's NER step compares the INCOMING article's freshly-extracted
entities (computed by EPIC-4 classification right before clustering, never
persisted per-article) against the candidate cluster's `entities_json`. This
playground only has cluster-level `entities_json`, so where an article isn't
a cluster representative, Step 3 is skipped for it — exactly like production
skips it when classification hasn't run yet.

## Setup

```bash
cd clustering-playground
python3 -m venv .venv
source .venv/bin/activate        # or `uv venv && source .venv/bin/activate`
pip install -r requirements.txt  # or `uv pip install -r requirements.txt`
```

## Get test data

Both generators default to **pure articles — no embeddings**: id, title,
body text, timestamps, language, agency/source identifiers, and the
ground-truth `cluster_id`. That's enough to test Steps 1-3 (exact match,
shingle, NER) end to end. Pass `--no-embeddings` off (i.e. omit the flag on
`export_data.py`, or don't pass `--no-embeddings` on
`generate_sample_data.py`... see below) once you're ready to test Step 4.

**Option A — synthetic (no DB needed, works immediately):**

```bash
python generate_sample_data.py --no-embeddings   # data/articles.json — default, pure articles
python generate_sample_data.py                   # data/articles_with_embeddings.json — with synthetic embeddings
```

Writes a handful of fabricated Slovak "story groups" (paraphrased duplicates
across fake agencies) plus unrelated singletons. The with-embeddings variant
uses synthetic vectors tuned to behave roughly like the real model
(near-duplicates ~0.85–0.99 cosine, unrelated ~0.0–0.4) — good for kicking
the tyres on the GUI/embedding-step interface, but **not** a substitute for
real data when actually validating a threshold or algorithm change — the
real e5 model's similarity distribution is what ADR-009 is about, and
synthetic data can't reproduce that.

**Option B — real articles from the dev DB:**

```bash
# from repo root, if not already running:
make up            # or: docker compose up -d postgres

cd clustering-playground
python export_data.py --limit 500 --no-embeddings   # data/real_articles.json — default, pure articles
python export_data.py --limit 500                   # data/real_articles_with_embeddings.json — with real embeddings
```

Dumps the N most recent articles (read-only `SELECT`s, never writes) plus
their clusters into `data/`, using the same `POSTGRES_*` env vars as the main
app (reads the repo-root `.env`). `--no-embeddings` skips fetching the
`embedding` column entirely — smaller file, faster export, and forces you to
evaluate what Steps 1-3 can do on their own.

**Real article data may contain unpublished newsroom content — `data/*.json`
is gitignored, never commit it.**

## Run the GUI

```bash
streamlit run app.py
```

- Pick a dataset from `data/`. If it has no embeddings, the sidebar says so
  and Step 4 is skipped automatically.
- Choose `baseline` (the production replay, with sliders for each threshold)
  or `my_clustering` (your own algorithm — see below).
- By default, **"Compare against production cluster_id" is off** — production
  clustering has known errors (ADR-009) and shouldn't be treated as a
  reference. With it off, the page is just: cluster count → **the cluster
  browser (what got grouped together, by title)** → size histogram → PCA
  scatter → pairwise inspector. Adjust thresholds in the sidebar and hit
  **Run clustering** again to see groupings change live.
- Turn "Compare against production cluster_id" on if you specifically want
  the disagreement-flagging and agreement metrics (ARI/V-measure whole-
  partition agreement, pair precision/recall/F1 on the merge/no-merge
  decision) — useful as a sanity check or for calibrating against *some*
  labels, just don't treat a low score as proof your algorithm is wrong, or
  a high score as proof it's right.
- **Pairwise inspector** — pick any two articles and it runs the actual
  cascade decision (`decide_pair`, same steps/order/thresholds as the
  sidebar) for that one pair, showing the verdict (MERGE at step X, or no
  match) plus the raw scores. This is the fastest way to test "should these
  two be a cluster" for a specific pair you're curious about, independent of
  whether production agrees.

## Write your own clustering

Edit `algorithms/my_clustering.py`. It's pre-filled with a working example
(agglomerative clustering on embedding cosine distance) so the playground
runs end-to-end immediately — replace the body of `run()` with your idea.
Keep the signature:

```python
def run(articles: list[dict], **params) -> ClusteringResult:
    ...
```

`articles` is the list loaded from `data/articles.json` (see
`export_data.py`/`generate_sample_data.py` for the exact schema — id,
original_title, original_body, language, ingested_ts, embedding, entities via
the sibling `clusters` list, etc). Don't read `cluster_id` inside your
algorithm — that's the production *answer*, only used afterwards by
`metrics.py` for comparison.

`algorithms/common.py` re-exports the verbatim helpers from
`algorithms/production/` (`normalize_title`, `compute_shingles`, `jaccard`,
`cosine_similarity`, `entities_confirm_same_story`, `decide_pair`) in case you
want to reuse or extend production's exact primitives rather than starting
from scratch.

Command-line evaluation (no GUI):

```bash
python evaluate.py --algo my_clustering
python evaluate.py --algo my_clustering --show-mismatches

# test one specific pair without running the whole dataset:
python evaluate.py --pair <article-id-a> <article-id-b>
python evaluate.py --pair <article-id-a> <article-id-b> --data data/real_articles.json
```

## Plugging a validated change back into the codebase

This playground is for exploration — nothing here is wired into the app.
Once you have a change you're confident about, **stop and read this before
touching production code**:

0. **Know what's actually paste-able.** The threshold constants and pure
   functions in `algorithms/production/shingle.py`, `ner.py`, and
   `embedding.py` are byte-identical to production (verified — see their
   docstrings) and paste back directly, same name, same body. `decide_pair`,
   `candidate_matches_entities`, and `run_stream` in `cascade.py` are NOT —
   they're a reshaping of `find_cluster_for` and the async Checker classes
   into offline, DB-free form. A threshold tweak is a copy-paste. A change to
   the cascade's shape (step order, a new step, how candidates are selected)
   has to be hand-translated back into async/SQLAlchemy code.

1. **Talk to Natan first.** Per `CLAUDE.md`, any deviation from existing
   behavior in `ingestion/deduplication/*` needs sign-off — this module has a
   90%-coverage target and its thresholds are the subject of a specific
   incident writeup (ADR-009). A change here isn't a normal bugfix; it can
   silently change which stories get merged in the live editorial queue.

2. **If it's a threshold tweak** (e.g. shingle 0.55, embedding 0.85, NER
   overlap 2): the constant lives at the top of the matching file in
   `algorithms/production/` (`shingle.py::_DEFAULT_THRESHOLD`,
   `ner.py::_MIN_ENTITY_OVERLAP`, `embedding.py::_SIMILARITY_THRESHOLD`) —
   copy the new value into the identically-named constant in
   `api/ingestion/deduplication/{shingle,ner,embedding}.py`. Justify the new
   number the way ADR-009 does — with a false-positive/false-negative scan
   over a real corpus sample (`evaluate.py --show-mismatches`, or
   `--pair`/the GUI pairwise inspector for individual cases, against real
   exported data is a start, but ADR-009's scale was hundreds/thousands of
   cross-cluster pairs — this playground's 500-article export is a
   spot-check, not that scan).

3. **If it's a new stage or a different algorithm shape** (e.g. replacing
   Jaccard shingles, changing the cascade order, adding a 5th step): this is
   an architecture-level change. It affects `docs/ARCHITECTURE.md` /
   `docs/ADRs/` and needs a new or amended ADR per repo convention — don't
   just merge new logic into `find_cluster_for()` without one.

4. **Keep the production code's shape**: async, `AsyncSession`, raw SQL only
   for the pgvector `<=>` operator (no ORM abstraction exists for it — see
   the comment in `embedding.py`), and — per the ADR-009 postmortem's own
   lesson — if your change creates/splits/merges clusters, make sure
   `entities_json` is propagated correctly; a past cleanup script forgot this
   and reopened the exact gap ADR-009 was written to close.

5. **Tests**: update/add cases in `api/tests/ingestion/deduplication/` and
   `api/tests/clusters/test_cluster_service.py` (which explicitly tests the
   cascade's short-circuit ordering). Run the `@pytest.mark.live` integration
   tests in `api/tests/integration/test_tkr_4_7_4_8_3_10.py`
   (`RUN_LIVE_TESTS=1`) if you touched embedding behavior — they assert real
   model output shape/norm and same-story vs. different-topic cosine ranges.

6. **Branch/PR as normal**: `feature/tkr-X.Y-short-name` off `main`, small
   commits, PR references the story ID and lists acceptance criteria met, per
   the root `AGENTS.md`/`CLAUDE.md` workflow. This playground and its
   `data/*.json` never get committed to the main app — they're a local tool.

## Files

| File | Purpose |
|---|---|
| `export_data.py` | Dump real articles+clusters (and optionally embeddings) from Postgres (read-only) |
| `generate_sample_data.py` | Generate synthetic data, no DB required |
| `algorithms/production/shingle.py` | Verbatim copy of `api/ingestion/deduplication/shingle.py`'s pure functions |
| `algorithms/production/ner.py` | Verbatim copy of `api/ingestion/deduplication/ner.py`'s pure functions + the real ingestion-path entity check |
| `algorithms/production/embedding.py` | `_SIMILARITY_THRESHOLD` + the pure-Python cosine equivalent of production's pgvector query |
| `algorithms/production/cascade.py` | `decide_pair()` (single-pair verdict) and `run_stream()` (whole-dataset replay), mirroring `find_cluster_for` |
| `algorithms/common.py` | Re-exports from `production/` for convenience + shared `ClusteringResult` type |
| `algorithms/baseline.py` | Thin `run()` wrapper around `production.cascade.run_stream` |
| `algorithms/my_clustering.py` | **Edit this** — your experiment |
| `metrics.py` | Cluster summary, ARI/V-measure vs. production, **pairwise precision/recall/F1**, mismatch detection |
| `evaluate.py` | CLI runner — whole dataset (`--algo`) or one pair (`--pair id1 id2`) |
| `app.py` | Streamlit GUI |
