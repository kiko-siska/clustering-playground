#!/usr/bin/env python3
"""Clustering playground GUI.

Run with:
    streamlit run app.py

Load exported (or synthetic) article data, run either the production-cascade
replay or your own algorithm/my_clustering.py, and visually inspect how well
it clusters — cluster sizes, a 2D embedding projection colored by cluster,
per-cluster member tables (with production mismatches flagged), and a
pairwise article inspector to sanity-check similarity thresholds.
"""
from __future__ import annotations

import importlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.decomposition import PCA

from algorithms.common import decide_pair, normalize_title
from algorithms.layers.pipeline import normalize as normalize_lemma
from algorithms.production.shingle import compute_shingles, jaccard
from metrics import agreement_with_production, mismatched_clusters, pairwise_evaluation, summarize

st.set_page_config(page_title="Clustering Playground", layout="wide")

DATA_DIR = Path(__file__).parent / "data"


@st.cache_data
def load_dataset(path_str: str) -> list[dict]:
    payload = json.loads(Path(path_str).read_text())
    return payload["articles"]


@st.cache_data
def load_clusters_by_id(path_str: str) -> dict:
    payload = json.loads(Path(path_str).read_text())
    return {c["id"]: c for c in payload.get("clusters", [])}


def run_algorithm(algo_name: str, articles: list[dict], params: dict):
    algo = importlib.import_module(f"algorithms.{algo_name}")
    importlib.reload(algo)  # pick up edits to my_clustering.py without restarting
    return algo.run(articles, **params)


def _truncate(text: str | None, limit: int = 220) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


@st.cache_data(show_spinner=False)
def cached_normalize_title(text: str, language: str) -> list[str]:
    """Production's shingle-step normalization (lowercase + punctuation strip
    + surface-form stopword removal) — algorithms/production/shingle.py, unchanged."""
    return normalize_title(text, language)


@st.cache_data(show_spinner="Lemmatizing (Stanza, first call downloads the sk model)…")
def cached_normalize_lemma(text: str, language: str) -> list[str] | None:
    """Experimental Layer 1+2 pipeline (algorithms/layers/) — lemmatize then
    remove stopwords in lemma space. Returns None if Stanza/the model isn't
    available, so callers can degrade gracefully instead of crashing the page."""
    if not text:
        return []
    try:
        return normalize_lemma(text, language=language)
    except Exception:
        return None


st.title("Clustering Playground")

# ── Sidebar: data + algorithm selection ──────────────────────────────────────
with st.sidebar:
    st.header("Data")
    data_files = sorted(DATA_DIR.glob("*.json"))
    if not data_files:
        st.error(
            "No data files found in data/. Run `python export_data.py` (real DB) "
            "or `python generate_sample_data.py` (synthetic) first."
        )
        st.stop()
    data_path = st.selectbox("Dataset", data_files, format_func=lambda p: p.name)
    articles = load_dataset(str(data_path))
    st.caption(f"{len(articles)} articles loaded")
    n_with_embedding = sum(1 for a in articles if a.get("embedding") is not None)
    if n_with_embedding == 0:
        st.caption("No embeddings in this dataset — Step 4 will be skipped for all articles.")

    clusters_by_id = load_clusters_by_id(str(data_path))
    # Two different lookups, matching production's two different roles:
    #   - own_entities_map: "this article's OWN freshly-classified entities."
    #     Only cluster REPRESENTATIVES qualify — a representative's cluster
    #     entities_json was genuinely derived from classifying that exact
    #     article, so it's a faithful (non-circular) proxy. For everyone
    #     else we don't have this and must skip Step 3, same as production
    #     does before AI classification has run on a fresh article.
    #   - cluster_entities_by_cluster_id: "does this CANDIDATE CLUSTER have
    #     classified entities." Unrestricted — in production Cluster.entities_json
    #     is a property of the cluster itself, available regardless of which
    #     member you're looking at.
    own_entities_map = {
        a["id"]: clusters_by_id.get(a.get("cluster_id"), {}).get("entities_json")
        for a in articles
        if a.get("is_cluster_representative")
    }
    cluster_entities_by_cluster_id = {
        cid: c.get("entities_json") for cid, c in clusters_by_id.items()
    }

    st.header("Algorithm")
    algo_name = st.radio("Run", ["baseline", "my_clustering"], index=0)

    params: dict = {}
    if algo_name == "baseline":
        params["shingle_threshold"] = st.slider("Shingle Jaccard threshold", 0.0, 1.0, 0.55, 0.01)
        params["use_lemma_shingles"] = st.checkbox(
            "Use lemma-normalized titles for shingle step (experimental)", value=True,
            help="Production's real Step 2 (api/ingestion/deduplication/shingle.py) shingles "
                 "SURFACE-FORM title tokens — it never lemmatizes. This reruns the same "
                 "3-word-shingle Jaccard on the experimental Layer 1+2 lemma pipeline "
                 "(algorithms/layers/) instead. ON by default here so you can see the effect; "
                 "turn OFF to see production's actual (surface-form) Step 2 behavior.",
        )
        if params["use_lemma_shingles"]:
            st.caption(
                "⚠️ Step 2 is running on lemma-normalized titles, NOT what production's "
                "find_cluster_for actually computes today — turn this off to see production's "
                "real (surface-form) shingle behavior."
            )
        params["embedding_threshold"] = st.slider("Embedding cosine threshold", 0.0, 1.0, 0.85, 0.01)
        params["use_labse_embedding"] = st.checkbox(
            "Use LaBSE for embedding step (experimental, computed live)", value=False,
            help="Production's real Step 4 compares a PRECOMPUTED intfloat/multilingual-e5-large "
                 "vector already stored per article — that model is already multilingual/Slovak-"
                 "capable, this isn't a fix for an English-only model. This instead embeds "
                 "title+body LIVE with LaBSE (sentence-transformers/LaBSE) for comparison. OFF by "
                 "default: it's a real model download/compute cost, and 0.85 is calibrated for "
                 "e5-large's score distribution, not LaBSE's.",
        )
        if params["use_labse_embedding"]:
            st.caption(
                "⚠️ Step 4 is computing LaBSE embeddings live from title+body text, NOT "
                "production's precomputed e5-large vectors. 0.85 does not transfer to this space "
                "— a same-story spot check scored ~0.85 cosine, a clearly-different pair ~0.21, so "
                "the threshold slider above may need manual recalibration (try ~0.75-0.80) to see "
                "sensible verdicts here. Bonus: this also works on datasets exported without "
                "embeddings, where Step 4 is otherwise skipped entirely."
            )
        params["ner_min_overlap"] = st.slider("NER min entity overlap", 0, 5, 2, 1)
        params["use_ner"] = st.checkbox("Use NER step", value=False)
        st.caption(
            "⚠️ Step 3 (NER) never fires at ingestion today — neither call site of "
            "find_cluster_for passes entities. Entity matching only runs live in "
            "the 5-minute late_clustering job, via a different function. Default "
            "off = what production actually catches today; turn on to test Step "
            "3's logic in isolation."
        )
        params["use_embedding"] = st.checkbox("Use embedding step", value=True)
        if params["use_ner"]:
            params["entities_by_article_id"] = own_entities_map

        params["evaluate_all_layers"] = st.checkbox(
            "Evaluate all layers, even after an earlier one matches (compare scores)", value=False,
            help="Production's real cascade SHORT-CIRCUITS — once a step matches, later steps "
                 "never run for that article. This keeps evaluating every step you've enabled "
                 "above even after an earlier one already decided the match, so the cluster "
                 "browser's score columns are filled in for every layer instead of only the ones "
                 "actually reached. Diagnostic only: which cluster an article joins and match_step "
                 "are unchanged — the first step to match still wins, later scores are just for "
                 "comparison. OFF by default: it means every article gets fully evaluated against "
                 "every candidate on every step, which is slower — especially combined with the "
                 "lemma/LaBSE experimental toggles above.",
        )
    else:
        params["distance_threshold"] = st.slider("Agglomerative distance threshold (1 - cosine)", 0.0, 1.0, 0.15, 0.01)

    st.header("Reference")
    trust_production = st.checkbox(
        "Compare against production cluster_id", value=False,
        help="Off by default: production clustering is known-unreliable (ADR-009) — "
             "leave this off to just eyeball groupings and tune thresholds without "
             "the tool implying production's labels are correct.",
    )

    st.header("Text normalization view")
    show_body = st.checkbox("Show article body preview", value=True)
    show_lemma = st.checkbox(
        "Show lemma-normalized titles (Stanza)", value=False,
        help="Experimental algorithms/layers/ pipeline (lemmatize -> lemma-space "
             "stopword removal), NOT what production's shingle step uses. Off by "
             "default — runs a Stanza model per visible article, slower than the "
             "shingle normalization above it.",
    )

    run_clicked = st.button("Run clustering", type="primary")

if "result" not in st.session_state or run_clicked:
    st.session_state["result"] = run_algorithm(algo_name, articles, params)

result = st.session_state["result"]
summary = summarize(result)

# ── Headline numbers (no production comparison) ───────────────────────────────
c1, c2, c3 = st.columns(3)
c1.metric("Clusters", summary.num_clusters)
c2.metric("Avg size", f"{summary.avg_cluster_size:.2f}")
c3.metric("Singletons", summary.singleton_count)

# ── Cluster browser — the main view: what got put together ────────────────────
st.subheader("Clusters — what got grouped together")
by_label: dict[str, list[dict]] = defaultdict(list)
for a in articles:
    if a["id"] in result.assignments:
        by_label[result.assignments[a["id"]]].append(a)

multi_member = {label: members for label, members in by_label.items() if len(members) >= 2}
st.caption(f"{len(multi_member)} cluster(s) with 2+ articles, {summary.singleton_count} singleton(s) not shown below.")
st.caption(
    "Each member's table below includes the score from every cascade step actually "
    "evaluated for it (exact_match_keys / shingle_score / ner_overlap / embedding_score). "
    "The cascade short-circuits (matches production) — a step is never reached once an "
    "earlier one already matched, so a BLANK cell means that step wasn't evaluated, not "
    "that it scored 0. Turn on \"Evaluate all layers\" in the sidebar to force every enabled "
    "step to run regardless (comparison only — doesn't change which cluster anything joins)."
)

title_filter = st.text_input(
    "Filter clusters by title keyword", value="",
    help="Case-insensitive substring match against member titles — shows only clusters with at least one match.",
)
if title_filter:
    needle = title_filter.lower()
    multi_member = {
        label: members
        for label, members in multi_member.items()
        if any(needle in (m.get("original_title") or "").lower() for m in members)
    }
    st.caption(f"{len(multi_member)} cluster(s) match \"{title_filter}\".")

for label, members in sorted(multi_member.items(), key=lambda kv: -len(kv[1])):
    with st.expander(f"{label} — {len(members)} articles", expanded=len(multi_member) <= 5):
        rows = []
        for m in members:
            language = m.get("language", "sk")
            row = {
                "title": m["original_title"],
                "normalized_title": " ".join(cached_normalize_title(m.get("original_title", ""), language)),
            }
            if show_lemma:
                lemma_tokens = cached_normalize_lemma(m.get("original_title", ""), language)
                row["lemma_title"] = " ".join(lemma_tokens) if lemma_tokens is not None else "⚠️ unavailable"
            if show_body:
                row["body_preview"] = _truncate(m.get("original_body"))
            row["agency_external_id"] = m.get("agency_external_id")
            row["match_step"] = result.match_step.get(m["id"], "-")
            layer_scores = result.match_scores.get(m["id"], {})
            row["exact_match_keys"] = (
                ", ".join(layer_scores["exact_match_keys"]) if layer_scores.get("exact_match_keys") else None
            )
            row["shingle_score"] = layer_scores.get("shingle_score")
            row["ner_overlap"] = layer_scores.get("ner_overlap")
            row["embedding_score"] = layer_scores.get("embedding_score")
            if trust_production:
                row["production_cluster_id"] = m.get("cluster_id")
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), use_container_width=True)

        with st.expander("Full article text (pick one member)"):
            member_titles = {m["id"]: m["original_title"] for m in members}
            picked_id = st.selectbox(
                "Article", list(member_titles.keys()), format_func=lambda i: member_titles[i], key=f"full-{label}",
            )
            picked = next(m for m in members if m["id"] == picked_id)
            picked_language = picked.get("language", "sk")
            st.markdown(f"**{picked['original_title']}**")
            st.text(picked.get("original_body") or "(no body)")

            st.markdown("Normalized body (full, not truncated)")
            picked_norm_col1, picked_norm_col2 = st.columns(2)
            with picked_norm_col1:
                st.caption("Surface forms (production)")
                surface_body = " ".join(cached_normalize_title(picked.get("original_body", ""), picked_language))
                st.text_area(
                    "Surface-form normalized body", surface_body or "(empty)", height=200,
                    disabled=True, label_visibility="collapsed", key=f"surf-body-{label}-{picked_id}",
                )
            with picked_norm_col2:
                st.caption("Lemma pipeline (experimental)")
                if show_lemma:
                    lemma_body = cached_normalize_lemma(picked.get("original_body", ""), picked_language)
                    if lemma_body is None:
                        st.warning("Stanza model unavailable.")
                    else:
                        st.text_area(
                            "Lemma-normalized body", " ".join(lemma_body) or "(empty)", height=200,
                            disabled=True, label_visibility="collapsed", key=f"lemma-body-{label}-{picked_id}",
                        )
                else:
                    st.caption("Turn on \"Show lemma-normalized titles\" in the sidebar to see this.")

# ── Cluster size distribution ─────────────────────────────────────────────────
st.subheader("Cluster size distribution")
sizes = defaultdict(int)
for label in result.assignments.values():
    sizes[label] += 1
size_df = pd.DataFrame({"cluster": list(sizes.keys()), "size": list(sizes.values())})
fig = px.histogram(size_df, x="size", nbins=int(max(size_df["size"].max(), 1)), title="Articles per cluster")
st.plotly_chart(fig, use_container_width=True)

# ── 2D embedding projection ───────────────────────────────────────────────────
st.subheader("Embedding space (PCA projection)")
with_emb = [a for a in articles if a.get("embedding") is not None]
if len(with_emb) >= 2:
    vectors = np.array([a["embedding"] for a in with_emb])
    coords = PCA(n_components=2, random_state=0).fit_transform(vectors)
    plot_df = pd.DataFrame({
        "x": coords[:, 0],
        "y": coords[:, 1],
        "title": [a["original_title"] for a in with_emb],
        "predicted_cluster": [result.assignments.get(a["id"], "?") for a in with_emb],
    })
    color_options = ["predicted_cluster"]
    if trust_production:
        plot_df["production_cluster"] = [a.get("cluster_id", "?") for a in with_emb]
        color_options.append("production_cluster")
    color_by = st.radio("Color by", color_options, horizontal=True) if len(color_options) > 1 else "predicted_cluster"
    fig2 = px.scatter(plot_df, x="x", y="y", color=color_by, hover_data=["title"], height=550)
    st.plotly_chart(fig2, use_container_width=True)
else:
    st.info("Not enough articles with embeddings to project.")

# ── Optional: production comparison ───────────────────────────────────────────
if trust_production:
    st.subheader("Comparison against production")
    agreement = agreement_with_production(result, articles)
    pairwise = pairwise_evaluation(result, articles)

    c4, c5 = st.columns(2)
    c4.metric("ARI vs production", f"{agreement.adjusted_rand_index:.3f}")
    c5.metric("V-measure vs production", f"{agreement.v_measure:.3f}")

    p1, p2, p3, p4 = st.columns(4)
    p1.metric(
        "Pair precision", f"{pairwise.precision:.3f}",
        help="Of the article PAIRS you put in the same cluster, how many production also grouped together.",
    )
    p2.metric(
        "Pair recall", f"{pairwise.recall:.3f}",
        help="Of the article PAIRS production grouped together, how many you caught.",
    )
    p3.metric("Pair F1", f"{pairwise.f1:.3f}")
    p4.metric(
        "Pairs TP/FP/FN",
        f"{pairwise.true_positive_pairs}/{pairwise.false_positive_pairs}/{pairwise.false_negative_pairs}",
        help="True positive / false positive / false negative pairs — the raw \"is this a cluster or not\" counts.",
    )
    st.caption(
        "All metrics compare against production's own cluster_id, which has known "
        "false positives/negatives (ADR-009) — treat as a sanity check, not ground truth."
    )

    mismatches = mismatched_clusters(result, articles)
    if mismatches:
        with st.expander(f"Flagged disagreements with production ({len(mismatches)})", expanded=False):
            for row in mismatches:
                st.write(f"**{row['issue']}**")
                st.json(row["members"])

# ── Single-article inspector — whole text + both normalization pipelines ──────
st.subheader("Article inspector — whole article + normalized forms")
st.caption(
    "Pick one article to see its full title/body plus what each normalization step "
    "actually produces: production's shingle-step normalization (surface forms) side "
    "by side with the experimental Layer 1+2 pipeline (lemmatize -> lemma-space "
    "stopword removal, algorithms/layers/)."
)
inspect_titles = {a["id"]: a["original_title"] for a in articles}
inspect_id = st.selectbox("Article", list(inspect_titles.keys()), format_func=lambda i: inspect_titles[i], key="article-inspector")
inspected = next(a for a in articles if a["id"] == inspect_id)
inspected_language = inspected.get("language", "sk")

st.markdown(f"**{inspected['original_title']}**")
st.text(inspected.get("original_body") or "(no body)")

st.markdown("**Normalized title**")
norm_col1, norm_col2 = st.columns(2)
with norm_col1:
    st.caption("Production shingle normalization (surface forms)")
    st.code(" ".join(cached_normalize_title(inspected.get("original_title", ""), inspected_language)) or "(empty)")
with norm_col2:
    st.caption("Experimental lemma pipeline (Layer 1 + 2)")
    inspected_title_lemma = cached_normalize_lemma(inspected.get("original_title", ""), inspected_language)
    if inspected_title_lemma is None:
        st.warning("Stanza model unavailable — see terminal for the download error.")
    else:
        st.code(" ".join(inspected_title_lemma) or "(empty)")

st.markdown("**Normalized body (full, not truncated)**")
body_norm_col1, body_norm_col2 = st.columns(2)
with body_norm_col1:
    st.caption("Production shingle normalization (surface forms)")
    body_surface = " ".join(cached_normalize_title(inspected.get("original_body", ""), inspected_language))
    st.text_area(
        "Surface-form normalized body", body_surface or "(empty)", height=240,
        disabled=True, label_visibility="collapsed", key="inspector-surf-body",
    )
with body_norm_col2:
    st.caption("Experimental lemma pipeline (Layer 1 + 2)")
    inspected_body_lemma = cached_normalize_lemma(inspected.get("original_body", ""), inspected_language)
    if inspected_body_lemma is None:
        st.warning("Stanza model unavailable — see terminal for the download error.")
    else:
        body_lemma_text = " ".join(inspected_body_lemma)
        st.text_area(
            "Lemma-normalized body", body_lemma_text or "(empty)", height=240,
            disabled=True, label_visibility="collapsed", key="inspector-lemma-body",
        )

# ── Pairwise article inspector ────────────────────────────────────────────────
st.subheader("Pairwise inspector — is this a cluster or not?")
deviations = []
if params.get("use_lemma_shingles"):
    deviations.append("Step 2 is using lemma-normalized titles instead of production's surface-form shingle step")
if params.get("use_labse_embedding"):
    deviations.append("Step 4 is using LaBSE embeddings computed live instead of production's precomputed e5-large vectors")
if deviations:
    st.caption(
        "Pick two articles and run the cascade decision — same steps, same order, same "
        "thresholds as the sidebar, EXCEPT: " + "; ".join(deviations) + " (sidebar toggles)."
    )
else:
    st.caption(
        "Pick two articles and run the exact same cascade decision production would make "
        "(api/clusters/service.py::find_cluster_for) for this one pair — same steps, same "
        "order, same thresholds as whatever's set in the sidebar."
    )
titles = {a["id"]: a["original_title"] for a in articles}
col_a, col_b = st.columns(2)
with col_a:
    id_a = st.selectbox("Article A", list(titles.keys()), format_func=lambda i: titles[i])
with col_b:
    id_b = st.selectbox("Article B", list(titles.keys()), format_func=lambda i: titles[i], index=min(1, len(titles) - 1))

article_a = next(a for a in articles if a["id"] == id_a)
article_b = next(a for a in articles if a["id"] == id_b)

body_col_a, body_col_b = st.columns(2)
with body_col_a:
    with st.expander(f"Full article — {article_a['original_title']}"):
        st.text(article_a.get("original_body") or "(no body)")
with body_col_b:
    with st.expander(f"Full article — {article_b['original_title']}"):
        st.text(article_b.get("original_body") or "(no body)")

decision = decide_pair(
    article_a,
    article_b,
    article_entities=own_entities_map.get(id_a),
    candidate_entities=cluster_entities_by_cluster_id.get(article_b.get("cluster_id")),
    shingle_threshold=params.get("shingle_threshold", 0.55),
    embedding_threshold=params.get("embedding_threshold", 0.85),
    ner_min_overlap=params.get("ner_min_overlap", 2),
    use_ner=params.get("use_ner", False),
    use_embedding=params.get("use_embedding", True),
    use_lemma_shingles=params.get("use_lemma_shingles", False),
    use_labse_embedding=params.get("use_labse_embedding", False),
    evaluate_all_layers=params.get("evaluate_all_layers", False),
)
if decision.matched:
    st.success(f"MERGE — matched at step **{decision.step}**")
else:
    st.warning("NO MATCH — none of the 4 steps fired, would stay separate clusters")

if trust_production:
    same_production = article_a.get("cluster_id") == article_b.get("cluster_id")
    if decision.matched != same_production:
        st.caption("⚠️ This disagrees with production's actual cluster_id for these two articles.")

use_lemma_shingles = params.get("use_lemma_shingles", False)
use_labse_embedding = params.get("use_labse_embedding", False)
shingle_label = "Title shingle Jaccard (lemma-normalized)" if use_lemma_shingles else "Title shingle Jaccard (surface forms)"
embedding_label = "Embedding cosine (LaBSE, live)" if use_labse_embedding else "Embedding cosine (e5-large, production)"

cols = st.columns(3 if trust_production else 2)
cols[0].metric(shingle_label, f"{decision.scores.get('shingle_score', 0):.3f}", help="Threshold set in sidebar")
emb_score = decision.scores.get("embedding_score")
cols[1].metric(embedding_label, f"{emb_score:.3f}" if emb_score is not None else "n/a", help="Threshold set in sidebar")
if trust_production:
    cols[2].metric("Same production cluster?", "Yes" if same_production else "No")

# Counterfactual: whichever normalization is NOT driving the decision above, for
# comparison only. When Step 2 is running on lemma tokens, the surface-form score
# is what production would actually compute — cheap (no Stanza) so always shown.
counterfactual_score: float | None = None
if use_lemma_shingles:
    surf_a = cached_normalize_title(article_a.get("original_title", ""), article_a.get("language", "sk"))
    surf_b = cached_normalize_title(article_b.get("original_title", ""), article_b.get("language", "sk"))
    counterfactual_score = jaccard(compute_shingles(surf_a), compute_shingles(surf_b))
    counterfactual_label = "Surface-form shingle Jaccard (production's actual Step 2)"
elif show_lemma:
    lemma_a = cached_normalize_lemma(article_a.get("original_title", ""), article_a.get("language", "sk"))
    lemma_b = cached_normalize_lemma(article_b.get("original_title", ""), article_b.get("language", "sk"))
    counterfactual_label = "Lemma-based shingle Jaccard (experimental)"
    if lemma_a is not None and lemma_b is not None:
        counterfactual_score = jaccard(compute_shingles(lemma_a), compute_shingles(lemma_b))
    else:
        st.caption("⚠️ Lemma-based comparison unavailable (Stanza model not loaded).")

if counterfactual_score is not None:
    st.metric(
        counterfactual_label, f"{counterfactual_score:.3f}",
        help="For comparison only — does not affect the MERGE/NO MATCH decision above.",
    )
    threshold = params.get("shingle_threshold", 0.55)
    if (counterfactual_score >= threshold) != (decision.scores.get("shingle_score", 0) >= threshold):
        st.caption(
            "⚠️ This normalization crosses the threshold differently — it would change "
            "this pair's Step 2 outcome."
        )
elif not use_lemma_shingles:
    st.caption(
        "Turn on \"Show lemma-normalized titles\" in the sidebar to see the lemma-based "
        "counterfactual for this pair."
    )

with st.expander("Raw decision scores"):
    st.json(decision.scores)
