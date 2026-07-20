#!/usr/bin/env python3
"""Validate the lemma-shingle-gate production fix against labeled_dataset.json.

Mirrors production's find_cluster_for streaming cascade EXACTLY (chronological
replay, single-best-member representative comparison, active window), and
measures the effect of two independent, no-schema-change changes that use only
locally-computable signals (NO LLM, NO entities, NO new DB columns):

  (a) LEMMATIZE titles (simplemma) before the Step-2 shingle Jaccard.
      -> Kiko's specific claim: base/lemma forms give more matches.

  (b) GATE the Step-4 embedding accept (cosine >= 0.85) behind a conjunctive
      lemma-overlap confirm: instead of accepting the single best cosine
      neighbour blindly, fetch the top-N cosine neighbours >= 0.85 and accept
      the best whose lemmatized-title overlap (bag Jaccard) clears a floor.
      -> This is the SAME confirm-gate the redesign prototype validated, but
         lemma-only (no entities), so it needs no LLM call and no migration.

Same held-out-by-group split methodology as tune_gray_zone_real.py
(train_frac=0.7, seed=42; whole story-groups / whole hard-negative pairs kept
on one side). Selection is done on TRAIN only; HELD-OUT is scored once.

Metrics reported separately for real_collected pairs vs synthetic
hard-negative pairs, exactly as tune_gray_zone_real.py.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter
from datetime import datetime, timedelta
from functools import lru_cache
from pathlib import Path

import numpy as np
import simplemma

DATA_PATH = Path(__file__).parent / "data" / "realworld" / "labeled_dataset.json"

# ── production constants (byte-identical to api/ingestion/deduplication) ──────
_SHINGLE_SIZE = 3
_SHINGLE_THRESHOLD = 0.55
_EMBEDDING_THRESHOLD = 0.85
_ACTIVE_WINDOW_HOURS = 72.0  # settings.queue_max_age_hours default

_SK_STOPWORDS = frozenset({
    "a", "aj", "ak", "ale", "alebo", "ani", "aký", "čo", "či", "ďalší",
    "ho", "i", "ich", "je", "jeho", "jej", "ju", "k", "kde", "keď",
    "ktorý", "len", "na", "nad", "nie", "no", "o", "od", "po", "pod",
    "pri", "s", "sa", "si", "sú", "ta", "tak", "ten", "to", "u", "v",
    "vo", "z", "za", "zo", "sme", "ste", "som", "bude", "boli", "bol",
    "bola", "bolo",
})
_CS_STOPWORDS = frozenset({
    "a", "ale", "ani", "co", "i", "je", "jen", "jej", "ji", "jsem",
    "jsou", "k", "kde", "kdo", "když", "na", "nad", "ne", "nebo", "no",
    "od", "po", "pod", "také", "tak", "ten", "to", "u", "v", "ve",
    "z", "za", "ze", "bylo", "byl", "byla",
})
_EN_STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "been", "by", "for",
    "from", "had", "has", "have", "he", "her", "him", "his", "i", "in",
    "is", "it", "its", "of", "on", "or", "she", "that", "the", "their",
    "them", "they", "this", "to", "was", "we", "were", "which", "who",
    "will", "with", "you", "your",
})
_STOPWORDS = {"sk": _SK_STOPWORDS, "cs": _CS_STOPWORDS, "en": _EN_STOPWORDS}
_SIMPLEMMA_LANGS = {"sk": ("sk",), "cs": ("cs",), "en": ("en",)}


def _normalize_surface(title: str, language: str) -> list[str]:
    """Production _normalize_title verbatim."""
    stop = _STOPWORDS.get(language, _EN_STOPWORDS)
    tokens = re.sub(r"[^\w\s]", " ", title.lower()).split()
    return [t for t in tokens if t not in stop and len(t) > 1]


@lru_cache(maxsize=8192)
def _lemma_token(token: str, language: str) -> str:
    langs = _SIMPLEMMA_LANGS.get(language, ("en",))
    try:
        return simplemma.lemmatize(token, lang=langs).lower()
    except Exception:
        return token


def _normalize_lemma(title: str, language: str) -> list[str]:
    """Lemmatize each token (simplemma) then strip stopwords. Stopwords are
    checked on BOTH surface and lemma form so the existing surface-form
    stopword lists still bite."""
    stop = _STOPWORDS.get(language, _EN_STOPWORDS)
    raw = re.sub(r"[^\w\s]", " ", title.lower()).split()
    out: list[str] = []
    for t in raw:
        if len(t) <= 1 or t in stop:
            continue
        lem = _lemma_token(t, language)
        if lem in stop or len(lem) <= 1:
            continue
        out.append(lem)
    return out


def _shingles(tokens: list[str], size: int = _SHINGLE_SIZE) -> frozenset[tuple[str, ...]]:
    if len(tokens) < size:
        return frozenset({tuple(tokens)}) if tokens else frozenset()
    return frozenset(tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1))


def _jaccard(a: frozenset, b: frozenset) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


# ── streaming cascade (mirrors find_cluster_for) ──────────────────────────────

def run_stream(
    articles: list[dict],
    *,
    lemmatize_shingle: bool,
    gate_embedding: bool,
    lemma_floor: float,
    top_n: int,
) -> dict[str, str]:
    """Return article_id -> cluster label. Chronological, single-best-member
    comparison against active cluster representatives, exactly like production.
    """
    ordered = sorted(articles, key=lambda a: a.get("ingested_ts") or "")
    window = timedelta(hours=_ACTIVE_WINDOW_HOURS)

    assignments: dict[str, str] = {}
    active: list[dict] = []  # label, rep(dict), first_seen_at
    next_label = 1

    def norm(title: str, lang: str) -> list[str]:
        return _normalize_lemma(title, lang) if lemmatize_shingle else _normalize_surface(title, lang)

    # precompute normalized embeddings
    emb_map = {}
    for a in articles:
        v = np.asarray(a["embedding"], dtype=np.float64)
        emb_map[a["id"]] = v / (np.linalg.norm(v) or 1.0)

    for art in ordered:
        aid = art["id"]
        ts = datetime.fromisoformat(art["ingested_ts"])
        lang = art.get("language", "sk")
        title = art.get("original_title", "")
        a_sh = _shingles(norm(title, lang))
        a_lemma = frozenset(_normalize_lemma(title, lang))
        a_emb = emb_map[aid]

        cands = [c for c in active if (ts - c["first_seen_at"]) <= window]

        decided: str | None = None

        # ── Step 2: shingle Jaccard >= threshold, single best ──
        best_label, best_score = None, 0.0
        for c in cands:
            rep = c["rep"]
            b_sh = _shingles(norm(rep.get("original_title", ""), rep.get("language", "sk")))
            s = _jaccard(a_sh, b_sh) if a_sh else 0.0
            if s > best_score:
                best_score, best_label = s, c["label"]
        if best_score >= _SHINGLE_THRESHOLD and best_label is not None:
            decided = best_label

        # ── Step 4: embedding cosine, single best (baseline) or gated ──
        if decided is None:
            scored = []
            for c in cands:
                rep = c["rep"]
                b_emb = emb_map[rep["id"]]
                cos = float(a_emb @ b_emb)
                if cos >= _EMBEDDING_THRESHOLD:
                    scored.append((cos, c))
            scored.sort(key=lambda x: -x[0])

            if not gate_embedding:
                # production behaviour: accept single best neighbour
                if scored:
                    decided = scored[0][1]["label"]
            else:
                # gated: among top-N cosine neighbours, accept the best whose
                # lemmatized-title bag Jaccard clears the floor
                for cos, c in scored[:top_n]:
                    rep = c["rep"]
                    b_lemma = frozenset(_normalize_lemma(rep.get("original_title", ""), rep.get("language", "sk")))
                    if _jaccard(a_lemma, b_lemma) >= lemma_floor:
                        decided = c["label"]
                        break

        if decided is None:
            label = f"C{next_label}"
            next_label += 1
            active.append({"label": label, "rep": art, "first_seen_at": ts})
            assignments[aid] = label
        else:
            assignments[aid] = decided

    return assignments


# ── evaluation (mirrors tune_gray_zone_real.provenance_breakdown) ─────────────

def breakdown(assignments: dict[str, str], articles: list[dict]) -> dict:
    by_id = {a["id"]: a for a in articles}
    ids = [a["id"] for a in articles if a["id"] in assignments]

    def evalp(pred) -> dict:
        tp = fp = fn = tn = 0
        for i in range(len(ids)):
            ai = by_id[ids[i]]
            for j in range(i + 1, len(ids)):
                aj = by_id[ids[j]]
                if not pred(ai, aj):
                    continue
                st = ai["cluster_id"] == aj["cluster_id"]
                sp = assignments[ids[i]] == assignments[ids[j]]
                if st and sp: tp += 1
                elif st and not sp: fn += 1
                elif not st and sp: fp += 1
                else: tn += 1
        p = tp / (tp + fp) if (tp + fp) else 1.0
        r = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
        return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "p": p, "r": r, "f1": f1}

    real = lambda a, b: a.get("provenance") == "real_collected" and b.get("provenance") == "real_collected"
    hn = lambda a, b: (a.get("provenance") == "synthetic_hard_negative"
                       and a["cluster_id"] != b["cluster_id"]
                       and _hn_key(a) == _hn_key(b))
    return {"real": evalp(real), "hard_neg": evalp(hn)}


def _hn_key(a: dict) -> str | None:
    # synthetic pairs are cluster_id "synth-cluster-<pairkey>-a"/"-b"
    if a.get("provenance") != "synthetic_hard_negative":
        return None
    return re.sub(r"-[ab]$", "", a["cluster_id"])


def max_cluster_size(assignments: dict[str, str]) -> int:
    return max(Counter(assignments.values()).values()) if assignments else 0


def split_key(a: dict) -> str:
    if a.get("provenance") == "synthetic_hard_negative":
        return f"hn:{_hn_key(a)}"
    return f"cl:{a['cluster_id']}"


def split(articles, frac, seed):
    groups = sorted({split_key(a) for a in articles})
    rng = random.Random(seed)
    rng.shuffle(groups)
    n = int(len(groups) * frac)
    train_g = set(groups[:n])
    tr, ho = [], []
    for a in articles:
        (tr if split_key(a) in train_g else ho).append(a)
    return tr, ho


def report(label, bd, mx):
    r, h = bd["real"], bd["hard_neg"]
    print(f"  [{label}] max_cluster={mx}")
    print(f"  [{label}] REAL   P={r['p']:.3f} R={r['r']:.3f} F1={r['f1']:.3f}  TP={r['tp']} FP={r['fp']} FN={r['fn']}")
    hnr = h['fp'] / (h['fp'] + h['tn']) if (h['fp'] + h['tn']) else 0.0
    print(f"  [{label}] HARDNEG merged={h['fp']}/{h['fp']+h['tn']} (fp-rate={hnr:.3f})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frac", type=float, default=0.7)
    args = ap.parse_args()

    payload = json.loads(args.data.read_text())
    articles = payload["articles"]
    train, held = split(articles, args.frac, args.seed)
    print(f"train={len(train)} held-out={len(held)}\n")

    configs = {
        "BASELINE (surface shingle, single-best embedding)":
            dict(lemmatize_shingle=False, gate_embedding=False, lemma_floor=0.0, top_n=1),
        "(a) lemma shingle only, single-best embedding":
            dict(lemmatize_shingle=True, gate_embedding=False, lemma_floor=0.0, top_n=1),
        "(b) surface shingle + gated embedding (lemma confirm)":
            dict(lemmatize_shingle=False, gate_embedding=True, lemma_floor=0.20, top_n=5),
        "(a+b) lemma shingle + gated embedding (lemma confirm)":
            dict(lemmatize_shingle=True, gate_embedding=True, lemma_floor=0.20, top_n=5),
    }

    print("=== TRAIN split ===")
    for name, cfg in configs.items():
        asg = run_stream(train, **cfg)
        print(f"\n{name}")
        report("train", breakdown(asg, train), max_cluster_size(asg))

    # sweep lemma_floor for the gated variant on TRAIN only
    print("\n=== TRAIN lemma_floor sweep for (a+b) ===")
    for lf in [0.10, 0.15, 0.20, 0.25, 0.30, 0.40]:
        asg = run_stream(train, lemmatize_shingle=True, gate_embedding=True, lemma_floor=lf, top_n=5)
        bd = breakdown(asg, train)
        r, h = bd["real"], bd["hard_neg"]
        print(f"  lemma_floor={lf:.2f}  real F1={r['f1']:.3f} (P={r['p']:.3f} R={r['r']:.3f})  "
              f"hardneg={h['fp']}/{h['fp']+h['tn']}  max_cluster={max_cluster_size(asg)}")

    print("\n=== HELD-OUT split (scored once with selected config) ===")
    for name, cfg in configs.items():
        asg = run_stream(held, **cfg)
        print(f"\n{name}")
        report("held-out", breakdown(asg, held), max_cluster_size(asg))


if __name__ == "__main__":
    main()
