#!/usr/bin/env python3
"""Generate synthetic sample data in the same shape as export_data.py's output,
for trying out the playground before/without a live Postgres connection.

Builds a handful of "story groups" (each representing what should end up as one
cluster), each with 2-4 paraphrased Slovak-ish articles from different fake
agencies, plus a few genuinely unrelated singleton articles. Embeddings are
synthetic: each story group gets a random base vector, and its member articles
get that vector plus small noise (paraphrases) so cosine similarity behaves
roughly like the real e5 model would (near-duplicates ~0.85-0.99, unrelated
stories ~0.0-0.4) — good enough to exercise threshold logic, NOT a substitute
for real embeddings when validating an actual algorithm change.

Usage:
    python generate_sample_data.py [--out data/articles.json]
"""
from __future__ import annotations

import argparse
import json
import random
import uuid
from datetime import datetime, timedelta
from pathlib import Path

_EMBEDDING_DIM = 1024

_STORY_GROUPS = [
    {
        "topic": "vlakova_zrazka",
        "entities": {"persons": ["Peter Kovac"], "orgs": ["ZSSK"], "locations": ["Trnava"]},
        "variants": [
            ("Pri Trnave sa zrazili dva vlaky, hlásia zranených", "ZSSK potvrdila zrážku dvoch vlakov pri Trnave, na mieste zasahujú záchranári."),
            ("Zrážka vlakov pri Trnave, viacero zranených", "Podľa hovorcu ZSSK Petra Kováča došlo pri Trnave k zrážke dvoch vlakových súprav."),
            ("Trnava: dva vlaky sa zrazili, doprava stojí", "Doprava medzi Trnavou a Bratislavou je po zrážke vlakov prerušená, informuje ZSSK."),
        ],
    },
    {
        "topic": "rozpocet_2027",
        "entities": {"persons": ["Jana Novakova"], "orgs": ["Ministerstvo financií"], "locations": ["Bratislava"]},
        "variants": [
            ("Vláda schválila rozpočet na rok 2027", "Ministerka financií Jana Nováková predstavila rozpočet, deficit klesne na 3 %."),
            ("Rozpočet 2027 je schválený, deficit 3 percentá", "Kabinet dnes schválil štátny rozpočet na budúci rok, avizovaný deficit je 3 %."),
        ],
    },
    {
        "topic": "futbal_liga_majstrov",
        "entities": {"persons": ["Milan Skriniar"], "orgs": ["Slovan Bratislava"], "locations": ["Bratislava"]},
        "variants": [
            ("Slovan remizoval v Lige majstrov", "Slovan Bratislava uhral doma bezgólovú remízu v Lige majstrov."),
            ("Bezgólová remíza Slovana v LM", "Milan Škriniar a spol. remizovali 0:0 v zápase Ligy majstrov."),
            ("Slovan bez gólov proti favoritovi", "Slovan Bratislava nedal gól, zápas Ligy majstrov skončil 0:0."),
            ("LM: Slovan Bratislava - remíza 0:0", "V zápase Ligy majstrov si Slovan Bratislava odniesol bod za remízu 0:0."),
        ],
    },
    {
        "topic": "pocasie_vystraha",
        "entities": {"persons": [], "orgs": ["SHMÚ"], "locations": ["Slovensko"]},
        "variants": [
            ("SHMÚ vydal výstrahu pred búrkami", "Meteorológovia varujú pred silnými búrkami na väčšine územia Slovenska."),
            ("Výstraha pred búrkami platí pre celé Slovensko", "SHMÚ upozorňuje na riziko silných búrok a krupobitia."),
        ],
    },
]

_SINGLETONS = [
    ("Nová výstava v SNG otvorená verejnosti", "Slovenská národná galéria otvorila novú stálu expozíciu moderného umenia."),
    ("Cena elektriny pre domácnosti sa nezmení", "Regulačný úrad potvrdil, že ceny elektriny pre domácnosti zostanú v budúcom roku nezmenené."),
    ("Vedci objavili nový druh chrobáka na Slovensku", "Entomológovia z Prírodovedeckej fakulty UK opísali dovtedy neznámy druh chrobáka."),
    ("Obec Kysucké Nové Mesto oslavuje výročie", "Mesto si pripomenulo 650. výročie prvej písomnej zmienky slávnosťami."),
    ("Nový cyklochodník spojí dve obce na Orave", "Otvorili nový 8-kilometrový cyklochodník medzi dvomi obcami na Orave."),
]

_AGENCIES = ["TASR", "SITA", "Reuters-SK", "AP-SK"]


def _random_unit_vector(rng: random.Random, dim: int = _EMBEDDING_DIM) -> list[float]:
    vec = [rng.gauss(0, 1) for _ in range(dim)]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


def _noisy_variant(rng: random.Random, base: list[float], noise_scale: float) -> list[float]:
    """Perturb a unit vector and re-normalize. Note: for a D-dim unit vector,
    the resulting cosine similarity is roughly 1/sqrt(1 + noise_scale**2 * D)
    — with D=1024, noise_scale must be small (~0.01-0.02) to land in the
    0.85-0.98 "paraphrase" range; 0.03 already drops below 0.75."""
    vec = [b + rng.gauss(0, noise_scale) for b in base]
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec]


def build_dataset(seed: int = 42) -> dict:
    rng = random.Random(seed)
    now = datetime.now()
    articles: list[dict] = []
    clusters: list[dict] = []

    t = now - timedelta(hours=6)

    for group in _STORY_GROUPS:
        cluster_id = str(uuid.uuid4())
        base_vec = _random_unit_vector(rng)
        first_seen = t
        rep_article_id = None
        agencies = rng.sample(_AGENCIES, k=min(len(group["variants"]), len(_AGENCIES)))

        for i, (title, body) in enumerate(group["variants"]):
            article_id = str(uuid.uuid4())
            if i == 0:
                rep_article_id = article_id
            articles.append({
                "id": article_id,
                "cluster_id": cluster_id,
                "is_cluster_representative": i == 0,
                "source_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, agencies[i % len(agencies)])),
                "agency_external_id": f"{agencies[i % len(agencies)]}-{rng.randint(10000, 99999)}",
                "source_url": f"https://example-{agencies[i % len(agencies)].lower()}.test/{article_id[:8]}",
                "content_hash": uuid.uuid4().hex,
                "language": "sk",
                "original_title": title,
                "original_body": body,
                "agency_publish_ts": (t + timedelta(minutes=i * 7)).isoformat(),
                "ingested_ts": (t + timedelta(minutes=i * 7 + 1)).isoformat(),
                "embedding": _noisy_variant(rng, base_vec, noise_scale=rng.uniform(0.008, 0.016)),
            })

        clusters.append({
            "id": cluster_id,
            "representative_article_id": rep_article_id,
            "first_seen_at": first_seen.isoformat(),
            "source_count": len(group["variants"]),
            "unique_agency_count": len(set(agencies)),
            "entities_json": group["entities"],
            "topic_tags": [group["topic"]],
            "active": True,
            "related_to_cluster_id": None,
        })
        t += timedelta(minutes=25)

    for title, body in _SINGLETONS:
        cluster_id = str(uuid.uuid4())
        article_id = str(uuid.uuid4())
        base_vec = _random_unit_vector(rng)
        agency = rng.choice(_AGENCIES)
        articles.append({
            "id": article_id,
            "cluster_id": cluster_id,
            "is_cluster_representative": True,
            "source_id": str(uuid.uuid5(uuid.NAMESPACE_DNS, agency)),
            "agency_external_id": f"{agency}-{rng.randint(10000, 99999)}",
            "source_url": f"https://example-{agency.lower()}.test/{article_id[:8]}",
            "content_hash": uuid.uuid4().hex,
            "language": "sk",
            "original_title": title,
            "original_body": body,
            "agency_publish_ts": t.isoformat(),
            "ingested_ts": (t + timedelta(minutes=1)).isoformat(),
            "embedding": base_vec,
        })
        clusters.append({
            "id": cluster_id,
            "representative_article_id": article_id,
            "first_seen_at": t.isoformat(),
            "source_count": 1,
            "unique_agency_count": 1,
            "entities_json": None,
            "topic_tags": None,
            "active": True,
            "related_to_cluster_id": None,
        })
        t += timedelta(minutes=15)

    return {
        "exported_at": now.isoformat(),
        "article_count": len(articles),
        "cluster_count": len(clusters),
        "articles": articles,
        "clusters": clusters,
        "synthetic": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "articles.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-embeddings", action="store_true",
        help="pure articles only — strip the embedding field (Step 4 will be skipped when clustering)",
    )
    args = parser.parse_args()

    dataset = build_dataset(args.seed)
    if args.no_embeddings:
        for article in dataset["articles"]:
            article["embedding"] = None

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dataset, ensure_ascii=False, indent=2))
    label = "no embeddings — text/timestamps only" if args.no_embeddings else "with embeddings"
    print(f"Wrote {dataset['article_count']} synthetic articles ({label}) "
          f"({dataset['cluster_count']} ground-truth clusters) to {args.out}")


if __name__ == "__main__":
    main()
