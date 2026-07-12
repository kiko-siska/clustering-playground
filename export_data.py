#!/usr/bin/env python3
"""One-shot helper: dump real articles + their production cluster assignments
(and pgvector embeddings) from Postgres into a local JSON file for the
clustering playground.

Read-only. Only ever runs SELECTs.

Usage:
    python export_data.py [--limit 500] [--out data/articles.json] [--no-embeddings]

--no-embeddings gives you "pure" articles — id, title, body text, timestamps,
language, agency/source identifiers, ground-truth cluster_id — with no
embedding column fetched at all. Useful for testing the exact-match/shingle/
NER steps (or your own text-only approach) independent of the embedding step.

Connects using the same POSTGRES_* env vars as the main app (api/core/config.py),
read from the repo-root .env. Requires the dev stack's postgres service to be
reachable (e.g. `make up`, or at least `docker compose up -d postgres`).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from datetime import datetime
from pathlib import Path

import asyncpg
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(REPO_ROOT / ".env")

_ARTICLE_COLUMNS_BASE = """
    id, cluster_id, is_cluster_representative, source_id, agency_external_id,
    source_url, content_hash, language, original_title, original_body,
    agency_publish_ts, ingested_ts
"""

_CLUSTER_COLUMNS = """
    id, representative_article_id, first_seen_at, source_count,
    unique_agency_count, entities_json, topic_tags, active, related_to_cluster_id
"""


def _json_default(value: object) -> str:
    if isinstance(value, datetime):
        return value.isoformat()
    raise TypeError(f"not JSON serializable: {type(value)}")


def _parse_embedding(raw: str | None) -> list[float] | None:
    """pgvector's ::text cast returns "[0.1,0.2,...]" — parse to a float list."""
    if raw is None:
        return None
    return json.loads(raw)


async def export_data(limit: int, out_path: Path, *, include_embeddings: bool = True) -> None:
    dsn = (
        f"postgresql://{os.getenv('POSTGRES_USER', 'ticker')}:"
        f"{os.getenv('POSTGRES_PASSWORD', 'ticker')}@"
        f"{os.getenv('POSTGRES_HOST', 'localhost')}:"
        f"{os.getenv('POSTGRES_PORT', '5432')}/"
        f"{os.getenv('POSTGRES_DB', 'ticker')}"
    )

    columns = _ARTICLE_COLUMNS_BASE
    if include_embeddings:
        columns += ", embedding::text AS embedding"

    print(f"Connecting to {dsn.split('@')[1]} ...")
    conn = await asyncpg.connect(dsn)
    try:
        article_rows = await conn.fetch(
            f"SELECT {columns} FROM articles ORDER BY ingested_ts DESC LIMIT $1",
            limit,
        )
        cluster_ids = {r["cluster_id"] for r in article_rows if r["cluster_id"] is not None}

        cluster_rows = []
        if cluster_ids:
            cluster_rows = await conn.fetch(
                f"SELECT {_CLUSTER_COLUMNS} FROM clusters WHERE id = ANY($1::uuid[])",
                list(cluster_ids),
            )
    finally:
        await conn.close()

    articles = []
    for r in article_rows:
        d = dict(r)
        if include_embeddings:
            d["embedding"] = _parse_embedding(d["embedding"])
        for key in ("id", "cluster_id", "source_id"):
            if d[key] is not None:
                d[key] = str(d[key])
        articles.append(d)

    clusters = []
    for r in cluster_rows:
        d = dict(r)
        for key in ("id", "representative_article_id", "related_to_cluster_id"):
            if d[key] is not None:
                d[key] = str(d[key])
        if d["entities_json"] is not None and isinstance(d["entities_json"], str):
            d["entities_json"] = json.loads(d["entities_json"])
        clusters.append(d)

    payload = {
        "exported_at": datetime.now().isoformat(),
        "article_count": len(articles),
        "cluster_count": len(clusters),
        "articles": articles,
        "clusters": clusters,
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, default=_json_default, ensure_ascii=False, indent=2))

    if include_embeddings:
        n_with_embedding = sum(1 for a in articles if a["embedding"] is not None)
        print(f"Wrote {len(articles)} articles ({n_with_embedding} with embeddings) "
              f"and {len(clusters)} clusters to {out_path}")
    else:
        print(f"Wrote {len(articles)} articles (no embeddings — text/timestamps only) "
              f"and {len(clusters)} clusters to {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=500, help="max articles to export (most recent first)")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "data" / "articles.json")
    parser.add_argument(
        "--no-embeddings", action="store_true",
        help="pure articles only (title/body/timestamps/language/ids) — skip the embedding column entirely",
    )
    args = parser.parse_args()

    try:
        asyncio.run(export_data(args.limit, args.out, include_embeddings=not args.no_embeddings))
    except (OSError, asyncpg.PostgresError) as exc:
        print(f"ERROR: could not reach Postgres — is the dev stack up? ({exc})", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
