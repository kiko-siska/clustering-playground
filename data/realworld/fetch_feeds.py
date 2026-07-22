#!/usr/bin/env python3
"""One-off collector: pull recent headlines+summaries from public RSS feeds of
several Slovak and international news outlets, for the 2026-07-20 real-world
cross-source-duplicate dataset build (see tune_gray_zone.py / my_clustering.py
history for why this is needed — dev DB "ground truth" clusters have zero
genuine cross-agency duplicates).

Read-only, one-shot fetch of public RSS. Not scheduled, not repeated, no
scraping of full article bodies — titles + RSS-provided summaries only.
Output: data/realworld/raw_feeds.json (gitignored, same as other data/*.json).
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import feedparser

FEEDS = [
    # Slovak agencies/outlets.
    # NOTE: tasr.sk/feed, /rss.xml, /tasr-rss, /spravy/rss all return the same
    # 43896-byte HTML SPA shell regardless of path (client-side routed, no
    # server-rendered RSS discoverable via curl) -- TASR has no scrapeable
    # public RSS at tasr.sk itself. teraz.sk IS TASR's own public consumer
    # news portal (run by TASR, same newsroom) -- used here as the real
    # stand-in for TASR content, not an approximation.
    ("sita", "sk", "https://www.sita.sk/feed/"),
    ("aktuality.sk", "sk", "https://www.aktuality.sk/rss/"),
    ("aktuality.sk", "sk", "https://www.aktuality.sk/rss/zahranicne/"),
    ("sme.sk", "sk", "https://www.sme.sk/rss-title"),
    # teraz.sk/rss/ (no filename) returns the SPA HTML shell, not XML -- the
    # two filename'd category feeds below are real RSS and are TASR's actual
    # content.
    ("teraz.sk_tasr", "sk", "https://www.teraz.sk/rss/zahranicie.rss"),
    ("teraz.sk_tasr", "sk", "https://www.teraz.sk/rss/slovensko.rss"),
    # International wire services
    ("ctk_ceskenoviny", "cs", "https://www.ceskenoviny.cz/sluzby/rss/zpravy.php"),
    # Reuters/AP no longer run public article RSS (Reuters killed feeds.reuters.com
    # in 2020, AP's apnews.com/rss now just redirects to the HTML homepage) —
    # Google News' site-scoped RSS is used as a read-only mirror of their public
    # headlines/ledes, same content, still public, still not full-body scraping.
    ("reuters_via_googlenews", "en", "https://news.google.com/rss/search?q=site:reuters.com+when:2d&hl=en-US&gl=US&ceid=US:en"),
    ("ap_via_googlenews", "en", "https://news.google.com/rss/search?q=site:apnews.com+when:2d&hl=en-US&gl=US&ceid=US:en"),
    # pravda.sk has no discoverable static RSS endpoint (checked /rss,
    # /rss/, /export/rss/, /spravy/rss, homepage <link rel=alternate> -- all
    # 404 or redirect to a 404 page) -- Google News mirror used instead, same
    # justification as reuters/ap above.
    ("pravda.sk_via_googlenews", "sk", "https://news.google.com/rss/search?q=site:pravda.sk+when:2d&hl=sk&gl=SK&ceid=SK:sk"),
]

OUT_PATH = Path(__file__).parent / "raw_feeds.json"


def fetch_all() -> list[dict]:
    items = []
    for source, lang, url in FEEDS:
        print(f"fetching {source} <- {url}", flush=True)
        parsed = feedparser.parse(url, request_headers={"User-Agent": "Mozilla/5.0"})
        if getattr(parsed, "bozo", False) and not parsed.entries:
            print(f"  WARNING: {source} failed to parse: {parsed.get('bozo_exception')}", flush=True)
            continue
        for e in parsed.entries:
            title = e.get("title", "").strip()
            summary = (e.get("summary") or e.get("description") or "").strip()
            link = e.get("link", "")
            published = e.get("published", "") or e.get("pubDate", "")
            struct = e.get("published_parsed") or e.get("updated_parsed")
            published_iso = None
            if struct:
                import calendar

                published_iso = datetime.fromtimestamp(calendar.timegm(struct), tz=timezone.utc).isoformat()
            items.append({
                "source": source,
                "language": lang,
                "title": title,
                "summary": summary,
                "link": link,
                "published_raw": published,
                "published_iso": published_iso,
                "fetched_at": datetime.now(timezone.utc).isoformat(),
            })
        print(f"  {len(parsed.entries)} item(s)", flush=True)
    return items


def main() -> None:
    items = fetch_all()
    OUT_PATH.write_text(json.dumps(items, ensure_ascii=False, indent=2))
    print(f"\nwrote {len(items)} total items to {OUT_PATH}")
    from collections import Counter
    by_source = Counter(i["source"] for i in items)
    for src, n in by_source.items():
        print(f"  {src}: {n}")


if __name__ == "__main__":
    main()
