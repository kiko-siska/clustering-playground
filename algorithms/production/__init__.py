"""Verbatim copies of production's dedup/clustering decision logic.

Every function in this package is copied character-for-character (same name,
same signature, same body, same constants) from the corresponding file in
api/ingestion/deduplication/ and api/clusters/service.py — NOT reimplemented
or paraphrased. The only things NOT copied are the parts that require a live
AsyncSession/Postgres connection (the SQL queries that fetch candidate
clusters); those are swapped for plain Python loops over the in-memory
dataset loaded from data/articles.json, but the DECISION logic itself
(thresholds, comparisons, control flow) is identical.

This means: if you tune a threshold or tweak a comparison here and it works
better, you can select that exact block and paste it directly over the
matching block in the production file — same name, same shape, no
translation needed. Each file below states its exact source path.
"""
