"""Experimental text-normalization layers — NOT part of algorithms/production/.

Each layer is its own file and does exactly one transformation, composed in
order by pipeline.py:

  Layer 1  lemmatize.py   raw text        -> lemma tokens
  Layer 2  stopwords.py   lemma tokens    -> lemma tokens, stopwords removed

This is an alternative to algorithms/production/shingle.py's _normalize_title
(which lowercases + strips punctuation + removes stopwords on SURFACE forms,
no lemmatization). Nothing here is wired into algorithms/production/ or the
baseline cascade — see README's "Plugging a validated change back" before
treating a result from this pipeline as more than a playground experiment.
"""
from __future__ import annotations
