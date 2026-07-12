"""Layer 1: lemmatization — convert every word to its dictionary base form.

    "z auta"                            -> ["z", "auto"]
    "Bratislave" / "Bratislavu" / ...    -> "bratislava" (all the same lemma)

Critical for Slovak because of heavy case inflection: a naive stopword/
shingle comparison on surface forms treats "Bratislave" and "Bratislavu" as
unrelated tokens. Uses Stanza's Slovak UD model (trained on the Slovak
National Corpus treebank) — spaCy has no official Slovak model, so Stanza is
the correct tool here, not a spaCy Czech-as-proxy substitute.

This layer MUST run before stopword removal (layers/stopwords.py) — that
layer's Slovak stopword set is itself lemmatized so it can match what this
layer produces. Running stopword removal first, on raw surface forms, is the
old (pre-lemmatization) behavior; running it after lemmatizing but matching
against a surface-form list is worse than either (see stopwords.py).
"""
from __future__ import annotations

import stanza

_LANGUAGE = "sk"
_PROCESSORS = "tokenize,pos,lemma"

_pipeline: stanza.Pipeline | None = None


def _get_pipeline() -> stanza.Pipeline:
    global _pipeline
    if _pipeline is None:
        try:
            _pipeline = stanza.Pipeline(_LANGUAGE, processors=_PROCESSORS, verbose=False, use_gpu=False)
        except FileNotFoundError:
            stanza.download(_LANGUAGE, processors=_PROCESSORS, verbose=False)
            _pipeline = stanza.Pipeline(_LANGUAGE, processors=_PROCESSORS, verbose=False, use_gpu=False)
    return _pipeline


def lemmatize(text: str) -> list[str]:
    """Tokenize + lemmatize `text`, dropping punctuation tokens.

    Input is passed to Stanza un-lowercased (capitalization helps the tagger
    disambiguate proper nouns); output lemmas are lowercased for consistent
    downstream comparison, matching _normalize_title's convention.
    """
    if not text:
        return []
    doc = _get_pipeline()(text)
    tokens: list[str] = []
    for sentence in doc.sentences:
        for word in sentence.words:
            if word.upos == "PUNCT":
                continue
            lemma = word.lemma or word.text
            tokens.append(lemma.lower())
    return tokens
