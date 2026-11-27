"""Reusable text preprocessing for sentiment classification.

Design principle: clean the *noise* (HTML, URLs, odd whitespace) but keep the
*signal*. No stop-word removal and no stemming, so negations ("not", "never",
"no") and intensity words survive. Contractions such as "wasn't" are expanded
to "was not" so that the negation becomes an explicit token.
"""
from __future__ import annotations

import html
import re
import unicodedata

import config

_TAG_RE = re.compile(r"<[^>]*>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_NON_TEXT_RE = re.compile(r"[^a-z0-9'!? ]+")
_WS_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(config.TOKEN_PATTERN)

# Order matters: irregular forms first, then the generic "n't" rule.
_CONTRACTIONS = [
    (re.compile(r"\bwon't\b"), "will not"),
    (re.compile(r"\bcan't\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bain't\b"), "is not"),
    (re.compile(r"n't\b"), " not"),
]


def clean_text(text) -> str:
    """Return a normalised, lowercase version of ``text``.

    Steps: HTML tag removal -> HTML entity decoding -> Unicode normalisation ->
    lowercasing -> URL removal -> contraction expansion -> punctuation clean-up
    (keeps ``!``, ``?`` and in-word apostrophes) -> whitespace normalisation.

    Invalid input (``None``, NaN, non-string objects) returns an empty string
    instead of raising, so a DataFrame column can be cleaned in one call; callers
    that need strict validation (e.g. ``predict.py``) check for it explicitly.
    """
    if not isinstance(text, str):
        return ""
    text = _TAG_RE.sub(" ", text)                      # "<br />" -> " "
    text = html.unescape(text)                         # "&amp;" -> "&"
    text = unicodedata.normalize("NFKD", text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = text.replace("’", "'").lower()
    text = _URL_RE.sub(" ", text)
    for pattern, repl in _CONTRACTIONS:
        text = pattern.sub(repl, text)
    text = _NON_TEXT_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()


def tokenize(text) -> list[str]:
    """Clean ``text`` and split it into tokens (same rule the TF-IDF vectorizer uses)."""
    return _TOKEN_RE.findall(clean_text(text))
