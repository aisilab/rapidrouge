# Copyright 2026 William Brach.
# Portions derived from google-research/rouge_score (Apache License 2.0).
"""A library for tokenizing text.

This reproduces ``rouge_score.tokenize`` exactly, so the default tokenizer
returns the same tokens as ``rouge_score``'s default tokenizer.
"""

from __future__ import annotations

import re

# Pre-compile regexes that are used often.
NON_ALPHANUM_PATTERN = r"[^a-z0-9]+"
NON_ALPHANUM_RE = re.compile(NON_ALPHANUM_PATTERN)
SPACES_PATTERN = r"\s+"
SPACES_RE = re.compile(SPACES_PATTERN)
VALID_TOKEN_PATTERN = r"^[a-z0-9]+$"
VALID_TOKEN_RE = re.compile(VALID_TOKEN_PATTERN)

# The reference replaces every run of non-[a-z0-9] characters with a space,
# splits on whitespace runs and drops tokens that are not [a-z0-9]+. The
# survivors are exactly the maximal [a-z0-9]+ runs, which one findall returns.
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _ensure_str(s):
    """Mirror ``six.ensure_str``: decode bytes as UTF-8 so byte inputs behave
    exactly like ``rouge_score`` (which wraps these call sites in six.ensure_str)
    instead of raising."""
    return s.decode("utf-8") if isinstance(s, bytes) else s


def _raw_tokens(text):
    """Lowercased [a-z0-9]+ tokens of ``text``, before any stemming."""
    # Lowercase BEFORE decoding bytes, like the reference: bytes.lower() is
    # ASCII-only, and the order is observable for e.g. the Kelvin sign.
    lowered = text.lower()
    decoded = _ensure_str(lowered)
    return _TOKEN_RE.findall(decoded)


def _stem_tokens(tokens, stem):
    """Stem tokens longer than 3 characters, then drop invalid results."""
    tokens = [_ensure_str(stem(x)) if len(x) > 3 else x for x in tokens]
    return [x for x in tokens if VALID_TOKEN_RE.match(x)]


def tokenize(text, stemmer):
    """Tokenize input text into a list of tokens.

    This approach aims to replicate the approach taken by Chin-Yew Lin in the
    original ROUGE implementation (and matches ``rouge_score.tokenize.tokenize``).

    Args:
        text: A text blob to tokenize.
        stemmer: An optional stemmer (object exposing ``.stem(token) -> str``).

    Returns:
        A list of string tokens extracted from input text.
    """
    tokens = _raw_tokens(text)
    if stemmer:
        # Only stem words more than 3 characters long.
        tokens = _stem_tokens(tokens, stemmer.stem)
    return tokens
