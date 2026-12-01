# Copyright 2026 William Brach.
# Portions derived from google-research/rouge_score (Apache License 2.0).
"""Tokenizer definitions, drop-in compatible with ``rouge_score.tokenizers``.

A ``RougeScorer`` can be instantiated with the tokenizers defined here. New
tokenizers can be defined by subclassing :class:`Tokenizer` and overriding
``tokenize()``.

The Porter stemmer (used when ``use_stemmer=True``) is imported lazily from
``nltk`` so that the common ``use_stemmer=False`` path keeps zero dependencies.
"""

from __future__ import annotations

import abc

from . import tokenize

# Upper bound on memoized stems per DefaultTokenizer. English vocabularies fit
# comfortably; past the bound the memo starts over (about 10-20 MB at the cap).
_STEM_CACHE_MAX = 1 << 16


class Tokenizer(abc.ABC):
    """Abstract base class for a tokenizer.

    Subclasses of Tokenizer must implement the ``tokenize()`` method.
    """

    @abc.abstractmethod
    def tokenize(self, text):
        raise NotImplementedError("Tokenizer must override tokenize() method")


class DefaultTokenizer(Tokenizer):
    """Default tokenizer; matches ``rouge_score``'s default tokenizer exactly."""

    def __init__(self, use_stemmer=False):
        """Constructor for DefaultTokenizer.

        Args:
            use_stemmer: bool; whether the Porter stemmer should be used to strip
                word suffixes to improve matching. Requires ``nltk`` (install the
                ``stemmer`` extra). When False, no third-party deps are needed.
        """
        if use_stemmer:
            # Lazy import: only stemming pulls in nltk, matching rouge_score's
            # PorterStemmer so results stay bit-identical.
            from nltk.stem import porter

            self._stemmer = porter.PorterStemmer()
        else:
            self._stemmer = None
        # token -> final token, or None when the stem fails the validity check.
        # Porter stemming is a pure function of the token and dominates
        # tokenization time, while text vocabularies are small and repetitive.
        self._stem_cache = {}

    def tokenize(self, text):
        tokens = tokenize._raw_tokens(text)
        stemmer = self._stemmer
        if not stemmer:
            return tokens

        cache = self._stem_cache
        unique = set(tokens)
        missing = [x for x in unique if len(x) > 3 and x not in cache]
        if missing and len(cache) + len(missing) > _STEM_CACHE_MAX:
            # Start a fresh dict instead of clear(): another thread may still be
            # reading the old one.
            cache = self._stem_cache = {}
            missing = [x for x in unique if len(x) > 3]
        valid = tokenize.VALID_TOKEN_RE.match
        for token in missing:
            stem = tokenize._ensure_str(stemmer.stem(token))
            cache[token] = stem if valid(stem) else None

        # Same as tokenize.tokenize(text, stemmer): only tokens longer than 3
        # characters are stemmed, and stems that are not [a-z0-9]+ are dropped.
        tokens = [cache[x] if len(x) > 3 else x for x in tokens]
        if None in tokens:
            tokens = [x for x in tokens if x is not None]
        return tokens

    def __getstate__(self):
        # Do not ship the memo when a scorer is pickled (e.g. to worker processes).
        state = self.__dict__.copy()
        state["_stem_cache"] = {}
        return state

    def __setstate__(self, state):
        state.setdefault("_stem_cache", {})
        self.__dict__.update(state)
