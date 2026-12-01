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
# comfortably; past the bound the memo starts over. Only tokens of at most
# _STEM_CACHE_MAX_LEN characters (enough for a sha256 hex digest) are
# memoized, so a full memo holds at most about 20 MB. Longer tokens (e.g.
# base64 blobs, DNA strings) are stemmed on every call.
#
# Threads can share one tokenizer, also without the GIL. The memo dict only
# gets new keys, and an overflow replaces the dict instead of clearing it, so
# a thread always finds the stems it checked for. Threads that add stems at
# the same time can each pass the size check first, so n threads can fill one
# memo to at most n * _STEM_CACHE_MAX entries.
_STEM_CACHE_MAX = 1 << 16
_STEM_CACHE_MAX_LEN = 64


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

    def tokenize(self, text):
        tokens = tokenize._raw_tokens(text)
        stemmer = self._stemmer
        if not stemmer:
            return tokens

        # The stem memo maps token -> final token, or None when the stem fails
        # the validity check. Porter stemming is a pure function of the token
        # and dominates tokenization time, while text vocabularies are small
        # and repetitive. The memo is created here, not in __init__, so that a
        # subclass which does not call super().__init__() still works. It
        # records its stemmer: if self._stemmer changes, a new memo starts.
        memo = getattr(self, "_stem_memo", None)
        if memo is None or memo[0] is not stemmer:
            memo = self._stem_memo = (stemmer, {})
        cache = memo[1]

        unique = set(tokens)
        missing = [x for x in unique if len(x) > 3 and x not in cache]
        lookup = cache
        once = None  # stems of tokens too long for the memo, for this call only
        if missing:
            valid = tokenize.VALID_TOKEN_RE.match
            new = {}
            for token in missing:
                stem = tokenize._ensure_str(stemmer.stem(token))
                new[token] = stem if valid(stem) else None
            if max(map(len, new)) > _STEM_CACHE_MAX_LEN:
                once = {x: s for x, s in new.items() if len(x) > _STEM_CACHE_MAX_LEN}
                new = {x: s for x, s in new.items() if len(x) <= _STEM_CACHE_MAX_LEN}
            if len(cache) + len(new) <= _STEM_CACHE_MAX:
                cache.update(new)
            else:
                # The memo is full. Use this text's stems for this call, and
                # keep them as the new memo if they fit in it.
                lookup = {
                    x: new[x] if x in new else cache[x]
                    for x in unique
                    if 3 < len(x) <= _STEM_CACHE_MAX_LEN
                }
                if len(lookup) <= _STEM_CACHE_MAX:
                    # Start a fresh dict instead of clear(): another thread
                    # may still be reading the old one.
                    self._stem_memo = (stemmer, lookup)

        # Same as tokenize.tokenize(text, stemmer): only tokens longer than 3
        # characters are stemmed, and stems that are not [a-z0-9]+ are dropped.
        if once:
            tokens = [x if len(x) <= 3 else once[x] if x in once else lookup[x] for x in tokens]
        else:
            tokens = [lookup[x] if len(x) > 3 else x for x in tokens]
        if None in tokens:
            tokens = [x for x in tokens if x is not None]
        return tokens

    def __getstate__(self):
        # Do not ship the memo when a scorer is pickled (e.g. to worker
        # processes). tokenize() creates a new one when it is needed.
        state = self.__dict__.copy()
        state.pop("_stem_memo", None)
        return state
