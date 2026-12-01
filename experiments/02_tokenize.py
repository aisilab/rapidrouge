"""DREAM 2 — tokenization without the regex engine.

``[a-z0-9]+`` over lowercased text is a byte-class problem. For ASCII text one
256-entry ``bytes.translate`` table lowercases AND turns every separator into a
space in a single C pass; ``str.split()`` then cuts tokens in a tight C loop.
Non-ASCII text encodes with errors="replace" first ("?" is a separator anyway).
The only characters whose ``str.lower()`` yields ASCII alphanumerics are found
below by brute force; texts containing them take the regex path.

Stemming: a dict subclass with ``__missing__`` turns the memo into one C-level
``map(cache.__getitem__, tokens)`` (no per-text set()/missing pass). The memo
keeps the size bound of the shipped cache.

Measured: 2.7-3.2x faster than the regex tokenizer (ASCII and non-ASCII text),
2.7-2.8x faster stemmed tokenization with a warm memo; identical tokens on
200k random strings.
"""
from __future__ import annotations

import random
import re
import sys

from _common import best_of, pairs_for

from rapidrouge import tokenize, tokenizers

_TABLE = bytes(
    (b | 0x20) if 65 <= b <= 90 else (b if (48 <= b <= 57 or 97 <= b <= 122) else 32)
    for b in range(256)
)
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokens_regex(text):
    return _TOKEN_RE.findall(text.lower())


def tokens_translate(text):
    if text.isascii():
        raw = text.encode()
    elif "\u212a" in text or "\u0130" in text:  # Kelvin sign, dotted capital I
        return _TOKEN_RE.findall(text.lower())
    else:
        raw = text.encode("ascii", "replace")
    return raw.translate(_TABLE).decode("ascii").split()


class StemMemo(dict):
    """token -> stemmed token (or None when the stem is not [a-z0-9]+).

    Bounded like the shipped stem cache: it is emptied when it reaches
    ``tokenizers._STEM_CACHE_MAX`` entries. The check runs on misses only.
    """

    def __init__(self, stem, limit=tokenizers._STEM_CACHE_MAX):
        super().__init__()
        self._stem = stem
        self._limit = limit

    def __missing__(self, token):
        if len(token) > 3:
            stem = self._stem(token)
            value = stem if tokenize.VALID_TOKEN_RE.match(stem) else None
        else:
            value = token
        if len(self) >= self._limit:
            self.clear()
        self[token] = value
        return value


def stem_map(tokens, memo):
    tokens = list(map(memo.__getitem__, tokens))
    if None in tokens:
        tokens = [x for x in tokens if x is not None]
    return tokens


if __name__ == "__main__":
    # Which non-ASCII characters lowercase into [a-z0-9]? (brute force, all of Unicode)
    special = [hex(cp) for cp in range(128, sys.maxunicode + 1)
               if any(ch.isascii() and ch.isalnum() for ch in chr(cp).lower())]
    print("non-ASCII chars whose lower() contains ASCII alnum:", special)
    assert special == ["0x130", "0x212a"]

    # parity: random unicode soup + real-ish text
    rng = random.Random(3)
    soup = list("abcXYZ09 \n\t.,!?-'\"_") + ["K", "\u212a", "\u0130", "ß", "Σ", "é", "　", "—", "’",
                                               "\ud800", "😀", "Ａ", "１"]
    for _ in range(200000):
        text = "".join(rng.choice(soup) for _ in range(rng.randint(0, 40)))
        assert tokens_translate(text) == tokenize.tokenize(text, None), repr(text)
    print("tokenizer parity OK (200k random strings)")

    for n in (64, 1024):
        pairs = pairs_for(n)
        texts = [t for pair in pairs for t in pair]
        fancy = [t.replace(".", ".”").replace("a", "á", 1) for t in texts]  # non-ASCII variant
        for label, corpus in (("ascii", texts), ("non-ascii", fancy)):
            assert [tokens_translate(t) for t in corpus] == [tokens_regex(t) for t in corpus]
            a = best_of(lambda: [tokens_regex(t) for t in corpus]) / len(corpus) * 1e6
            b = best_of(lambda: [tokens_translate(t) for t in corpus]) / len(corpus) * 1e6
            print(f"n={n:5} {label:9}: regex {a:7.2f}us  translate+split {b:7.2f}us  x{a / b:.2f}")

        # stemmed, warm cache
        cur = tokenizers.DefaultTokenizer(use_stemmer=True)
        memo = StemMemo(cur._stemmer.stem)
        want = [cur.tokenize(t) for t in texts]
        assert [stem_map(tokens_translate(t), memo) for t in texts] == want
        a = best_of(lambda: [cur.tokenize(t) for t in texts]) / len(texts) * 1e6
        b = best_of(lambda: [stem_map(tokens_translate(t), memo) for t in texts]) / len(texts) * 1e6
        print(f"n={n:5} stemmed (warm): current {a:7.2f}us  translate+__missing__ memo {b:7.2f}us"
              f"  x{a / b:.2f}")

    # The memo stays bounded on an open vocabulary, and stays correct across resets.
    cur = tokenizers.DefaultTokenizer(use_stemmer=True)
    memo = StemMemo(cur._stemmer.stem, limit=1000)
    flood = [f"running{i}" for i in range(2500)] + ["running", "ponies", "cat"] * 50
    assert stem_map(flood, memo) == cur.tokenize(" ".join(flood))
    assert len(memo) <= 1000, len(memo)
    assert StemMemo(cur._stemmer.stem)._limit == tokenizers._STEM_CACHE_MAX
    print(f"stem memo bounded: {len(memo)} entries after {len(set(flood))} distinct tokens"
          f" (limit 1000; default {tokenizers._STEM_CACHE_MAX})")
