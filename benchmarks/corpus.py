"""The synthetic corpus behind every benchmark and experiment in this repo.

A reference is newline-separated sentences of 8-30 Zipf-distributed dictionary
words. The prediction is a perturbed copy of the reference: dropped and swapped
words, dropped sentences and a few inserted ones.

The words come from /usr/share/dict/words (macOS has it; on Debian or Ubuntu
install the `wamerican` package). Everything is seeded, so the same word file
gives the same documents.
"""

from __future__ import annotations

import functools
import random

WORDS_FILE = "/usr/share/dict/words"


@functools.cache
def _vocab():
    try:
        with open(WORDS_FILE) as f:
            words = [w.strip() for w in f if w.strip()]
    except FileNotFoundError:
        raise SystemExit(f"The benchmark corpus needs {WORDS_FILE} "
                         "(Debian/Ubuntu: apt install wamerican).") from None
    random.Random(1234).shuffle(words)
    words = words[:20000]
    weights = [1.0 / (k**1.1) for k in range(1, len(words) + 1)]
    return words, weights


def _sentence(rng, vocab, lo=8, hi=30):
    words, weights = vocab
    n_words = rng.randint(lo, hi)
    chosen = rng.choices(words, weights=weights, k=n_words)
    s = " ".join(chosen)
    capitalized = s[0].upper() + s[1:]
    ending = rng.choice([".", ".", ".", "!", "?"])
    return capitalized + ending


def make_pair(n_tokens, seed):
    """(reference, prediction) texts of about ``n_tokens`` tokens each."""
    rng = random.Random(seed)
    vocab = _vocab()
    sents, count = [], 0
    while count < n_tokens:
        s = _sentence(rng, vocab)
        sents.append(s)
        count += len(s.split())
    reference = "\n".join(sents)
    out = []
    for line in sents:
        if rng.random() < 0.15:
            continue
        toks = [t for t in line.split() if rng.random() > 0.15]
        for i in range(len(toks) - 1):
            if rng.random() < 0.1:
                toks[i], toks[i + 1] = toks[i + 1], toks[i]
        out.append(" ".join(toks))
        if rng.random() < 0.1:
            out.append(_sentence(rng, vocab))
    return reference, "\n".join(out)
