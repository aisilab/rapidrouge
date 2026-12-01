"""DREAM 10 — blocked lanes: trade Python steps for mask memory, exactly.

The lane kernel's memory is its match masks: one per token type, as wide as the
whole reference, O(V * M / 8) bytes. But the union-LCS of one reference
sentence does not depend on the other reference sentences, and the final count
only needs, per token type, HOW MANY reference positions are in the union. Both
facts are additive over any partition of the reference sentences:

    hits = sum over types t of  min( sum over blocks of popcount(union_b & mask_b[t]),
                                     count_candidate[t] )

So the reference can be cut into blocks of about ``block_tokens`` tokens, each
with its own small register and masks. Masks then cost V_block * block / 8 per
block, and Zipf's law keeps V_block far below V. The price is one sweep of the
candidate per block.

Measured (README corpus, prediction by line; identical results asserted, and
30065 random sentence sets at three block sizes agree with rouge_score):

    tokens   kernel                 time      peak memory
     16384   shipped                1963 ms     0.3 MB
             lanes, one register     133 ms     9.2 MB
             lanes, 4096 blocks      143 ms     1.0 MB
     35000   shipped                8878 ms     0.4 MB
             lanes, one register     543 ms    32.2 MB
             lanes, 4096 blocks      592 ms     1.1 MB
             lanes, 1024 blocks      745 ms     0.3 MB

About 9% slower with 4096-token blocks, for 29x less memory at 35000 tokens.
A reference that is ONE sentence cannot be cut: it stays one block.
"""
from __future__ import annotations

import collections
import random
import sys
import time
import tracemalloc
from itertools import chain

import lanes
from _common import pairs_for
from rouge_score import rouge_scorer as rs

from rapidrouge import rouge_scorer, scoring


def union_hits_blocked(ref_sent, can_sent, block_tokens=4096, column_bytes=lanes._COLUMN_BYTES):
    """Clipped union-LCS hit count with the reference lanes cut into blocks."""
    blocks = []
    block: list = []
    size = 0
    for r in ref_sent:
        if size and size + len(r) > block_tokens:
            blocks.append(block)
            block, size = [], 0
        block.append(r)
        size += len(r)
    if block:
        blocks.append(block)

    in_union: collections.Counter = collections.Counter()
    for block in blocks:
        rev_masks: dict = {}
        union = lanes._union_mask(lanes._layout(block), can_sent, rev_masks, column_bytes)
        for token, m_rev in rev_masks.items():
            count = (union & m_rev).bit_count()
            if count:
                in_union[token] += count

    counts_c = collections.Counter(chain.from_iterable(can_sent))
    return sum(min(count, counts_c[token]) for token, count in in_union.items())


def _score(hits, m, n):
    precision, recall = hits / n, hits / m
    return scoring.Score(precision, recall, scoring.fmeasure(precision, recall))


def parity(trials=40000):
    rng = random.Random(33)
    reached = several = 0
    for i in range(trials):
        alphabet = "ab" if i % 3 == 0 else ("abcde" if i % 3 == 1 else "abcdefghijklmnop")
        refs = [[rng.choice(alphabet) for _ in range(rng.randint(0, 14 if i % 5 else 40))]
                for _ in range(rng.randint(0, 8))]
        cans = [[rng.choice(alphabet) for _ in range(rng.randint(0, 14 if i % 7 else 40))]
                for _ in range(rng.randint(0, 6))]
        m = sum(map(len, refs))
        n = sum(map(len, cans))
        if not m or not n:
            continue
        reached += 1
        want = rs._summary_level_lcs(refs, cans)
        for block_tokens in (1, rng.choice([2, 5, 13, 30]), 10**9):
            got = _score(union_hits_blocked(refs, cans, block_tokens), m, n)
            assert got == want, (block_tokens, refs, cans, got, want)
        several += sum(1 for r in refs if r) > 1
    assert several > reached // 2
    print(f"parity OK on {reached} random sentence sets x 3 block sizes"
          f" ({several} sets with more than one block at block_tokens=1)")


def _peak_mb(run):
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak / 1e6


def timing():
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    print(f"{'tokens':>7} {'kernel':>22} {'blocks':>7} {'time':>10} {'peak':>9}")
    for n in (4096, 16384, 35000):
        target, prediction = pairs_for(n)[0]
        refs = [tok(s) for s in target.split("\n") if s]
        cans = [tok(s) for s in prediction.split("\n") if s]
        m = sum(map(len, refs))
        rows = [("shipped", None, lambda: rouge_scorer._summary_level_lcs(refs, cans)),  # noqa: B023
                ("lanes, one register", 1, lambda: lanes.summary_level_lcs(refs, cans))]  # noqa: B023
        for block_tokens in (16384, 4096, 1024):
            if block_tokens < m:
                rows.append((f"lanes, {block_tokens}-token blocks", -(-m // block_tokens),
                             lambda b=block_tokens: lanes.summary_level_lcs(  # noqa: B023
                                 refs, cans, lambda r, c: union_hits_blocked(r, c, b))))  # noqa: B023
        want = None
        for name, blocks, run in rows:
            start = time.perf_counter()
            got = run()
            seconds = time.perf_counter() - start
            want = got if want is None else want
            assert got == want, name
            peak = _peak_mb(run)
            print(f"{n:7} {name:>22} {blocks or '':>7} {seconds * 1e3:8.1f}ms {peak:7.1f}MB",
                  flush=True)


if __name__ == "__main__":
    sections = sys.argv[1:] or ["parity", "timing"]
    if "parity" in sections:
        parity()
    if "timing" in sections:
        timing()
