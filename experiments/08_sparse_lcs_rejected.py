"""REJECTED — sparse LCS (Hunt-Szymanski) instead of the bit-parallel sweep.

Hunt-Szymanski computes the LCS as a longest increasing subsequence over the
matching position pairs: O((r + n) log n) for r matching pairs, which beats
O(n*m / w) when matches are rare. It is the same object seen sparsely: the
sorted threshold list is exactly the set of ZERO bits of Hyyrö's row.

Natural language is not sparse enough. r = n * m * sum(p_t^2), and on the
benchmark corpus that density is 3-4%, so each step replays hundreds of bisects
for the frequent words while the bit-parallel step handles all of them in one
addition.

Measured: the same speed at 64 tokens, 7.7x SLOWER at 1024, 22x at 4096, 34x at
16384. Kept as a negative result.
"""
from __future__ import annotations

from bisect import bisect_left

from _common import best_of, pairs_for

from rapidrouge import _pure, rouge_scorer


def lcs_hunt_szymanski(a, b):
    positions: dict = {}
    for i, token in enumerate(a):
        positions.setdefault(token, []).append(i)
    for where in positions.values():
        where.reverse()  # descending, so one b-token cannot chain with itself
    thresholds: list = []
    append = thresholds.append
    get = positions.get
    for token in b:
        for p in get(token, ()):
            k = bisect_left(thresholds, p)
            if k == len(thresholds):
                append(p)
            else:
                thresholds[k] = p
    return len(thresholds)


if __name__ == "__main__":
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    print(f"{'tokens':>7} {'match pairs':>12} {'density':>8} {'bit-parallel':>13}"
          f" {'Hunt-Szymanski':>15} {'slowdown':>9}")
    for n in (64, 1024, 4096, 16384):
        pairs = pairs_for(n)
        toks = [(tok(t), tok(p)) for t, p in pairs]
        sparse = [lcs_hunt_szymanski(a, b) for a, b in toks]
        bit_parallel = [_pure.lcs_length(a, b) for a, b in toks]
        assert sparse == bit_parallel
        a, b = toks[0]
        counts_b = {t: b.count(t) for t in set(b)}
        r = sum(counts_b.get(t, 0) for t in a)
        us = lambda s: s / len(toks) * 1e6  # noqa: E731
        fast = us(best_of(lambda: [_pure.lcs_length(x, y) for x, y in toks], 0.4))
        slow = us(best_of(lambda: [lcs_hunt_szymanski(x, y) for x, y in toks], 0.4, 20))
        density = r / (len(a) * len(b))
        slowdown = slow / fast
        print(f"{n:7} {r:12} {density:8.2%} {fast:11.1f}us {slow:13.1f}us"
              f" {slowdown:8.1f}x")
