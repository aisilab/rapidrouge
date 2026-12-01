"""DREAM 3 — constant factors left in the ROUGE-L (length-only) kernel.

a) Lazy masking. Hyyrö's ``& all_ones`` only removes carry-outs above bit n,
   and bits >= n never flow back down (carries go up, masks have no bit >= n).
   Each step adds at most one stray bit, so masking once per 64 steps is
   enough: 5 big-int ops per step become 4.
b) ``if carry`` skip: when every occurrence of the token is already "used"
   (row bit clear) the step is the identity.
c) Match masks without big-int ops. ``mask | bit; bit <<= 1`` is two big-int
   ops per token, O(M^2 / w) in total. Setting bits in one bytearray per token
   type avoids them but allocates M/8 bytes per type: O(M + V*M/8) for V types.
d) Common prefix/suffix stripping (what rapidfuzz does first): matched affixes
   are always part of some LCS.

Measured: NOT worth it. All four together change ROUGE-L by -7% to +7%
depending on length (64 to 35k tokens). The bytearray masks alone only win
past about 16k tokens of prose and are about 4x slower when every token is its
own type. The shipped kernel is at the pure-Python floor: 4 bit-vector
operations per token is the best known (Hyyrö 2004), and the sweep is bound by
big-int digit work.
"""
from __future__ import annotations

import random

from _common import best_of, pairs_for

from rapidrouge import _pure, rouge_scorer

_BITS = (1, 2, 4, 8, 16, 32, 64, 128)


def match_masks_bytearray(seq):
    nbytes = (len(seq) + 7) >> 3
    arrays: dict = {}
    get = arrays.get
    for i, token in enumerate(seq):
        arr = get(token)
        if arr is None:
            arr = arrays[token] = bytearray(nbytes)
        arr[i >> 3] |= _BITS[i & 7]
    from_bytes = int.from_bytes
    return {t: from_bytes(a, "little") for t, a in arrays.items()}


def lcs_length_v2(a, b, *, lazy=True, skip=True, bytearray_masks=True, affix=True):
    if not a or not b:
        return 0
    base = 0
    if affix:
        lo = 0
        for x, y in zip(a, b):
            if x != y:
                break
            lo += 1
        if lo:
            a, b = a[lo:], b[lo:]
            if not a or not b:
                return lo
        hi = 0
        for x, y in zip(reversed(a), reversed(b)):
            if x != y:
                break
            hi += 1
        if hi:
            a, b = a[:-hi], b[:-hi]
        base = lo + hi
        if not a or not b:
            return base
    common = set(a).intersection(b)
    if not common:
        return base
    a = [t for t in a if t in common]
    b = [t for t in b if t in common]
    shorter, longer = (a, b) if len(a) <= len(b) else (b, a)
    n = len(shorter)
    build = match_masks_bytearray if (bytearray_masks and n > 2048) else _pure.match_masks
    shorter_masks = build(shorter)
    masks = list(map(shorter_masks.__getitem__, longer))
    all_ones = (1 << n) - 1
    row = all_ones
    if lazy:
        for at in range(0, len(masks), 64):
            if skip:
                for m in masks[at:at + 64]:
                    carry = row & m
                    if carry:
                        row = (row + carry) | (row - carry)
            else:
                for m in masks[at:at + 64]:
                    carry = row & m
                    row = (row + carry) | (row - carry)
            row &= all_ones
    else:
        for m in masks:
            carry = row & m
            row = ((row + carry) | (row - carry)) & all_ones
    return base + n - row.bit_count()


if __name__ == "__main__":
    rng = random.Random(11)
    for i in range(100000):
        alphabet = "ab" if i % 3 == 0 else "abcdefgh"
        max_len = 150 if i % 50 == 0 else 20
        a = [rng.choice(alphabet) for _ in range(rng.randint(0, max_len))]
        b = [rng.choice(alphabet) for _ in range(rng.randint(0, max_len))]
        assert lcs_length_v2(a, b) == _pure._lcs_length_dp(a, b), (a, b)
    for _ in range(40):  # > 2048 tokens: bytearray masks, many lazy-mask chunks
        a = [rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2100, 5000))]
        b = [rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(2100, 5000))]
        assert lcs_length_v2(a, b) == _pure.lcs_length(a, b)
        assert match_masks_bytearray(a) == _pure.match_masks(a)
    print("lcs_length_v2 parity OK")

    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    print(f"{'tokens':>7} {'current':>11} {'lazy mask':>11} {'+skip':>11} {'+bytearr.':>12}"
          f" {'+affix':>11} {'total x':>8} | {'masks now':>10} {'bytearray':>11}")
    for n in (64, 256, 1024, 4096, 16384, 35000):
        pairs = pairs_for(n)
        toks = [(tok(t), tok(p)) for t, p in pairs]
        k = len(pairs)
        us = lambda s: s / k * 1e6  # noqa: E731
        variants = [
            lambda a, b: _pure.lcs_length(a, b),
            lambda a, b: lcs_length_v2(a, b, skip=False, bytearray_masks=False, affix=False),
            lambda a, b: lcs_length_v2(a, b, bytearray_masks=False, affix=False),
            lambda a, b: lcs_length_v2(a, b, affix=False),
            lambda a, b: lcs_length_v2(a, b),
        ]
        want = [variants[0](a, b) for a, b in toks]
        times = []
        for fn in variants:
            assert [fn(a, b) for a, b in toks] == want
            seconds = best_of(lambda fn=fn: [fn(a, b) for a, b in toks], 0.6)
            times.append(us(seconds))
        m_now = us(best_of(lambda: [_pure.match_masks(a) for a, _ in toks], 0.3))
        m_arr = us(best_of(lambda: [match_masks_bytearray(a) for a, _ in toks], 0.3))
        print(f"{n:7} " + " ".join(f"{t:9.1f}us" for t in times[:3]) + f" {times[3]:10.1f}us"
              f" {times[4]:9.1f}us {times[0] / times[4]:8.2f} | {m_now:8.1f}us {m_arr:9.1f}us",
              flush=True)

    # Worst case for the bytearray builder: every token is its own type (V = M).
    for n in (4096, 16384):
        distinct = list(range(n))
        assert match_masks_bytearray(distinct) == _pure.match_masks(distinct)
        m_now = best_of(lambda: _pure.match_masks(distinct), 0.3) * 1e6
        m_arr = best_of(lambda: match_masks_bytearray(distinct), 0.3) * 1e6
        print(f"{n:7} all-distinct tokens: masks now {m_now:8.1f}us   bytearray {m_arr:9.1f}us"
              f"   ({m_arr / m_now:.1f}x slower)")
