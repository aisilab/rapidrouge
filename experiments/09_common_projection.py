"""DREAM 9 — the union-LCS walk only sees the vocabulary both texts share.

One observation gives two exact reductions of the rougeLsum DP: a row or a
column that can never match is a copy of its neighbour.

1. Rows. A reference token that occurs nowhere in the candidate never matches.
   Its DP row equals the row above it, and the walk back always goes straight
   up through it. Dropping those tokens from the lane layout changes no hit.
   Lanes and match masks shrink to the shared vocabulary.
2. Columns. A candidate token that occurs nowhere in the reference leaves the
   DP column unchanged. In the walk back it only lifts every cursor to the
   first row whose V bit is clear, and a run of such tokens does that once
   (the lift is idempotent). The matching column that follows in the walk then
   stops exactly there. So a whole run folds into ONE bit on the matching
   token before it: that step uses ``passable = V`` instead of ``V & ~M``.

The DP shrinks from N x M to N' x M', where N' and M' count the tokens each
side shares with the other. Both kernels below return what ``rouge_score``
returns; only the size of the problem changes.

Measured: exact (60000 random sentence sets, most with tokens that only one
side has), but worth little. Zipf text keeps most tokens on both sides once a
document grows: 87-97% of the rows survive on the README corpus (rouge1 0.82)
and 64-93% on a lower-overlap corpus (rouge1 0.60). Speed against the plain
lane kernel: 0.97-1.06x on the first, 0.96-1.26x on the second (the projection
itself costs about what it saves at 64 tokens). Peak memory is 11-37% lower
from 4096 tokens up. Not a win on its own; 10_blocked_lanes.py is the better
answer to the memory cost.
"""
from __future__ import annotations

import collections
import random
import sys
import time
import tracemalloc
from itertools import chain, groupby, repeat
from math import isqrt

import lanes
from _common import _sentence, _vocab, best_of, pairs_for
from rouge_score import rouge_scorer as rs

from rapidrouge import rouge_scorer, scoring

_REV8 = lanes._REV8


def union_hits_common(ref_sent, can_sent, column_bytes=lanes._COLUMN_BYTES):
    """Clipped union-LCS hit count, on the shared-vocabulary projection of both texts."""
    counts_c = collections.Counter(chain.from_iterable(can_sent))
    in_candidate = counts_c.__contains__

    # 1. Rows: lanes hold only the reference tokens that the candidate has.
    masks: dict = {}
    get = masks.get
    bit = 1
    guards = 0
    starts = 0
    for r in ref_sent:
        first = bit
        for token in filter(in_candidate, r):
            masks[token] = get(token, 0) | bit
            bit <<= 1
        if bit != first:
            starts |= bit >> 1
            guards |= bit
            bit <<= 1
    if not masks:
        return 0
    layout_bits = bit.bit_length() - 1  # `bit` is the first position above the layout
    nbytes = (layout_bits + 7) // 8
    lane = (bit - 1) ^ guards
    from_bytes = int.from_bytes

    def rev(x):
        return from_bytes(x.to_bytes(nbytes, "little").translate(_REV8), "big")

    lane_rev = rev(lane)
    start_rev = rev(starts)
    rev_masks: dict = {}
    in_reference = masks.__contains__
    lookup = masks.__getitem__

    def sweep(row, tokens):
        columns = []
        append = columns.append
        for matches in map(lookup, tokens):  # every kept token matches somewhere
            carry = row & matches
            row = ((row + carry) | (row - carry)) & lane
            append(row)
        return columns

    def walk(tokens, columns, gaps, cursors):
        found = 0
        for token, row, gap in zip(reversed(tokens), reversed(columns), gaps):
            v_rev = rev(row)
            m_rev = rev_masks.get(token)
            if m_rev is None:
                m_rev = rev_masks[token] = rev(masks[token])
            # 2. Columns: a folded run of never-matching tokens lifts the
            #    cursor past match rows too; without one, a match row stops it.
            passable = v_rev if gap else v_rev & ~m_rev
            stops = (passable + cursors) & (lane_rev ^ passable)
            hits = stops & m_rev
            found |= hits
            cursors = stops + hits
            if not cursors:
                break
        return cursors, found

    union = 0
    for c in can_sent:
        tokens = list(filter(in_reference, c))
        n = len(tokens)
        if not n:
            continue
        if n == len(c):
            gaps = None
        else:
            # gaps[k]: never-matching tokens follow kept token k in the text.
            # A run before the first kept token is walked last and hits nothing.
            gaps = []
            for kept, group in groupby(c, in_reference):
                if kept:
                    run_length = len(list(group))
                    gaps.extend(repeat(False, run_length))
                elif gaps:
                    gaps[-1] = True

        if n * nbytes <= column_bytes:
            columns = sweep(lane, tokens)
            flags = reversed(gaps) if gaps else repeat(False)
            _, found = walk(tokens, columns, flags, start_rev)
            union |= found
            continue

        # Long sentence: checkpoints, as in lanes._union_mask.
        step = isqrt(n) + 1
        checkpoints = []
        row = lane
        for at in range(0, n, step):
            checkpoints.append(row)
            columns = sweep(row, tokens[at:at + step])
            row = columns[-1]
        cursors = start_rev
        at = (len(checkpoints) - 1) * step
        while True:
            flags = reversed(gaps[at:at + step]) if gaps else repeat(False)
            cursors, found = walk(tokens[at:at + step], columns, flags, cursors)
            union |= found
            if not cursors or not at:
                break
            at -= step
            columns = sweep(checkpoints[at // step], tokens[at:at + step])

    total = 0
    for token, m_rev in rev_masks.items():
        in_union = (union & m_rev).bit_count()
        if in_union:
            limit = counts_c[token]
            total += in_union if in_union < limit else limit
    return total


# --------------------------------------------------------------------------- checks
def _score(hits, m, n):
    precision = hits / n
    recall = hits / m
    fmeasure = scoring.fmeasure(precision, recall)
    return scoring.Score(precision, recall, fmeasure)


def parity(trials=60000):
    """Against rouge_score, with tokens that only one side has (the new paths)."""
    rng = random.Random(21)
    shared = "abcdefgh"
    reached = rows_dropped = gaps_folded = checkpointed = 0
    for i in range(trials):
        common = shared[:rng.choice([1, 2, 4, 8])]
        ref_alphabet = common + "XYZ" * (i % 3)  # reference-only tokens, more or fewer
        can_alphabet = common + "123" * (i % 4)  # candidate-only tokens
        ref_max_len = 14 if i % 5 else 40
        can_max_len = 14 if i % 7 else 40
        refs = [[rng.choice(ref_alphabet) for _ in range(rng.randint(0, ref_max_len))]
                for _ in range(rng.randint(0, 6))]
        cans = [[rng.choice(can_alphabet) for _ in range(rng.randint(0, can_max_len))]
                for _ in range(rng.randint(0, 6))]
        want = rs._summary_level_lcs(refs, cans)
        assert lanes.summary_level_lcs(refs, cans, union_hits_common) == want, (refs, cans)
        m = sum(map(len, refs))
        n = sum(map(len, cans))
        if not m or not n:
            continue
        reached += 1
        can_vocab = set(chain.from_iterable(cans))
        ref_vocab = set(chain.from_iterable(refs))
        rows_dropped += any(t not in can_vocab for t in chain.from_iterable(refs))
        gaps_folded += any(t not in ref_vocab for t in chain.from_iterable(cans))
        for budget in (0, rng.choice([1, 2, 5, 9, 30])):  # every / some sentences by segments
            hits = union_hits_common(refs, cans, column_bytes=budget)
            got = _score(hits, m, n)
            assert got == want, (budget, refs, cans, got, want)
            checkpointed += 1
        hits = union_hits_common(refs, cans)
        got = _score(hits, m, n)
        assert got == want, (refs, cans, got, want)
    assert rows_dropped > reached // 4 and gaps_folded > reached // 4, (rows_dropped, gaps_folded)
    print(f"parity OK on {trials} random sentence sets; kernel called directly on {reached}"
          f" ({rows_dropped} with reference-only tokens, {gaps_folded} with candidate-only"
          f" tokens, {checkpointed} calls with a forced column budget)")


def make_pair_abstractive(n_tokens, seed, keep=0.5):
    """Like ``_common.make_pair``, but the prediction shares far fewer words.

    The README corpus perturbs a copy of the reference (rouge1 near 0.8).
    System summaries score rouge1 around 0.4: this prediction keeps a reference
    word with probability ``keep``, replaces the rest with other Zipf words,
    skips some reference sentences and adds unrelated ones.
    """
    rng = random.Random(seed)
    vocab = _vocab()
    words, weights = vocab
    sents, count = [], 0
    while count < n_tokens:
        s = _sentence(rng, vocab)
        sents.append(s)
        count += len(s.split())
    out = []
    for line in sents:
        if rng.random() < 0.3:
            continue
        toks = [t if rng.random() < keep else rng.choices(words, weights=weights)[0]
                for t in line.split()]
        out.append(" ".join(toks))
        if rng.random() < 0.3:
            out.append(_sentence(rng, vocab))
    return "\n".join(sents), "\n".join(out)


def _peak_mb(run):
    tracemalloc.start()
    run()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return peak / 1e6


def timing():
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    r1 = rs.RougeScorer(["rouge1"])
    corpora = (
        ("README corpus (perturbed copy)", pairs_for),
        ("abstractive corpus", lambda n: [make_pair_abstractive(n, seed)
                                          for seed in range(max(1, 2048 // n))]),
    )
    for name, make in corpora:
        sample = make(256)
        f1 = sum(r1.score(t, p)["rouge1"].fmeasure for t, p in sample) / len(sample)
        print(f"--- {name}: rouge1 F = {f1:.2f}")
        print(f"{'tokens':>7} {'shape':>9} {'kept rows':>10} {'kept cols':>10} {'shipped':>12}"
              f" {'lanes':>12} {'projected':>12} {'vs lanes':>9} {'vs shipped':>11}"
              f" {'peak lanes':>11} {'peak proj.':>11}")
        for n in (64, 256, 1024, 4096, 16384, 35000):
            pairs = make(n)
            by_line = []
            for t, p in pairs:
                ref_sents = [tok(s) for s in t.split("\n") if s]
                can_sents = [tok(s) for s in p.split("\n") if s]
                by_line.append((ref_sents, can_sents))
            shapes = [("by line", by_line)]
            if n in (1024, 4096):
                ref_on_one_line = []
                for a, b in by_line:
                    flat_ref = [x for s in a for x in s]
                    ref_on_one_line.append(([flat_ref], b))
                shapes.append(("ref 1 line", ref_on_one_line))
            for shape, sents in shapes:
                want = [rouge_scorer._summary_level_lcs(a, b) for a, b in sents]
                assert want == [lanes.summary_level_lcs(a, b) for a, b in sents]
                assert want == [lanes.summary_level_lcs(a, b, union_hits_common) for a, b in sents]
                budget = 0.5 if n <= 4096 else 0.0
                us = lambda s: s / len(pairs) * 1e6  # noqa: E731
                cur = us(best_of(lambda: [rouge_scorer._summary_level_lcs(a, b)  # noqa: B023
                                          for a, b in sents], budget))  # noqa: B023
                old = us(best_of(lambda: [lanes.summary_level_lcs(a, b)
                                          for a, b in sents], budget))  # noqa: B023
                new = us(best_of(lambda: [lanes.summary_level_lcs(a, b, union_hits_common)
                                          for a, b in sents], budget))  # noqa: B023
                a, b = sents[0]
                can_vocab = set(chain.from_iterable(b))
                ref_vocab = set(chain.from_iterable(a))
                rows = sum(t in can_vocab for t in chain.from_iterable(a)) / sum(map(len, a))
                cols = sum(t in ref_vocab for t in chain.from_iterable(b)) / sum(map(len, b))
                if n >= 4096:
                    p_old = _peak_mb(lambda: lanes.summary_level_lcs(a, b))  # noqa: B023
                    p_old = f"{p_old:9.1f}MB"
                    p_new = _peak_mb(lambda: lanes.summary_level_lcs(a, b, union_hits_common))  # noqa: B023
                    p_new = f"{p_new:9.1f}MB"
                else:
                    p_old = p_new = ""
                print(f"{n:7} {shape:>9} {rows:10.0%} {cols:10.0%} {cur:10.1f}us {old:10.1f}us"
                      f" {new:10.1f}us {old / new:8.2f}x {cur / new:10.1f}x {p_old:>11}"
                      f" {p_new:>11}", flush=True)


if __name__ == "__main__":
    start = time.perf_counter()
    sections = sys.argv[1:] or ["parity", "timing"]
    if "parity" in sections:
        parity()
    if "timing" in sections:
        timing()
    print(f"({time.perf_counter() - start:.0f} s)")
