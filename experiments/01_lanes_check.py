"""Parity (vs rouge_score), timing and memory of the lane-packed ROUGE-Lsum kernels."""
from __future__ import annotations

import random
import sys
import time
import tracemalloc

import lanes
from _common import _vocab, best_of, pairs_for
from rouge_score import rouge_scorer as rs

from rapidrouge import rouge_scorer, scoring


def random_sents(rng, alphabet, max_sents, max_len):
    return [[rng.choice(alphabet) for _ in range(rng.randint(0, max_len))]
            for _ in range(rng.randint(0, max_sents))]


def _score(hits, m, n):
    precision, recall = hits / n, hits / m
    return scoring.Score(precision, recall, scoring.fmeasure(precision, recall))


def parity(trials=60000):
    rng = random.Random(7)
    reached = single = split = 0
    for i in range(trials):
        alphabet = "ab" if i % 3 == 0 else ("abcde" if i % 3 == 1 else "abcdefghijklmnop")
        refs = random_sents(rng, alphabet, 6, 14 if i % 5 else 40)
        cans = random_sents(rng, alphabet, 6, 14 if i % 7 else 40)
        want = rs._summary_level_lcs(refs, cans)

        # 1. The drop-in wrapper, with its early returns and its 1x1 shortcut.
        for kernel in (lanes.union_hits, lanes.union_hits_2d):
            got = lanes.summary_level_lcs(refs, cans, kernel)
            assert got == want, (kernel.__name__, refs, cans, got, want)

        # 2. The kernels themselves, on every set with tokens on both sides.
        #    That includes 1x1 sets, which the wrapper never sends to a kernel.
        m = sum(map(len, refs))
        n = sum(map(len, cans))
        if not m or not n:
            continue
        reached += 1
        single += len(refs) == 1 and len(cans) == 1
        nbytes = lanes._layout(refs)[3]
        block_bits = rng.choice([1, 64, 200])  # tiny blocks: several blocks, ragged lengths
        per_block = max(1, block_bits // (8 * nbytes))
        cut = rng.choice([len(c) for c in cans if c])
        variants = (
            ("1d", {}),
            ("1d-checkpoints", {"column_bytes": 0}),  # every sentence walks back by segments
            ("1d-mixed", {"column_bytes": cut * nbytes}),  # only sentences longer than ``cut``
            ("2d", {}),
            ("2d-small-blocks", {"block_bits": block_bits}),
            # sentences longer than ``cut`` leave the blocks for the 1-D walk
            ("2d-split", {"block_bits": block_bits, "column_bytes": cut * per_block * nbytes}),
        )
        for name, options in variants:
            kernel = lanes.union_hits if name.startswith("1d") else lanes.union_hits_2d
            got = _score(kernel(refs, cans, **options), m, n)
            assert got == want, (name, options, refs, cans, got, want)
        longer = sum(len(c) > cut for c in cans)
        split += 0 < longer < sum(1 for c in cans if c)
    print(f"parity OK on {trials} random sentence sets: drop-in wrapper on all of them, and"
          f" {len(variants)} kernel variants called directly on the {reached} sets with tokens on"
          f" both sides ({single} of them 1x1; {split} with candidates on both sides of the"
          f" column budget)")


def timing():
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    print(f"{'tokens':>7} {'sents':>6} {'current':>12} {'lanes 1-D':>12} {'lanes 2-D':>12}"
          f" {'x 1-D':>7} {'x 2-D':>7}")
    for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 35000):
        pairs = pairs_for(n)
        sents = [([tok(s) for s in t.split("\n") if s], [tok(s) for s in p.split("\n") if s])
                 for t, p in pairs]
        want = [rouge_scorer._summary_level_lcs(a, b) for a, b in sents]
        assert want == [lanes.summary_level_lcs(a, b) for a, b in sents]
        assert want == [lanes.summary_level_lcs(a, b, lanes.union_hits_2d) for a, b in sents]
        budget = 0.5 if n <= 4096 else 0.0
        us = lambda s: s / len(pairs) * 1e6  # noqa: E731
        cur = us(best_of(lambda: [rouge_scorer._summary_level_lcs(a, b) for a, b in sents], budget))
        one = us(best_of(lambda: [lanes.summary_level_lcs(a, b) for a, b in sents], budget))
        two = us(best_of(lambda: [lanes.summary_level_lcs(a, b, lanes.union_hits_2d)
                                  for a, b in sents], budget))
        n_sent = sum(len(a) for a, _ in sents) / len(pairs)
        print(f"{n:7} {n_sent:6.0f} {cur:10.1f}us {one:10.1f}us {two:10.1f}us"
              f" {cur / one:7.1f} {cur / two:7.1f}", flush=True)


def _short_lines(rng, ref_lines=3, ref_len=20, can_lines=60, can_len=5):
    """A few reference lines against many short candidate lines that reuse their words."""
    words, weights = _vocab()
    refs = [rng.choices(words, weights=weights, k=ref_len) for _ in range(ref_lines)]
    pool = [token for line in refs for token in line]
    cans = [[rng.choice(pool) if rng.random() < 0.7 else rng.choices(words, weights=weights)[0]
             for _ in range(can_len)] for _ in range(can_lines)]
    return refs, cans


def _keep_all_columns(refs, cans):
    return lanes.union_hits(refs, cans, column_bytes=sys.maxsize)


def _keep_all_columns_2d(refs, cans):
    return lanes.union_hits_2d(refs, cans, column_bytes=sys.maxsize)


def _peak_bytes(run):
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return peak


def shapes():
    """Two shapes the prose corpus does not show."""
    # (a) Many short candidate lines: the shape where packing the candidates too pays.
    rng = random.Random(5)
    sets = [_short_lines(rng) for _ in range(50)]
    want = [rouge_scorer._summary_level_lcs(a, b) for a, b in sets]
    assert want == [lanes.summary_level_lcs(a, b) for a, b in sets]
    assert want == [lanes.summary_level_lcs(a, b, lanes.union_hits_2d) for a, b in sets]
    us = lambda s: s / len(sets) * 1e6  # noqa: E731
    cur = us(best_of(lambda: [rouge_scorer._summary_level_lcs(a, b) for a, b in sets]))
    one = us(best_of(lambda: [lanes.summary_level_lcs(a, b) for a, b in sets]))
    two = us(best_of(lambda: [lanes.summary_level_lcs(a, b, lanes.union_hits_2d)
                              for a, b in sets]))
    print(f"60 candidate lines x 5 tokens vs 3 reference lines x 20: current {cur:.1f}us"
          f"  lanes 1-D {one:.1f}us  lanes 2-D {two:.1f}us  (2-D / 1-D speed: {one / two:.2f}x)")

    # (b) Time and peak memory. "by line" is the corpus as it is. "one line" is
    #     the same prediction without newlines: ONE candidate sentence as long
    #     as the text, so the walk back needs a DP column per prediction token.
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    print(f"{'tokens':>7} {'prediction':>10} {'current':>20} {'lanes, all columns':>22}"
          f" {'lanes 1-D, budget':>22} {'lanes 2-D, budget':>22}")
    for n in (4096, 16384, 35000):
        target, prediction = pairs_for(n)[0]
        refs = [tok(s) for s in target.split("\n") if s]
        for shape, cans in (("by line", [tok(s) for s in prediction.split("\n") if s]),
                            ("one line", [tok(prediction)])):
            cells = []
            scores = []
            peaks = []
            for kernel in (None, _keep_all_columns, lanes.union_hits, lanes.union_hits_2d):
                if kernel is None:
                    run = lambda: rouge_scorer._summary_level_lcs(refs, cans)  # noqa: B023, E731
                else:
                    run = lambda: lanes.summary_level_lcs(refs, cans, kernel)  # noqa: B023, E731
                start = time.perf_counter()
                scores.append(run())
                seconds = time.perf_counter() - start
                peak = _peak_bytes(run)
                peaks.append(peak)
                cells.append(f"{seconds * 1e3:9.1f}ms {peak / 1e6:6.1f}MB")
            assert scores[0] == scores[1] == scores[2] == scores[3], scores
            if shape == "one line" and n >= 16384:
                # The column budget must really cut memory, in both kernels (the
                # 2-D one by sending the long sentence to the 1-D walk). Each
                # kernel is held against itself without a budget: the 2-D one
                # also keeps both masks of every token type as bytes.
                assert peaks[2] < 0.5 * peaks[1], (n, peaks)
                unbounded = _peak_bytes(
                    lambda: lanes.summary_level_lcs(refs, cans, _keep_all_columns_2d))  # noqa: B023
                assert peaks[3] < 0.75 * unbounded, (n, peaks, unbounded)
            print(f"{n:7} {shape:>10} {cells[0]:>20} {cells[1]:>22} {cells[2]:>22}"
                  f" {cells[3]:>22}", flush=True)


if __name__ == "__main__":
    sections = sys.argv[1:] or ["parity", "timing", "shapes"]
    if "parity" in sections:
        parity()
    if "timing" in sections:
        timing()
    if "shapes" in sections:
        shapes()
