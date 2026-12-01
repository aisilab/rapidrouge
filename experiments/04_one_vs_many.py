"""DREAM 4 — one-vs-many LCS: K sequences as lanes, one sweep per query.

Same lane register as DREAM 1, used for ROUGE-L lengths. The K sequences are
laid out once (byte-aligned lanes, one guard bit each); sweeping a query x gives
LCS(x, seq_k) for every k in len(x) big-int steps instead of K kernel calls.

Workloads where one side repeats: ``score_multi`` (one prediction, many
targets), several systems scored against the same references, and minimum
Bayes risk decoding / self-ROUGE, where an N x N utility matrix costs N sweeps
instead of N^2 kernel calls.

Measured (N x N LCS-length matrix, pre-tokenized): 5x at N=8 and 11x at N=32
for ~32-token texts; 11x at N=32 and 14x at N=128 for ~64-token texts; 5-7x
for ~256-token texts.
"""
from __future__ import annotations

import random

from _common import best_of

from rapidrouge import _pure


class ManyLCS:
    def __init__(self, seqs):
        masks: dict = {}
        get = masks.get
        spans = []
        lane = 0
        offset = 0
        for seq in seqs:
            bit = 1 << offset
            first = bit
            for token in seq:
                masks[token] = get(token, 0) | bit
                bit <<= 1
            lane |= bit - first
            nbytes = (len(seq) + 8) >> 3  # at least one spare (guard) bit per lane
            spans.append((offset >> 3, (offset >> 3) + nbytes))
            offset += nbytes << 3
        self._masks = masks
        self._lane = lane
        self._spans = spans
        self._nbytes = offset >> 3
        self._lengths = [len(s) for s in seqs]

    def lengths(self, x):
        """[LCS(x, seq_k) for every k]."""
        lane = self._lane
        get = self._masks.get
        row = lane
        for token in x:
            matches = get(token)
            if matches:
                carry = row & matches
                row = ((row + carry) | (row - carry)) & lane
        zeros = (row ^ lane).to_bytes(self._nbytes, "little")
        from_bytes = int.from_bytes
        return [from_bytes(zeros[s:e], "little").bit_count() for s, e in self._spans]


if __name__ == "__main__":
    rng = random.Random(5)
    for _ in range(3000):
        alphabet = rng.choice(["ab", "abcdef", "abcdefghijklmnopqrstuvwxyz"])
        seqs = [[rng.choice(alphabet) for _ in range(rng.randint(0, 30))]
                for _ in range(rng.randint(0, 9))]
        x = [rng.choice(alphabet) for _ in range(rng.randint(0, 30))]
        assert ManyLCS(seqs).lengths(x) == [_pure._lcs_length_dp(x, s) for s in seqs]
    print("one-vs-many parity OK")

    # MBR-style: N sampled hypotheses of ~L tokens over a shared Zipf vocabulary.
    words = [f"w{i}" for i in range(3000)]
    weights = [1 / (k ** 1.1) for k in range(1, len(words) + 1)]
    print(f"{'N':>4} {'L':>5} {'N^2 kernel calls':>18} {'N lane sweeps':>15} {'speedup':>8}")
    for n_samples, length in ((8, 32), (32, 32), (32, 64), (128, 64), (32, 256), (128, 256)):
        hyps = [rng.choices(words, weights=weights, k=rng.randint(length * 3 // 4, length * 5 // 4))
                for _ in range(n_samples)]

        def pairwise():
            return [[_pure.lcs_length(x, y) for y in hyps] for x in hyps]

        def lanes():
            many = ManyLCS(hyps)
            return [many.lengths(x) for x in hyps]

        assert pairwise() == lanes()
        a, b = best_of(pairwise, 0.5), best_of(lanes, 0.5)
        print(f"{n_samples:4} {length:5} {a * 1e3:15.2f} ms {b * 1e3:12.2f} ms {a / b:8.1f}")
