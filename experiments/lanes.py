"""DREAM 1 — lane-packed ROUGE-Lsum: every reference sentence in ONE big integer.

Today ``_summary_level_lcs`` runs one bit-parallel LCS per (reference sentence,
candidate sentence) pair and then walks each pair's DP table back in a Python
loop. With R reference and C candidate sentences that is R*C kernel calls and
R*C Python backtracks, which is why rougeLsum is 86-96% of an all-types score()
on documents of 1k+ tokens.

The idea (what rapidfuzz does with AVX2 lanes in its ``Multi*`` scorers, done
here with CPython's big ints as the SIMD register):

1. Lay ALL reference sentences side by side in one integer, one "lane" per
   sentence, separated by a single zero guard bit. A token's match mask is its
   occurrence mask over the whole reference document.
2. Sweep one candidate sentence. Hyyrö's update ``(V + U) | (V - U)`` only
   carries upward, so a guard bit that is zero before the add absorbs each
   lane's carry-out: one big-int step advances the DP column of EVERY reference
   sentence at once.
3. Backtrack bit-parallel too. In ``rouge_score``'s walk every lane leaves
   column j exactly once per step (diagonal or left), so all lanes stay
   synchronised in j. Inside a column the cursor only moves "up" (i decreases)
   to the first row that is a match or whose V bit is clear. In a bit-REVERSED
   layout "up" is "towards higher bits", so that jump is one addition:
   ``(T + P) & ~T`` with ``T = V & ~M`` (rows the cursor may pass) and ``P`` the
   one-hot cursors. Bit reversal of V_j is three C calls
   (``to_bytes`` -> ``bytes.translate`` -> ``from_bytes``).
4. The union over candidates is a plain OR of the hit masks, and the clipped
   hit count is ``min(popcount(union & mask[t]), count_c[t])`` per token type:
   no per-position Python loop anywhere.

Python-level steps drop from O(R * N) (+ R*C backtracks) to O(N), N = candidate
tokens, while the bit work stays O(N * M / w).

``union_hits_2d`` goes one step further and packs the candidate sentences too
(G copies of the reference layout, one per candidate sentence), so the number
of big-int steps is the LONGEST candidate sentence, not the candidate length.
On prose it ties with the 1-D kernel up to about 512 tokens (within 8%) and is
10-40% slower from 1024 tokens up: assembling each step's match word costs more
than the saved steps gain. It is about 2x faster than the 1-D kernel when the
candidate is many short lines (60 lines of 5 tokens against 3 lines of 20).

Memory is the price of the lanes. The match masks are as wide as the whole
reference, one per token type and per direction: O(V * M / 8) bytes for V types
and M reference tokens, where the shipped kernel's masks are one reference
sentence wide. The walk back also needs the DP column of every token of a
candidate sentence, M / 8 bytes each. Up to ``_COLUMN_BYTES`` (4 MB) per
candidate sentence all columns are kept. A longer sentence keeps one column per
sqrt(n) tokens and rebuilds each segment while walking back: about 2*sqrt(n)
columns, the forward work done twice, 5-12% slower for that sentence.
``union_hits_2d`` sends such sentences to the same walk.

Measured, Python 3.15, Apple Silicon, kernel only, vs the shipped
``_summary_level_lcs`` (01_lanes_check.py; identical results asserted):

    tokens  ref sentences   shipped     1-D lanes   speedup
        64        4          72.1 us     57.5 us      1.3x
       256       13           598 us      215 us      2.8x
      1024       53          7.78 ms     1.10 ms      7.0x
      4096      212           129 ms     11.6 ms     11.2x
     35000     1829           8.70 s      0.53 s     16.5x

Peak memory of the 1-D kernel (tracemalloc), shipped kernel in brackets. "One
line" is the same prediction without newlines, the worst case for the columns:

    tokens   prediction by line    prediction on one line
                                   all columns kept -> with the column budget
      4096     0.9 MB [0.1 MB]        3.0 MB ->  3.0 MB   [0.1 MB]
     16384     9.2 MB [0.3 MB]       39.2 MB ->  9.9 MB   [0.5 MB]
     35000    32.2 MB [0.4 MB]      167.5 MB -> 34.4 MB   [0.9 MB]

The 2-D kernel also keeps both masks of every token type as full-width bytes
and peaks at more than twice the 1-D kernel: 20.9 MB by line and 25.6 MB on one
line at 16384 tokens, 71.3 MB and 88.1 MB at 35000.
"""

from __future__ import annotations

import collections
from itertools import chain
from math import isqrt

from rapidrouge import scoring
from rapidrouge._pure import lcs_length

_REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))

# Bytes of DP columns one candidate sentence may keep for its walk back. Up to
# this budget every column is kept (fastest); past it the walk uses checkpoints.
_COLUMN_BYTES = 1 << 22


def _layout(ref_sent):
    """Forward lane layout of the reference: (masks, lane bits, last-token bits, nbytes)."""
    masks: dict = {}
    get = masks.get
    bit = 1
    guards = 0
    starts = 0
    for r in ref_sent:
        if not r:
            continue
        for token in r:
            masks[token] = get(token, 0) | bit
            bit <<= 1
        starts |= bit >> 1  # the walk starts at the LAST token of each sentence
        guards |= bit
        bit <<= 1
    layout_bits = bit.bit_length() - 1  # `bit` is the first position above the layout
    nbytes = (layout_bits + 7) // 8
    lane = (bit - 1) ^ guards
    return masks, lane, starts, nbytes


def _union_mask(layout, can_sent, rev_masks, column_bytes):
    """OR of every candidate sentence's hit mask, in the bit-REVERSED layout.

    ``rev_masks`` collects the reversed match mask of each token that was looked
    up on the way back (the caller counts the hits with them).
    """
    masks, lane, starts, nbytes = layout
    get = masks.get
    from_bytes = int.from_bytes

    def rev(x):
        return from_bytes(x.to_bytes(nbytes, "little").translate(_REV8), "big")

    lane_rev = rev(lane)
    start_rev = rev(starts)

    def sweep(row, tokens):
        """Forward: V_j of every lane after each token, starting from ``row``."""
        columns = []
        append = columns.append
        for token in tokens:
            matches = get(token)
            if matches:
                carry = row & matches
                row = ((row + carry) | (row - carry)) & lane
            append(row)
        return columns

    def walk(tokens, columns, cursors):
        """Backward: one cursor per lane, all lanes in the same column."""
        found = 0
        last = None
        for j in range(len(tokens) - 1, -1, -1):
            row = columns[j]
            if row is not last:
                v_rev = rev(row)
                last = row
            token = tokens[j]
            if token in masks:
                m_rev = rev_masks.get(token)
                if m_rev is None:
                    m_rev = rev_masks[token] = rev(masks[token])
                passable = v_rev & ~m_rev
                stops = (passable + cursors) & (lane_rev ^ passable)
                hits = stops & m_rev
                found |= hits
                # A hit moves diagonally (one row up); other stops move left. A
                # cursor pushed onto a guard bit needs no masking: guards are
                # never passable, so the next step's stop mask drops it.
                cursors = stops + hits
            else:
                cursors = (v_rev + cursors) & (lane_rev ^ v_rev)
            if not cursors:
                break
        return cursors, found

    union = 0
    for c in can_sent:
        n = len(c)
        if n * nbytes <= column_bytes:
            # Every column fits the budget: keep them all for the walk back.
            columns = sweep(lane, c)
            if not columns or columns[-1] == lane:
                continue  # this candidate sentence shares no token with the reference
            _, found = walk(c, columns, start_rev)
            union |= found
            continue

        # Long sentence: keep one column per segment of about sqrt(n) tokens and
        # rebuild a segment's columns when the walk back reaches it. Memory is
        # about 2*sqrt(n) columns instead of n; the forward work is done twice.
        step = isqrt(n) + 1
        checkpoints = []
        row = lane
        for at in range(0, n, step):
            checkpoints.append(row)
            columns = sweep(row, c[at:at + step])
            row = columns[-1]
        if row == lane:
            continue
        cursors = start_rev
        at = (len(checkpoints) - 1) * step  # the last segment's columns are still in hand
        while True:
            cursors, found = walk(c[at:at + step], columns, cursors)
            union |= found
            if not cursors or not at:
                break
            at -= step
            columns = sweep(checkpoints[at // step], c[at:at + step])
    return union


def union_hits(ref_sent, can_sent, column_bytes=_COLUMN_BYTES):
    """Clipped union-LCS hit count of ROUGE-Lsum, all reference sentences per step."""
    rev_masks: dict = {}
    layout = _layout(ref_sent)
    union = _union_mask(layout, can_sent, rev_masks, column_bytes)
    total = 0
    counts_c = collections.Counter(chain.from_iterable(can_sent))
    for token, m_rev in rev_masks.items():
        in_union = (union & m_rev).bit_count()
        if in_union:
            limit = counts_c[token]
            total += in_union if in_union < limit else limit
    return total


# --------------------------------------------------------------------------- 2-D
# Bits per block of candidate sentences. Past a few thousand bits a big-int op
# costs more than the interpreter overhead it saves, so wider blocks stop paying.
_BLOCK_BITS = 1 << 13


def union_hits_2d(ref_sent, can_sent, block_bits=_BLOCK_BITS, column_bytes=_COLUMN_BYTES):
    """Like :func:`union_hits`, with candidate sentences packed side by side too.

    The register holds G byte-aligned copies of the reference layout, one per
    candidate sentence of the block. Step t feeds token t of every candidate at
    once; the match word is assembled with one ``bytes.join``.
    """
    layout = _layout(ref_sent)
    masks, lane, starts, nbytes = layout
    from_bytes = int.from_bytes
    zero = bytes(nbytes)
    fwd_bytes = {t: m.to_bytes(nbytes, "little") for t, m in masks.items()}
    rev_bytes = {t: b.translate(_REV8) for t, b in fwd_bytes.items()}
    lane_b = lane.to_bytes(nbytes, "little")
    start_b = starts.to_bytes(nbytes, "little")
    fwd_get = fwd_bytes.get
    rev_get = rev_bytes.get

    cands = sorted((c for c in can_sent if c), key=len, reverse=True)
    per_block = max(1, block_bits // (8 * nbytes))
    low_mask = (1 << (8 * nbytes)) - 1
    # A block keeps one column of per_block * nbytes bytes per token of its
    # longest sentence. Sentences too long for the column budget leave the
    # blocks and take the 1-D walk, which bounds its own memory. Both walks
    # produce hit masks in the same bit-reversed layout, so the masks just OR.
    longest_packed = column_bytes // (per_block * nbytes)
    too_long = [c for c in cands if len(c) > longest_packed]
    cands = cands[len(too_long):]
    union = _union_mask(layout, too_long, {}, column_bytes) if too_long else 0

    for at in range(0, len(cands), per_block):
        block = cands[at:at + per_block]
        groups = len(block)
        total_bytes = nbytes * groups
        longest = len(block[0])
        lanes_b = lane_b * groups
        lanes = from_bytes(lanes_b, "little")
        lanes_rev = from_bytes(lanes_b.translate(_REV8), "big")

        # Forward. Group g sits at byte offset g*nbytes; a finished (shorter)
        # candidate feeds zero masks, which leave its lanes unchanged.
        row = lanes
        columns = []
        words = []
        for t in range(longest):
            live = [c[t] for c in block if len(c) > t]  # block is sorted by length
            word = b"".join([fwd_get(tok, zero) for tok in live])
            matches = from_bytes(word, "little")
            words.append(live)
            if matches:
                carry = row & matches
                row = ((row + carry) | (row - carry)) & lanes
            columns.append(row)
        if row == lanes:
            continue

        # Backward. The reversed register reads the same bytes big-endian, so
        # group g lands at the TOP; a group's cursors are injected at its own
        # last column (never earlier: padding columns would change the walk).
        cursors = 0
        hits_all = 0
        last = None
        live_count = 0
        for t in range(longest - 1, -1, -1):
            live = words[t]
            if len(live) > live_count:
                # groups live_count .. len(live)-1 end exactly at column t
                pad = zero * live_count
                new = start_b * (len(live) - live_count)
                tail = zero * (groups - len(live))
                injected = pad + new + tail
                cursors |= from_bytes(injected.translate(_REV8), "big")
                live_count = len(live)
            row = columns[t]
            if row is not last:
                v_rev = from_bytes(row.to_bytes(total_bytes, "little").translate(_REV8), "big")
                last = row
            word = b"".join([rev_get(tok, zero) for tok in live])
            # big-endian read: pad on the right so group 0 stays at the top
            m_rev = from_bytes(word, "big") << (8 * nbytes * (groups - len(live)))
            passable = v_rev & ~m_rev
            stops = (passable + cursors) & (lanes_rev ^ passable)
            hits = stops & m_rev
            hits_all |= hits
            cursors = stops + hits

        # Fold the groups onto one reference layout (still bit-reversed).
        while hits_all:
            union |= hits_all & low_mask
            hits_all >>= 8 * nbytes

    total = 0
    counts_c = collections.Counter(chain.from_iterable(can_sent))
    for token, limit in counts_c.items():
        mask_b = rev_get(token)
        if mask_b is not None:
            m_rev = from_bytes(mask_b, "big")
            in_union = (union & m_rev).bit_count()
            total += in_union if in_union < limit else limit
    return total


def summary_level_lcs(ref_sent, can_sent, kernel=union_hits):
    """Drop-in for ``rouge_scorer._summary_level_lcs`` using a lane-packed kernel."""
    if not ref_sent or not can_sent:
        return scoring.Score(precision=0, recall=0, fmeasure=0)
    m = sum(map(len, ref_sent))
    n = sum(map(len, can_sent))
    if not n or not m:
        return scoring.Score(precision=0, recall=0, fmeasure=0)
    if len(ref_sent) == 1 and len(can_sent) == 1:
        hits = lcs_length(ref_sent[0], can_sent[0])
    else:
        hits = kernel(ref_sent, can_sent)
    recall = hits / m
    precision = hits / n
    fmeasure = scoring.fmeasure(precision, recall)
    return scoring.Score(precision, recall, fmeasure)
