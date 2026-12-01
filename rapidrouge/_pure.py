# Copyright 2026 William Brach.
# Licensed under the Apache License, Version 2.0 (the "License").
"""Pure-Python bit-parallel LCS — the reference oracle AND the fallback.

This is the proven Hyyrö bit-parallel kernel and the SOURCE OF TRUTH for ROUGE-L.
It ships in the ``rapidrouge`` wheel and sdist, so ``rapidrouge`` is always correct
and usable with zero runtime dependencies (plain ``pip install rapidrouge``).

`lcs_length(a, b)` returns the *identical* value to a classic O(n*m) dynamic
program, but runs in O(n*m / w) word operations by treating CPython's
arbitrary-precision ``int`` as a bit-vector (Hyyrö 2004). The classic DP,
``_lcs_length_dp``, ships alongside as a tiny, dependency-free reference oracle
used by the test suite.

`lcs_ind_mask(ref, can)` is the same kernel extended to recover the *exact* LCS
that ``rouge_score``'s DP-table backtrack picks (used by ROUGE-Lsum).

`union_lcs_counts(ref_sents, can_sents)` runs that recovery for MANY reference
sentences at once: they sit side by side in one bit-vector, so one big-int step
advances all of them (used by ROUGE-Lsum when the reference has several lines).
"""

from __future__ import annotations

from math import isqrt

__all__ = ["lcs_length", "lcs_ind_mask", "match_masks", "union_lcs_counts", "_lcs_length_dp"]


# Above this many tokens, match_masks builds each mask from a position list.
_LONG_SEQ = 8192

# bytes.translate table that reverses the bit order inside each byte. Together
# with a byte-order swap it reverses a whole bit-vector in three C calls.
_REV8 = bytes(int(f"{i:08b}"[::-1], 2) for i in range(256))

# union_lcs_counts keeps the V_j vectors of one candidate sentence up to this
# many bytes. A longer candidate sentence keeps checkpoints instead.
_COLUMN_BYTES = 1 << 22


def match_masks(seq, vocab=None) -> dict:
    """Hyyrö's per-token match masks: bit ``i`` of ``masks[t]`` is set iff ``seq[i] == t``.

    Args:
        seq: token list.
        vocab: optional container of tokens. If given, tokens that are not in
            ``vocab`` may get no mask (the other side's vocabulary is enough
            for an LCS). Only a long ``seq`` uses it: for a short one, the
            check costs more than it saves.
    """
    masks: dict = {}
    get = masks.get
    if len(seq) <= _LONG_SEQ:
        # Set one bit at a time. Each step copies an int as wide as the
        # position, which is cheap for short sequences.
        bit = 1
        for token in seq:
            masks[token] = get(token, 0) | bit
            bit <<= 1
        return masks

    # Long sequence: one bit at a time would cost O(len(seq)**2 / 64). Collect
    # the positions of each token first, then build each mask in one pass.
    positions: dict = {}
    find = positions.get
    for i, token in enumerate(seq):
        if vocab is None or token in vocab:
            found = find(token)
            if found is None:
                positions[token] = [i]
            else:
                found.append(i)
    for token, found in positions.items():
        if len(found) <= 2:
            mask = 0
            for i in found:
                mask |= 1 << i
        else:
            buffer = bytearray((found[-1] >> 3) + 1)
            for i in found:
                buffer[i >> 3] |= 1 << (i & 7)
            mask = int.from_bytes(buffer, "little")
        masks[token] = mask
    return masks


def lcs_length(a, b) -> int:
    """Length of the longest common subsequence of token lists ``a`` and ``b``.

    Uses Hyyrö's bit-parallel LCS. LCS length is symmetric, so the bit-vector is
    built over the SHORTER sequence to keep the big integers small. Callers must
    therefore NOT rely on any orientation of ``a``/``b`` here.
    """
    if not a or not b:
        return 0

    # A token that never occurs in the other sequence can never be part of a
    # common subsequence, so dropping it leaves the LCS length unchanged. This
    # narrows the bit-vector and shortens the sweep.
    common = set(a).intersection(b)
    if not common:
        return 0
    a = [token for token in a if token in common]
    b = [token for token in b if token in common]

    # Width optimization: build the bit-vector over the SHORTER sequence so the
    # big integers stay as narrow as possible. LCS length is symmetric, so
    # choosing the orientation here does not change the result.
    if len(a) <= len(b):
        shorter, longer = a, b
    else:
        shorter, longer = b, a

    # match_bits[token] has bit i set for every position i where `token` occurs
    # in `shorter`. After the filter above, every token of `longer` has a mask.
    match_bits = match_masks(shorter)
    all_ones = (1 << len(shorter)) - 1  # mask covering every valid bit position
    row = all_ones  # Hyyrö's running bit-vector V (one DP row, all bits set)

    # Sweep the longer sequence one token at a time, advancing the bit-vector.
    for token in longer:
        carry = row & match_bits[token]
        # (row + carry) | (row - carry) propagates every LCS increment across
        # all positions in a single word operation (Hyyrö 2004); mask back to
        # the valid bits afterwards.
        row = ((row + carry) | (row - carry)) & all_ones

    # Each ZERO bit remaining in `row` accounts for one unit of LCS length.
    return len(shorter) - row.bit_count()


def lcs_ind_mask(ref, can, ref_masks=None) -> int:
    """Bitmask of the ``ref`` indices in the LCS that ``rouge_score`` picks.

    Bit ``i`` of the result is set iff ``ref[i]`` is in the LCS that
    ``rouge_score.rouge_scorer.lcs_ind(ref, can)`` returns. The result is
    identical, including how ties are broken.

    The reference fills the full DP table ``t`` (rows = ``ref``, cols = ``can``)
    and walks back from ``(len(ref), len(can))``:

    * if ``ref[i-1] == can[j-1]``: take the diagonal (``i-1`` is in the LCS);
    * elif ``t[i][j-1] > t[i-1][j]``: move left (``j -= 1``);
    * else: move up (``i -= 1``).

    In the non-match case ``t[i][j] = max(t[i-1][j], t[i][j-1])`` and adjacent
    cells differ by at most 1, so ``t[i][j-1] > t[i-1][j]`` holds exactly when
    ``t[i][j] - t[i-1][j] == 1``. Hyyrö's vector ``V_j`` (after sweeping
    ``can[:j]``) has bit ``i-1`` CLEAR exactly when that vertical difference is
    1. Keeping every ``V_j`` therefore reproduces the reference walk without the
    O(n*m) table. Each diagonal step lowers ``t`` by one and every other step
    keeps it, so the walk stops once it has found ``LCS length`` matches.

    Within column ``j`` the walk moves up until it reaches a row that matches
    ``can[j-1]`` or a row whose bit in ``V_j`` is clear, and both of these
    leave column ``j``. One ``bit_length()`` finds that row, so the walk costs
    one step per column instead of one per row. This keeps a long ``ref``
    linear: each step reads ``V_j``, which is ``len(ref)`` bits wide.

    Args:
        ref: reference token list (the DP rows; result indices refer to it).
        can: candidate token list (the DP columns).
        ref_masks: optional precomputed ``match_masks(ref)`` (a ``vocab`` that
            contains every token of ``can`` is enough), so that one reference
            can be matched against many candidates cheaply.
    """
    rows_count = len(ref)
    if not rows_count or not can:
        return 0
    if ref_masks is None:
        vocab = set(can) if rows_count > _LONG_SEQ else None
        ref_masks = match_masks(ref, vocab)
    get = ref_masks.get

    all_ones = (1 << rows_count) - 1
    row = all_ones
    columns = [row]  # columns[j] is V_j; V_0 has every bit set
    append = columns.append
    for token in can:
        matches = get(token)
        if matches:
            carry = row & matches
            row = ((row + carry) | (row - carry)) & all_ones
        append(row)

    remaining = rows_count - row.bit_count()  # the LCS length
    result = 0
    i = rows_count
    j = len(can)
    while remaining:
        token = can[j - 1]
        if ref[i - 1] != token and (columns[j] >> (i - 1)) & 1:
            # t[i-1][j] == t[i][j]: the reference moves up (t[i-1][j] > 0, so
            # i - 1 >= 1). If it must move up again, it continues to the first
            # row that matches `token` or has a clear bit in V_j: jump there
            # (t[i][j] == remaining > 0 guarantees one).
            i -= 1
            if ref[i - 1] != token and (columns[j] >> (i - 1)) & 1:
                clear_rows = all_ones ^ columns[j]
                matching_rows = get(token) or 0
                exits = clear_rows | matching_rows
                rows_below = (1 << i) - 1
                i = (exits & rows_below).bit_length()
        if ref[i - 1] == token:
            i -= 1  # the reference takes the diagonal
            result |= 1 << i
            remaining -= 1
        j -= 1  # diagonal, or t[i-1][j] == t[i][j] - 1: the reference moves left
    return result


def union_lcs_counts(ref_sents, can_sents, counts=None, column_bytes=None) -> dict:
    """Count, per token, the reference positions in the summary-level union LCS.

    ROUGE-Lsum takes, for each reference sentence ``r``, the union over all
    candidate sentences ``c`` of the LCS that ``lcs_ind_mask(r, c)`` picks. This
    function adds to ``counts[token]`` the number of positions holding
    ``token``, over all of ``ref_sents``, that are in those unions. The counts
    are identical to::

        for r in ref_sents:
            union = 0
            for c in can_sents:
                union |= lcs_ind_mask(r, c)
            for i in set bits of union:
                counts[r[i]] += 1

    That loop costs one kernel call and one walk per (r, c) pair. Here all
    reference sentences advance together, in one big integer:

    * **Lanes.** The reference sentences lie side by side, one "lane" each,
      with a single zero guard bit above every lane. A token's match mask is
      its occurrence mask over all lanes. Hyyrö's update
      ``(V + U) | (V - U)`` only carries upward, so the guard bit absorbs the
      carry-out of its lane: one step advances the ``V_j`` of every lane.
    * **Walk.** ``lcs_ind_mask`` explains the walk back: in column ``j`` the
      cursor moves up to the first row that matches ``can[j-1]`` or whose bit
      in ``V_j`` is clear; a match takes the diagonal, anything else moves
      left. Every lane leaves column ``j`` in the same step, so the lanes stay
      in the same column. With the bit order REVERSED, "up" points to higher
      bits, and the move to the first stop row is one addition: for the rows a
      cursor may pass, ``T = V & ~M``, and one-hot cursors ``P``, the stops are
      ``(T + P) & ~T``. A cursor pushed onto a guard bit needs no masking: a
      guard is never passable, so the next step's stop mask drops it.
    * **Counts.** The union over candidate sentences is an OR of the hit
      masks, and one ``bit_count()`` per token reads the result.

    The walk needs ``V_j`` for every token of a candidate sentence, each as
    wide as all lanes together. Up to ``column_bytes`` they are all kept. A
    longer candidate sentence keeps one vector per ``isqrt(n) + 1`` tokens and
    builds the vectors of a segment again when the walk reaches it.

    Tokens must be hashable. The caller (``_summary_level_lcs``) builds
    Counters over both texts first, which rejects other tokens exactly as
    ``rouge_score`` does.

    Args:
        ref_sents: tokenized reference sentences (empty ones are skipped).
        can_sents: tokenized candidate sentences.
        counts: optional dict to add the counts to (several calls can share
            one, because the counts of separate reference sentences add up).
        column_bytes: bytes of ``V_j`` vectors to keep per candidate sentence.
            ``None`` uses ``_COLUMN_BYTES``.

    Returns:
        ``counts`` (a new dict if none was given).
    """
    if counts is None:
        counts = {}
    if column_bytes is None:
        column_bytes = _COLUMN_BYTES

    # Lane layout. `starts` marks the last token of each lane, where the
    # reference walk starts; `guards` marks the zero bit above each lane.
    masks: dict = {}
    get = masks.get
    bit = 1
    guards = 0
    starts = 0
    for r in ref_sents:
        if not r:
            continue
        for token in r:
            masks[token] = get(token, 0) | bit
            bit <<= 1
        starts |= bit >> 1
        guards |= bit
        bit <<= 1
    if not masks:
        return counts
    layout_bits = bit.bit_length() - 1  # `bit` is the first position above the layout
    nbytes = (layout_bits + 7) // 8
    lane = (bit - 1) ^ guards  # every token bit set, every guard bit clear
    from_bytes = int.from_bytes

    def rev(x):
        return from_bytes(x.to_bytes(nbytes, "little").translate(_REV8), "big")

    lane_rev = rev(lane)
    start_rev = rev(starts)
    rev_masks: dict = {}  # reversed match masks of the tokens the walk met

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
        """Backward: one cursor per lane, every lane in the same column."""
        found = 0
        last = None
        for j in range(len(tokens) - 1, -1, -1):
            row = columns[j]
            if row is not last:  # a token without a match keeps the same int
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
                cursors = stops + hits  # a hit takes the diagonal: one row up
            else:
                cursors = (v_rev + cursors) & (lane_rev ^ v_rev)
            if not cursors:
                break
        return cursors, found

    union = 0
    for c in can_sents:
        n = len(c)
        if n * nbytes <= column_bytes:
            columns = sweep(lane, c)
            if not columns or columns[-1] == lane:
                continue  # no token of this candidate sentence is in the reference
            _, found = walk(c, columns, start_rev)
            union |= found
            continue

        # Long candidate sentence: keep one V_j per segment, and build the
        # V_j of a segment again when the walk reaches it. This holds about
        # 2 * sqrt(n) vectors instead of n, and does the forward work twice.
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
        at = (len(checkpoints) - 1) * step  # the last segment's vectors are in hand
        while True:
            cursors, found = walk(c[at:at + step], columns, cursors)
            union |= found
            if not cursors or not at:
                break
            at -= step
            columns = sweep(checkpoints[at // step], c[at:at + step])

    count_of = counts.get
    for token, m_rev in rev_masks.items():
        in_union = (union & m_rev).bit_count()
        if in_union:
            counts[token] = count_of(token, 0) + in_union
    return counts


def _lcs_length_dp(a, b) -> int:
    """Reference classic O(n*m) DP LCS length, used only by the test suite."""
    if not a or not b:
        return 0
    prev_row = [0] * (len(b) + 1)
    for token_a in a:
        cur_row = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                cur_row[j] = prev_row[j - 1] + 1
            else:
                # equivalently max(prev_row[j], cur_row[j - 1])
                up = prev_row[j]
                left = cur_row[j - 1]
                cur_row[j] = up if up >= left else left
        prev_row = cur_row
    return prev_row[len(b)]
