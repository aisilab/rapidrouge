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
"""

from __future__ import annotations

__all__ = ["lcs_length", "lcs_ind_mask", "match_masks", "_lcs_length_dp"]


# Above this many tokens, match_masks builds each mask from a position list.
_LONG_SEQ = 8192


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
        ref_masks = match_masks(ref, set(can) if rows_count > _LONG_SEQ else None)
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
                exits = (all_ones ^ columns[j]) | (get(token) or 0)
                i = (exits & ((1 << i) - 1)).bit_length()
        if ref[i - 1] == token:
            i -= 1  # the reference takes the diagonal
            result |= 1 << i
            remaining -= 1
        j -= 1  # diagonal, or t[i-1][j] == t[i][j] - 1: the reference moves left
    return result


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
                cur_row[j] = prev_row[j] if prev_row[j] >= cur_row[j - 1] else cur_row[j - 1]
        prev_row = cur_row
    return prev_row[len(b)]
