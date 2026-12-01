# Copyright 2026 William Brach.
# Portions derived from google-research/rouge_score (Apache License 2.0).
"""Computes ROUGE scores between two text blobs.

Drop-in replacement for ``rouge_score.rouge_scorer``: same ``RougeScorer`` class,
same ``score(target, prediction)`` signature, same return type (a dict mapping
each rouge type to a :class:`scoring.Score` namedtuple). Results are bit-identical
to ``rouge_score`` 0.1.2.

The internal difference: both LCS-based scores use the Hyyrö bit-parallel
algorithm instead of the classic O(n*m) DP table. ROUGE-L needs only the LCS
*length* (:func:`rapidrouge.lcs.lcs_length`). ROUGE-Lsum needs the actual LCS
index set to form the summary-level union; :func:`rapidrouge.lcs.lcs_ind_mask`
recovers exactly the LCS that ``rouge_score``'s table backtrack picks, ties
included, and :func:`rapidrouge.lcs.union_lcs_counts` does that for many
reference sentences in one bit-vector. Results are unchanged; both are computed
far faster.

Supported rouge types:
    rougeN (e.g. ``rouge1``, ``rouge2``): n-gram based scoring.
    rougeL:    sentence-level longest-common-subsequence scoring.
    rougeLsum: summary-level LCS scoring (section 3.2 of the ROUGE paper).
"""

from __future__ import annotations

import collections
import re

from . import scoring, tokenizers
from .lcs import lcs_ind_mask, lcs_length, match_masks, union_lcs_counts
from .tokenize import _ensure_str

# ROUGE-Lsum routing. `union_lcs_counts` scores many reference sentences in one
# bit-vector ("lanes"); `_union_lcs` scores one reference sentence at a time.
# Measured on Zipf text (Python 3.15): lanes are faster from 3 sentences up
# (1.1-1.3x at 3, 2x at 10, 8x at 128 sentences), and for sentences up to about
# 256 tokens (1.5x at 256, 0.85x at 512: one wide lane is cheaper to walk alone).
_LANE_MIN_SENTENCES = 3
_LANE_MAX_SENTENCE = 256
# Reference tokens per lane bit-vector. Match masks are as wide as the vector,
# so this bounds their memory: about 1 MB per block of ordinary text.
_LANE_BLOCK_TOKENS = 4096


class RougeScorer(scoring.BaseScorer):
    """Calculate ROUGE scores between two blobs of text.

    Sample usage::

        scorer = RougeScorer(['rouge1', 'rougeL'], use_stemmer=True)
        scores = scorer.score('The quick brown fox jumps over the lazy dog',
                              'The quick brown dog jumps on the log.')
    """

    def __init__(
        self, rouge_types, use_stemmer=False, split_summaries=False, tokenizer=None
    ):
        """Initializes a new RougeScorer.

        Valid rouge types that can be computed are:
            rougen (e.g. rouge1, rouge2): n-gram based scoring.
            rougeL: Longest common subsequence based scoring.

        Args:
            rouge_types: A list of rouge types to calculate.
            use_stemmer: Bool indicating whether the Porter stemmer should be
                used to strip word suffixes to improve matching. Used in the
                DefaultTokenizer; other tokenizers may or may not use it.
            split_summaries: whether to add newlines between sentences for
                rougeLsum (uses ``nltk.sent_tokenize``).
            tokenizer: Tokenizer object which has a ``tokenize()`` method.
        """
        self.rouge_types = rouge_types
        if tokenizer:
            self._tokenizer = tokenizer
        else:
            self._tokenizer = tokenizers.DefaultTokenizer(use_stemmer)

        self._split_summaries = split_summaries

    def score_multi(self, targets, prediction):
        """Calculates rouge scores between targets and prediction.

        The target with the maximum f-measure is used for the final score for
        each score type.

        Args:
            targets: list of texts containing the targets.
            prediction: Text containing the predicted text.

        Returns:
            A dict mapping each rouge type to a Score object.
        """
        score_dicts = [self.score(t, prediction) for t in targets]
        max_score = {}
        for k in self.rouge_types:
            # argmax over fmeasure; ties resolve to the first index (matches
            # numpy.argmax, which rouge_score uses).
            index = max(
                range(len(score_dicts)),
                key=lambda i, k=k: score_dicts[i][k].fmeasure,
            )
            max_score[k] = score_dicts[index][k]

        return max_score

    def score(self, target, prediction):
        """Calculates rouge scores between the target and prediction.

        Args:
            target: Text containing the target (ground truth) text.
            prediction: Text containing the predicted text.

        Returns:
            A dict mapping each rouge type to a Score object.

        Raises:
            ValueError: If an invalid rouge type is encountered.
        """
        # Pre-compute target tokens and prediction tokens for use by different
        # types, except if only "rougeLsum" is requested.
        if len(self.rouge_types) == 1 and self.rouge_types[0] == "rougeLsum":
            target_tokens = None
            prediction_tokens = None
        else:
            target_tokens = self._tokenizer.tokenize(target)
            prediction_tokens = self._tokenizer.tokenize(prediction)
        result = {}

        for rouge_type in self.rouge_types:
            if rouge_type == "rougeL":
                # Rouge from longest common subsequences.
                scores = _score_lcs(target_tokens, prediction_tokens)
            elif rouge_type == "rougeLsum":
                # Note: Does not support multi-line text.
                def get_sents(text):
                    if self._split_summaries:
                        import nltk

                        sents = nltk.sent_tokenize(text)
                    else:
                        # Assume sentences are separated by newline.
                        sents = _ensure_str(text).split("\n")
                    sents = [x for x in sents if len(x)]
                    return sents

                target_tokens_list = [
                    self._tokenizer.tokenize(s) for s in get_sents(target)
                ]
                prediction_tokens_list = [
                    self._tokenizer.tokenize(s) for s in get_sents(prediction)
                ]

                scores = _summary_level_lcs(
                    target_tokens_list, prediction_tokens_list
                )
            elif re.match(r"rouge[0-9]$", _ensure_str(rouge_type)):
                # Rouge from n-grams.
                n = int(rouge_type[5:])
                if n <= 0:
                    raise ValueError("rougen requires positive n: %s" % rouge_type)
                target_ngrams = _create_ngrams(target_tokens, n)
                prediction_ngrams = _create_ngrams(prediction_tokens, n)
                scores = _score_ngrams(target_ngrams, prediction_ngrams)
            else:
                raise ValueError("Invalid rouge type: %s" % rouge_type)
            result[rouge_type] = scores

        return result


def _create_ngrams(tokens, n):
    """Creates ngrams from the given list of tokens.

    Args:
        tokens: A list of tokens from which ngrams are created.
        n: Number of tokens to use, e.g. 2 for bigrams.

    Returns:
        A Counter mapping each ngram to the number of occurrences.
    """
    # zip over n staggered views yields every n-gram tuple in order; Counter
    # tallies them in C. Same keys and counts as the reference's explicit loop.
    staggered_views = [tokens[i:] for i in range(n)]
    ngrams = zip(*staggered_views)
    return collections.Counter(ngrams)


def _score_lcs(target_tokens, prediction_tokens):
    """Computes LCS (Longest Common Subsequence) rouge scores.

    The LCS *length* is computed with the Hyyrö bit-parallel algorithm; the
    resulting precision/recall/fmeasure are identical to ``rouge_score``'s
    DP-table implementation.

    Args:
        target_tokens: Tokens from the target text.
        prediction_tokens: Tokens from the predicted text.

    Returns:
        A Score object containing computed scores.
    """
    if not target_tokens or not prediction_tokens:
        return scoring.Score(precision=0, recall=0, fmeasure=0)

    length = lcs_length(target_tokens, prediction_tokens)

    precision = length / len(prediction_tokens)
    recall = length / len(target_tokens)
    fmeasure = scoring.fmeasure(precision, recall)

    return scoring.Score(precision=precision, recall=recall, fmeasure=fmeasure)


def _lcs_table(ref, can):
    """Create 2-d LCS score table.

    Kept for API compatibility and as a test oracle; the scorer no longer uses
    it (see :func:`lcs_ind`).
    """
    rows = len(ref)
    cols = len(can)
    lcs_table = [[0] * (cols + 1) for _ in range(rows + 1)]
    for i in range(1, rows + 1):
        for j in range(1, cols + 1):
            if ref[i - 1] == can[j - 1]:
                lcs_table[i][j] = lcs_table[i - 1][j - 1] + 1
            else:
                lcs_table[i][j] = max(lcs_table[i - 1][j], lcs_table[i][j - 1])
    return lcs_table


def _backtrack_norec(t, ref, can):
    """Read out LCS from a :func:`_lcs_table`.

    Kept for API compatibility and as a test oracle; the scorer no longer uses
    it (see :func:`lcs_ind`).
    """
    i = len(ref)
    j = len(can)
    lcs = []
    while i > 0 and j > 0:
        if ref[i - 1] == can[j - 1]:
            lcs.insert(0, i - 1)
            i -= 1
            j -= 1
        elif t[i][j - 1] > t[i - 1][j]:
            j -= 1
        else:
            i -= 1
    return lcs


def _summary_level_lcs(ref_sent, can_sent):
    """ROUGE: Summary-level LCS, section 3.2 in the ROUGE paper.

    Args:
        ref_sent: list of tokenized reference sentences.
        can_sent: list of tokenized candidate sentences.

    Returns:
        summary-level ROUGE score.
    """
    if not ref_sent or not can_sent:
        return scoring.Score(precision=0, recall=0, fmeasure=0)

    m = sum(map(len, ref_sent))
    n = sum(map(len, can_sent))
    if not n or not m:
        return scoring.Score(precision=0, recall=0, fmeasure=0)

    # get token counts to prevent double counting
    token_cnts_r = collections.Counter()
    token_cnts_c = collections.Counter()
    for s in ref_sent:
        # s is a list of tokens. The reference count never limits the hits
        # (see _union_hits), but counting here rejects unhashable reference
        # tokens with the same TypeError as rouge_score.
        token_cnts_r.update(s)
    for s in can_sent:
        token_cnts_c.update(s)

    if len(ref_sent) == 1 and len(can_sent) == 1:
        # One sentence on each side: the union is that one LCS, and an LCS never
        # uses a token more often than either sentence contains it, so the
        # double-counting guard below never fires. hits is the LCS length, which
        # the O(n)-memory length kernel computes without keeping V_j vectors.
        hits = lcs_length(ref_sent[0], can_sent[0])
    else:
        hits = _union_hits(ref_sent, can_sent, token_cnts_c)

    recall = hits / m
    precision = hits / n
    fmeasure = scoring.fmeasure(precision, recall)
    return scoring.Score(precision=precision, recall=recall, fmeasure=fmeasure)


def _lane_plan(ref_sent):
    """Split the reference sentences between the two union-LCS kernels.

    Returns:
        ``(blocks, alone)``. Each block is a list of sentences that share one
        lane bit-vector (:func:`rapidrouge.lcs.union_lcs_counts`). ``alone``
        lists the sentences that :func:`_union_lcs` scores one at a time: a
        sentence longer than ``_LANE_MAX_SENTENCE`` tokens, and the sentences
        of a block with fewer than ``_LANE_MIN_SENTENCES``. Empty sentences
        are in neither: they have no token to count.
    """
    blocks = []
    alone = []
    block = []
    size = 0
    for r in ref_sent:
        length = len(r)
        if not length:
            continue
        if length > _LANE_MAX_SENTENCE:
            alone.append(r)
            continue
        if block and size + length > _LANE_BLOCK_TOKENS:
            blocks.append(block)
            block = []
            size = 0
        block.append(r)
        size += length
    if block:
        blocks.append(block)
    lanes = []
    for block in blocks:
        if len(block) < _LANE_MIN_SENTENCES:
            alone.extend(block)
        else:
            lanes.append(block)
    return lanes, alone


def _union_hits(ref_sent, can_sent, token_cnts_c):
    """Summary-level union-LCS hits, with the double-counting guard applied.

    The reference implementation walks the union LCS of each reference
    sentence and counts a token while both texts still have one left::

        for r in ref_sent:
            for t in _union_lcs(r, can_sent):
                if token_cnts_c[t] > 0 and token_cnts_r[t] > 0:
                    hits += 1; token_cnts_c[t] -= 1; token_cnts_r[t] -= 1

    A token is in the unions at most as often as the reference holds it, so
    the reference count never binds, and the order does not matter:
    ``hits = sum(min(times t is in the unions, token_cnts_c[t]))``. Only the
    per-token counts are needed, and they add up over any split of the
    reference sentences. That lets each sentence go to the faster kernel
    (see :func:`_lane_plan`) and keeps each lane bit-vector small.

    Args:
        ref_sent: list of tokenized reference sentences.
        can_sent: list of tokenized candidate sentences.
        token_cnts_c: Counter of every candidate token.
    """
    blocks, alone = _lane_plan(ref_sent)
    counts: dict = {}  # token -> reference positions in the union LCS
    for block in blocks:
        union_lcs_counts(block, can_sent, counts)
    if alone:
        can_vocab = token_cnts_c.keys()
        count_of = counts.get
        for r in alone:
            for token in _union_lcs(r, can_sent, can_vocab):
                counts[token] = count_of(token, 0) + 1
    hits = 0
    limit_of = token_cnts_c.get
    for token, count in counts.items():
        limit = limit_of(token, 0)
        hits += count if count < limit else limit
    return hits


def _union_lcs(ref, c_list, can_vocab=None):
    """Find union LCS between a ref sentence and a list of candidate sentences.

    Args:
        ref: list of tokens.
        c_list: list of candidate sentences (each a list of tokens).
        can_vocab: optional container of every token in ``c_list``.

    Returns:
        List of tokens in ref representing the union LCS.
    """
    # Match masks of `ref` are shared by every candidate sentence, and the union
    # of the per-candidate LCS index sets is a bitwise OR of their masks. Only
    # tokens that occur in a candidate need a mask.
    try:
        if can_vocab is None:
            can_vocab = set().union(*c_list)
        ref_masks = match_masks(ref, can_vocab)
    except TypeError:
        # Unhashable tokens cannot be dict keys for the bit-parallel kernel.
        # Use the reference algorithm, which only compares tokens.
        lcs_per_candidate = [lcs_ind(ref, c) for c in c_list]
        union_indices = _find_union(lcs_per_candidate)
        return [ref[i] for i in union_indices]
    union = 0
    for c in c_list:
        union |= lcs_ind_mask(ref, c, ref_masks)
    return [ref[i] for i in _mask_indices(union)]


def _mask_indices(mask):
    """Indices of the set bits of ``mask``, ascending."""
    # bin() and str.find() run in C, so the cost is linear in the width of
    # the mask. Removing the lowest bit in a loop is O(width) per set bit.
    bits = bin(mask)[:1:-1]  # bits[i] is bit i
    find = bits.find
    indices = []
    i = find("1")
    while i >= 0:
        indices.append(i)
        i = find("1", i + 1)
    return indices


def _find_union(lcs_list):
    """Finds union LCS given a list of LCS."""
    return sorted(list(set().union(*lcs_list)))


def lcs_ind(ref, can):
    """Returns one of the longest lcs (as ref indices).

    Identical to ``rouge_score``'s ``lcs_ind`` (the same LCS, ties included),
    computed bit-parallel instead of with an O(n*m) table.
    """
    try:
        return _mask_indices(lcs_ind_mask(ref, can))
    except TypeError:
        # Unhashable tokens (e.g. lists) cannot be dict keys for the
        # bit-parallel kernel. Use the reference table, which only compares.
        table = _lcs_table(ref, can)
        return _backtrack_norec(table, ref, can)


def _score_ngrams(target_ngrams, prediction_ngrams):
    """Compute n-gram based rouge scores.

    Args:
        target_ngrams: A Counter mapping each ngram to number of occurrences for
            the target text.
        prediction_ngrams: A Counter mapping each ngram to number of occurrences
            for the prediction text.

    Returns:
        A Score object containing computed scores.
    """
    # sum(min(count_t, count_p)) is symmetric, so walk the smaller Counter and
    # probe the larger with dict.get (Counter.__missing__ is a Python call).
    if len(target_ngrams) <= len(prediction_ngrams):
        fewer, more = target_ngrams, prediction_ngrams
    else:
        fewer, more = prediction_ngrams, target_ngrams
    lookup = more.get
    intersection_ngrams_count = 0
    for ngram, count in fewer.items():
        other = lookup(ngram)
        if other:
            intersection_ngrams_count += count if count < other else other
    target_ngrams_count = sum(target_ngrams.values())
    prediction_ngrams_count = sum(prediction_ngrams.values())

    precision = intersection_ngrams_count / max(prediction_ngrams_count, 1)
    recall = intersection_ngrams_count / max(target_ngrams_count, 1)
    fmeasure = scoring.fmeasure(precision, recall)

    return scoring.Score(precision=precision, recall=recall, fmeasure=fmeasure)
