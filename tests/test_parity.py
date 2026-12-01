"""Exact-parity gate: rapidrouge vs rouge_score 0.1.2 (the oracle).

Every comparison is exact equality (``==`` on floats / namedtuples), never approx.
"""

from __future__ import annotations

import collections
import itertools
import pickle
import random
import sys
import sysconfig
import threading

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rouge_score import rouge_scorer as rs
from rouge_score import scoring as rs_scoring
from rouge_score import tokenize as rs_tokenize
from rouge_score import tokenizers as rs_tokenizers

import rapidrouge
from rapidrouge import _pure, rouge_scorer, scoring, tokenize, tokenizers

# --------------------------------------------------------------------------- #
# token-level kernels
# --------------------------------------------------------------------------- #
small_tokens = st.lists(st.sampled_from("abcde"), max_size=14)
tiny_alpha_tokens = st.lists(st.sampled_from("ab"), max_size=10)


def _ref_lcs_len(a, b):
    if not a or not b:
        return 0
    return rs._lcs_table(a, b)[-1][-1]


@given(small_tokens, small_tokens)
@settings(max_examples=3000, deadline=None)
def test_lcs_length_matches_dp(a, b):
    assert rapidrouge.lcs_length(a, b) == _pure._lcs_length_dp(a, b) == _ref_lcs_len(a, b)


@given(tiny_alpha_tokens, tiny_alpha_tokens)
@settings(max_examples=3000, deadline=None)
def test_lcs_ind_matches_reference_small_alphabet(a, b):
    assert rouge_scorer.lcs_ind(a, b) == rs.lcs_ind(a, b)


@given(small_tokens, small_tokens)
@settings(max_examples=3000, deadline=None)
def test_lcs_ind_matches_reference(a, b):
    assert rouge_scorer.lcs_ind(a, b) == rs.lcs_ind(a, b)


def test_lcs_ind_exhaustive_binary():
    for la, lb in itertools.product(range(7), repeat=2):
        for a in itertools.product("ab", repeat=la):
            for b in itertools.product("ab", repeat=lb):
                a_list, b_list = list(a), list(b)
                assert rouge_scorer.lcs_ind(a_list, b_list) == rs.lcs_ind(a_list, b_list), (a, b)


def test_lcs_ind_long_sequences():
    rng = random.Random(5)
    for _ in range(30):
        a = [rng.choice("abcdefghij") for _ in range(rng.randint(50, 400))]
        b = [rng.choice("abcdefghij") for _ in range(rng.randint(50, 400))]
        assert rouge_scorer.lcs_ind(a, b) == rs.lcs_ind(a, b)
        assert rapidrouge.lcs_length(a, b) == _ref_lcs_len(a, b)


def test_lcs_ind_mask_reuses_masks():
    ref = list("abcabba")
    masks = _pure.match_masks(ref)
    for can in (list("cbabac"), list("zzz"), [], list("abcabba")):
        assert _pure.lcs_ind_mask(ref, can, masks) == _pure.lcs_ind_mask(ref, can)
        filtered = _pure.match_masks(ref, set(can))
        assert _pure.lcs_ind_mask(ref, can, filtered) == _pure.lcs_ind_mask(ref, can)


def _naive_masks(seq, vocab=None):
    masks = {}
    for i, token in enumerate(seq):
        if vocab is None or token in vocab:
            masks[token] = masks.get(token, 0) | (1 << i)
    return masks


@pytest.mark.parametrize("length", [1, 300, _pure._LONG_SEQ, _pure._LONG_SEQ + 1, 20000])
def test_match_masks_matches_naive(length):
    # Above _pure._LONG_SEQ the masks come from position lists, with separate
    # code for tokens that occur once, twice, or more often.
    rng = random.Random(length)
    seq = [f"t{rng.randint(0, length // 3)}" for _ in range(length)]
    full = _naive_masks(seq)
    assert _pure.match_masks(seq) == full
    vocab = set(rng.sample(sorted(set(seq)), min(40, len(set(seq))))) | {"absent"}
    # With a vocab, every vocab token keeps its exact mask; a long sequence
    # also drops the other tokens.
    for v in (vocab, set()):
        got = _pure.match_masks(seq, v)
        assert {t: m for t, m in got.items() if t in v} == _naive_masks(seq, v)
        assert all(full[t] == m for t, m in got.items())
        if length > _pure._LONG_SEQ:
            assert set(got) <= v


def test_lcs_ind_long_reference_short_candidates():
    # A long reference takes the position-list mask path, and the backtrack
    # jumps over long runs of up-moves (one long sentence vs short lines).
    rng = random.Random(9)
    ref = [rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(_pure._LONG_SEQ + 700)]
    for _ in range(6):
        start = rng.randrange(len(ref) - 30)
        can = [t if rng.random() < 0.7 else rng.choice("ABab") for t in ref[start:start + 25]]
        assert rouge_scorer.lcs_ind(ref, can) == rs.lcs_ind(ref, can)
        assert rouge_scorer.lcs_ind(can, ref[:3000]) == rs.lcs_ind(can, ref[:3000])
    for can in (["z"], ["A"], ref[:1], ref[-1:], ["A"] * 5 + ref[-3:]):
        assert rouge_scorer.lcs_ind(ref, can) == rs.lcs_ind(ref, can)


def test_lcs_ind_long_reference_is_linear():
    # One long reference sentence against short candidates must scale
    # linearly with the reference length. The quadratic walk this guards
    # against grew ~16x for a 4x longer reference (and took seconds at 200k).
    import time

    rng = random.Random(2)
    words = [f"w{int(rng.paretovariate(1.0))}" for _ in range(200_000)]
    cands = [words[s:s + 20] for s in range(0, 200_000, 25_000)]

    def best_time(ref):
        times = []
        for _ in range(3):
            start = time.perf_counter()
            rouge_scorer._union_lcs(ref, cands)
            times.append(time.perf_counter() - start)
        return min(times)

    ratio = best_time(words) / best_time(words[:50_000])
    assert ratio < 9, ratio


def test_unhashable_tokens_match_reference():
    ref = [[1], [2], [1], [3]]
    for can in ([[1], [1]], [[3], [2], [1]], [], [[4]]):
        assert rouge_scorer.lcs_ind(ref, can) == rs.lcs_ind(ref, can)
        assert rouge_scorer.lcs_ind(can, ref) == rs.lcs_ind(can, ref)
    cands = [[[1], [1]], [[2], [3]]]
    assert rouge_scorer._union_lcs(ref, cands) == rs._union_lcs(ref, cands)
    assert rouge_scorer._union_lcs(list("abca"), [[["a"]], list("ca")]) == rs._union_lcs(
        list("abca"), [[["a"]], list("ca")]
    )


@given(st.integers(min_value=0, max_value=1 << 400))
def test_mask_indices(mask):
    expected = [i for i in range(mask.bit_length()) if (mask >> i) & 1]
    assert rouge_scorer._mask_indices(mask) == expected


sentences = st.lists(small_tokens, max_size=5)


@given(small_tokens, sentences)
@settings(max_examples=2000, deadline=None)
def test_union_lcs_matches_reference(ref, cands):
    assert rouge_scorer._union_lcs(ref, cands) == rs._union_lcs(ref, cands)


@given(sentences, sentences)
@settings(max_examples=3000, deadline=None)
def test_summary_level_lcs_matches_reference(refs, cands):
    assert rouge_scorer._summary_level_lcs(refs, cands) == rs._summary_level_lcs(refs, cands)


@given(small_tokens, small_tokens)
@settings(max_examples=2000, deadline=None)
def test_summary_level_lcs_single_sentence_shortcut(r, c):
    assert rouge_scorer._summary_level_lcs([r], [c]) == rs._summary_level_lcs([r], [c])


# --------------------------------------------------------------------------- #
# lane kernel: many reference sentences in one bit-vector
# --------------------------------------------------------------------------- #
lane_sentences = st.lists(st.lists(st.sampled_from("abcde"), max_size=14), max_size=8)
tie_sentences = st.lists(st.lists(st.sampled_from("ab"), max_size=12), max_size=8)
# Tokens that only one side has: rows and columns that never match.
ref_side_sentences = st.lists(st.lists(st.sampled_from("abcXY"), max_size=14), max_size=8)
can_side_sentences = st.lists(st.lists(st.sampled_from("abc12"), max_size=14), max_size=8)
# None keeps every V_j vector. A small budget makes the walk use checkpoints.
column_budgets = st.sampled_from([None, 0, 1, 2, 5, 9, 30])


def _reference_union_counts(refs, cands):
    """What union_lcs_counts must return, from rouge_score's own _union_lcs."""
    counts = collections.Counter()
    for r in refs:
        counts.update(rs._union_lcs(r, cands))
    return dict(counts)


@given(lane_sentences, lane_sentences, column_budgets)
@settings(max_examples=3000, deadline=None)
def test_union_lcs_counts_matches_reference(refs, cands, column_bytes):
    got = _pure.union_lcs_counts(refs, cands, column_bytes=column_bytes)
    assert got == _reference_union_counts(refs, cands)


@given(tie_sentences, tie_sentences, column_budgets)
@settings(max_examples=3000, deadline=None)
def test_union_lcs_counts_matches_reference_small_alphabet(refs, cands, column_bytes):
    got = _pure.union_lcs_counts(refs, cands, column_bytes=column_bytes)
    assert got == _reference_union_counts(refs, cands)


@given(ref_side_sentences, can_side_sentences, column_budgets)
@settings(max_examples=2000, deadline=None)
def test_union_lcs_counts_matches_reference_one_sided_tokens(refs, cands, column_bytes):
    got = _pure.union_lcs_counts(refs, cands, column_bytes=column_bytes)
    assert got == _reference_union_counts(refs, cands)


def test_union_lcs_counts_adds_to_given_counts():
    counts = {"a": 5, "z": 1}
    assert _pure.union_lcs_counts([["a", "b"], []], [["a", "b"]], counts) is counts
    assert counts == {"a": 6, "b": 1, "z": 1}
    # Counts of separate reference sentences add up, whatever the split.
    refs = [list("abca"), list("bcab"), list("cc"), list("abc")]
    cands = [list("acb"), list("bca")]
    split = _pure.union_lcs_counts(refs[:1], cands)
    _pure.union_lcs_counts(refs[1:], cands, split)
    assert split == _pure.union_lcs_counts(refs, cands) == _reference_union_counts(refs, cands)
    for refs, cands in (([], [["a"]]), ([[], []], [["a"]]), ([["a"]], []), ([["a"]], [[]])):
        assert _pure.union_lcs_counts(refs, cands) == {}


def test_union_lcs_counts_checkpoints_at_segment_boundaries():
    # A candidate sentence of n tokens walks back in segments of isqrt(n) + 1.
    # Lengths around perfect squares put the last segment at every size.
    rng = random.Random(12)
    for _ in range(200):
        alphabet = rng.choice(["ab", "abcde", "abcdefghijklmnop"])
        refs = [[rng.choice(alphabet) for _ in range(rng.randint(1, 20))]
                for _ in range(rng.randint(1, 6))]
        n = rng.choice([1, 2, 3, 4, 8, 9, 10, 15, 16, 17, 24, 25, 26, 99, 100, 101, 144])
        cands = [[rng.choice(alphabet + "Z") for _ in range(n)],
                 [rng.choice(alphabet) for _ in range(rng.randint(0, 6))]]
        want = _reference_union_counts(refs, cands)
        for column_bytes in (0, 1, 7, 64, None):
            assert _pure.union_lcs_counts(refs, cands, column_bytes=column_bytes) == want


def _check_lane_plan(refs, blocks, alone):
    """Every sentence with a token is planned exactly once, within the limits."""
    planned = [id(r) for block in blocks for r in block] + [id(r) for r in alone]
    assert sorted(planned) == sorted(id(r) for r in refs if r)
    for block in blocks:
        assert len(block) >= rouge_scorer._LANE_MIN_SENTENCES
        assert all(len(r) <= rouge_scorer._LANE_MAX_SENTENCE for r in block)
        assert sum(map(len, block)) <= rouge_scorer._LANE_BLOCK_TOKENS or len(block) == 1


def test_lane_plan_limits_are_inclusive(monkeypatch):
    # A sentence of exactly _LANE_MAX_SENTENCE tokens gets a lane, a block holds
    # exactly _LANE_BLOCK_TOKENS tokens, and _LANE_MIN_SENTENCES sentences are
    # enough for a block. One more token, or one sentence fewer, goes alone.
    monkeypatch.setattr(rouge_scorer, "_LANE_MAX_SENTENCE", 4)
    monkeypatch.setattr(rouge_scorer, "_LANE_BLOCK_TOKENS", 10)
    monkeypatch.setattr(rouge_scorer, "_LANE_MIN_SENTENCES", 3)

    def plan(*lengths):
        blocks, alone = rouge_scorer._lane_plan([["a"] * n for n in lengths])
        return [[len(r) for r in block] for block in blocks], [len(r) for r in alone]

    assert plan(4, 4, 2) == ([[4, 4, 2]], [])
    assert plan(5, 4, 4, 2) == ([[4, 4, 2]], [5])
    assert plan(4, 4, 2, 1) == ([[4, 4, 2]], [1])
    assert plan(4, 4) == ([], [4, 4])
    assert plan(4, 4, 3, 1, 1, 1) == ([[3, 1, 1, 1]], [4, 4])
    assert plan(0, 4, 0, 4, 2, 0) == ([[4, 4, 2]], [])
    assert plan() == ([], [])


# (longest lane sentence, tokens per block, fewest sentences per block,
#  column budget, routes that the random sets must take)
LANE_ROUTES = [
    # The shipped limits: these sets are small, so one block or no block.
    (256, 4096, 3, None, ("lanes only", "alone only")),
    # Tiny limits: several blocks, long sentences alone, every walk by checkpoints.
    (6, 12, 3, 0, ("lanes only", "alone only", "both", "several blocks")),
    (6, 12, 2, 40, ("lanes only", "alone only", "both", "several blocks")),
    # One-sentence blocks go to the lane kernel too.
    (3, 5, 1, 1, ("lanes only", "alone only", "both", "several blocks")),
]


@pytest.mark.parametrize("max_sentence, block_tokens, min_sentences, column_bytes, routes",
                         LANE_ROUTES)
def test_summary_level_lcs_routes_match_reference(
    monkeypatch, max_sentence, block_tokens, min_sentences, column_bytes, routes
):
    monkeypatch.setattr(rouge_scorer, "_LANE_MAX_SENTENCE", max_sentence)
    monkeypatch.setattr(rouge_scorer, "_LANE_BLOCK_TOKENS", block_tokens)
    monkeypatch.setattr(rouge_scorer, "_LANE_MIN_SENTENCES", min_sentences)
    if column_bytes is not None:
        monkeypatch.setattr(_pure, "_COLUMN_BYTES", column_bytes)
    rng = random.Random(max_sentence * 1000 + block_tokens)
    taken = collections.Counter()
    for _ in range(1500):
        alphabet = rng.choice(["ab", "abcde", "abcdefghijklmnop"])
        # Many short sentences, a mix, or mostly short with a few long ones.
        lengths = rng.choice([[1, 2, 3], [0, 1, 2, 4, 7, 12, 20], [1, 2, 2, 3, 30]])
        refs = [[rng.choice(alphabet) for _ in range(rng.choice(lengths))]
                for _ in range(rng.randint(0, 12))]
        cands = [[rng.choice(alphabet) for _ in range(rng.choice([0, 1, 3, 9, 30]))]
                 for _ in range(rng.randint(0, 6))]
        assert rouge_scorer._summary_level_lcs(refs, cands) == rs._summary_level_lcs(refs, cands)
        blocks, alone = rouge_scorer._lane_plan(refs)
        _check_lane_plan(refs, blocks, alone)
        taken["lanes only"] += bool(blocks) and not alone
        taken["alone only"] += bool(alone) and not blocks
        taken["both"] += bool(blocks) and bool(alone)
        taken["several blocks"] += len(blocks) > 1
    # Guard the coverage itself: each named route must really have been taken.
    assert all(taken[route] >= 50 for route in routes), taken


def test_lane_kernel_matches_one_sentence_kernel_at_real_sizes(monkeypatch):
    # The shipped limits, crossed for real: several 4096-token blocks, sentences
    # longer than _LANE_MAX_SENTENCE, and a candidate line long enough for
    # checkpoints. rouge_score needs minutes for this, so the oracle is the
    # one-sentence kernel, which the tests above hold to rouge_score.
    rng = random.Random(8)

    def sentence(length):
        return [f"w{int(rng.paretovariate(1.0))}" for _ in range(length)]

    refs = [sentence(rng.randint(5, 40)) for _ in range(400)]
    refs.insert(7, sentence(rouge_scorer._LANE_MAX_SENTENCE + 1))
    refs.insert(200, sentence(700))
    refs.append([])
    cands = [[t for t in r if rng.random() < 0.8] for r in refs[::9]]
    cands.append(sentence(9000))
    cands.append(sentence(30))

    blocks, alone = rouge_scorer._lane_plan(refs)
    _check_lane_plan(refs, blocks, alone)
    assert len(blocks) >= 2 and len(alone) >= 2
    full_block_bytes = max(sum(map(len, block)) for block in blocks) // 8
    assert 9000 * full_block_bytes > _pure._COLUMN_BYTES  # the long line uses checkpoints

    got = rouge_scorer._summary_level_lcs(refs, cands)
    monkeypatch.setattr(rouge_scorer, "_LANE_MIN_SENTENCES", 10**9)  # every sentence alone
    assert rouge_scorer._lane_plan(refs)[0] == []
    assert got == rouge_scorer._summary_level_lcs(refs, cands)
    assert got.fmeasure > 0


@given(small_tokens, st.integers(min_value=1, max_value=5))
@settings(max_examples=1000, deadline=None)
def test_create_ngrams_matches_reference(tokens, n):
    got = rouge_scorer._create_ngrams(tokens, n)
    exp = rs._create_ngrams(tokens, n)
    assert isinstance(got, collections.Counter)
    assert got == exp


@given(small_tokens, small_tokens, st.integers(min_value=1, max_value=4))
@settings(max_examples=1000, deadline=None)
def test_score_ngrams_matches_reference(a, b, n):
    ta, tb = rs._create_ngrams(a, n), rs._create_ngrams(b, n)
    assert rouge_scorer._score_ngrams(ta, tb) == rs._score_ngrams(ta, tb)


# --------------------------------------------------------------------------- #
# tokenization
# --------------------------------------------------------------------------- #
# Characters that are easy to get wrong: case-folding into ASCII (Kelvin sign,
# dotted capital I), multi-char lowercases, newlines/tabs, digits, punctuation.
tricky_chars = st.sampled_from(
    list("abcXYZ09 \n\t.,!?-'\"_") + ["K", "İ", "ß", "Σ", "é", "　"]
)
tricky_text = st.text(alphabet=tricky_chars, max_size=60)
word_text = st.lists(
    st.sampled_from(
        ["running", "Runs", "ran", "easily", "fairly", "the", "a", "cats", "Generously",
         "sky", "skies", "dying", "news", "x1y2", "1234", "Caresses", "ponies", "..", "\n"]
    ),
    max_size=25,
).map(" ".join)


@pytest.fixture(scope="module")
def porter():
    from nltk.stem import porter as p

    return p.PorterStemmer()


@given(tricky_text)
@settings(max_examples=2000, deadline=None)
def test_tokenize_matches_reference(text):
    assert tokenize.tokenize(text, None) == rs_tokenize.tokenize(text, None)
    raw = text.encode("utf-8")
    assert tokenize.tokenize(raw, None) == rs_tokenize.tokenize(raw, None)


@given(st.one_of(tricky_text, word_text))
@settings(max_examples=500, deadline=None)
def test_tokenize_with_stemmer_matches_reference(porter, text):
    exp = rs_tokenize.tokenize(text, porter)
    assert tokenize.tokenize(text, porter) == exp
    assert tokenizers.DefaultTokenizer(True).tokenize(text) == exp


def test_default_tokenizer_stem_cache_eviction(monkeypatch, porter):
    monkeypatch.setattr(tokenizers, "_STEM_CACHE_MAX", 3)
    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    ref = rs_tokenizers.DefaultTokenizer(use_stemmer=True)
    rng = random.Random(0)
    words = ["running", "generously", "ponies", "caresses", "easily", "fairly", "cats", "the"]
    for _ in range(200):
        text = " ".join(rng.choice(words) for _ in range(rng.randint(0, 8)))
        assert tok.tokenize(text) == ref.tokenize(text)
        assert len(tok._stem_memo[1]) <= 3


def test_one_text_with_more_new_words_than_the_memo_holds(monkeypatch, porter):
    monkeypatch.setattr(tokenizers, "_STEM_CACHE_MAX", 3)
    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    tok.tokenize("running")
    text = "running generously ponies caresses easily fairly cats"
    assert tok.tokenize(text) == rs_tokenize.tokenize(text, porter)
    assert len(tok._stem_memo[1]) <= 3
    assert tok.tokenize(text) == rs_tokenize.tokenize(text, porter)
    assert set(tok._stem_memo[1]) == {"running"}  # that text alone did not fit
    # Memo overflow (1 + 3 > 3) and a token too long for the memo, in one call.
    text = "ponies " + "z" * tokenizers._STEM_CACHE_MAX_LEN + "ing generously caresses ponies"
    assert tok.tokenize(text) == rs_tokenize.tokenize(text, porter)
    assert set(tok._stem_memo[1]) == {"ponies", "generously", "caresses"}


def test_long_tokens_are_not_memoized(porter):
    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    limit = tokenizers._STEM_CACHE_MAX_LEN
    words = ["running", "x" * (limit - 3) + "ing", "y" * (limit - 2) + "ing", "aaaa" * 20]
    text = " ".join(words + words[::-1])
    for _ in range(2):
        assert tok.tokenize(text) == rs_tokenize.tokenize(text, porter)
        assert set(tok._stem_memo[1]) == {w for w in words if len(w) <= limit}


def test_subclass_without_super_init(porter):
    class MyTokenizer(tokenizers.DefaultTokenizer):
        def __init__(self):  # does not call super().__init__()
            self._stemmer = porter

    text = "The runners were running generously"
    assert MyTokenizer().tokenize(text) == rs_tokenize.tokenize(text, porter)


def test_replaced_stemmer_does_not_reuse_old_stems(porter):
    class Truncate:
        def stem(self, token):
            return token[:3]

    text = "generously organization running maximum"
    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    assert tok.tokenize(text) == rs_tokenize.tokenize(text, porter)
    tok._stemmer = Truncate()
    assert tok.tokenize(text) == ["gen", "org", "run", "max"]


def test_stemming_tokenizer_pickles_without_cache():
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeLsum"], use_stemmer=True)
    scorer.score("The runners were running", "a runner runs")
    assert scorer._tokenizer._stem_memo[1]
    clone = pickle.loads(pickle.dumps(scorer))
    assert "_stem_memo" not in vars(clone._tokenizer)
    assert clone.score("The runners were running", "a runner runs") == scorer.score(
        "The runners were running", "a runner runs"
    )


def test_unpickle_pickle_without_memo_attribute(porter, monkeypatch):
    # rapidrouge <= 0.2.0 pickles a DefaultTokenizer as its plain __dict__,
    # with no memo attribute. Make such a pickle without __getstate__.
    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    monkeypatch.delattr(tokenizers.DefaultTokenizer, "__getstate__")
    data = pickle.dumps(tok)
    monkeypatch.undo()
    clone = pickle.loads(data)
    assert "_stem_memo" not in vars(clone)
    assert clone.tokenize("Hello runners") == rs_tokenize.tokenize("Hello runners", porter)


# --------------------------------------------------------------------------- #
# end-to-end scorer parity
# --------------------------------------------------------------------------- #
VOCAB = ["the", "cat", "sat", "on", "mat", "dog", "ran", "running", "quickly", "and",
         "fox", "jumps", "over", "lazy", "a", "of", "to", "in", "is", "was", "1999"]


def _doc(rng, max_sents=6):
    lines = []
    for _ in range(rng.randint(0, max_sents)):
        words = [rng.choice(VOCAB) for _ in range(rng.randint(0, 15))]
        line = " ".join(words)
        if rng.random() < 0.5:
            line = line.capitalize() + rng.choice([".", "!", "?", ","])
        lines.append(line)
    sep = rng.choice(["\n", "\n", "\n\n", " "])
    return sep.join(lines)


ALL_TYPES = ["rouge1", "rouge2", "rouge3", "rouge9", "rougeL", "rougeLsum"]


@pytest.mark.parametrize("use_stemmer", [False, True])
@pytest.mark.parametrize(
    "types",
    [ALL_TYPES, ["rougeLsum"], ["rougeL"], ["rouge1", "rougeLsum"], ["rougeLsum", "rougeL"]],
)
def test_scorer_matches_reference(use_stemmer, types):
    ours = rouge_scorer.RougeScorer(types, use_stemmer=use_stemmer)
    theirs = rs.RougeScorer(types, use_stemmer=use_stemmer)
    rng = random.Random(f"{use_stemmer}-{types}")
    for _ in range(400):
        target, prediction = _doc(rng), _doc(rng)
        assert ours.score(target, prediction) == theirs.score(target, prediction)
    for target, prediction in [("", ""), ("", "a"), ("a", ""), ("\n\n", "a\n"), ("...", "a b"),
                               (b"The cat\nsat", b"the cat sat"), ("KK İt", "k it")]:
        assert ours.score(target, prediction) == theirs.score(target, prediction)


@given(tricky_text, tricky_text)
@settings(max_examples=500, deadline=None)
def test_scorer_matches_reference_on_tricky_text(target, prediction):
    ours = rouge_scorer.RougeScorer(ALL_TYPES)
    theirs = rs.RougeScorer(ALL_TYPES)
    assert ours.score(target, prediction) == theirs.score(target, prediction)


def test_score_multi_matches_reference():
    types = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    ours = rouge_scorer.RougeScorer(types, use_stemmer=True)
    theirs = rs.RougeScorer(types, use_stemmer=True)
    rng = random.Random(11)
    for _ in range(100):
        targets = [_doc(rng) for _ in range(rng.randint(1, 4))]
        prediction = _doc(rng)
        assert ours.score_multi(targets, prediction) == theirs.score_multi(targets, prediction)


def test_invalid_rouge_type_raises():
    with pytest.raises(ValueError):
        rouge_scorer.RougeScorer(["rougeX"]).score("a", "b")
    with pytest.raises(ValueError):
        rouge_scorer.RougeScorer(["rouge0"]).score("a", "b")


def test_long_single_line_rougelsum_matches_rougel():
    # No newlines: rougeLsum must equal rougeL (and the reference) without the
    # O(n*m) table. 3k tokens keeps the reference oracle affordable.
    rng = random.Random(1)
    a = " ".join(rng.choice(VOCAB) for _ in range(3000))
    b = " ".join(rng.choice(VOCAB) for _ in range(2500))
    ours = rouge_scorer.RougeScorer(["rougeL", "rougeLsum"]).score(a, b)
    assert ours["rougeL"] == ours["rougeLsum"]
    assert ours["rougeLsum"] == rs.RougeScorer(["rougeLsum"]).score(a, b)["rougeLsum"]


def test_long_single_line_reference_multi_line_prediction():
    # One reference sentence longer than _pure._LONG_SEQ against a prediction
    # with several lines: the shape that made the walk quadratic.
    rng = random.Random(4)
    words = [rng.choice(VOCAB) for _ in range(_pure._LONG_SEQ + 500)]
    target = " ".join(words)
    lines = []
    for _ in range(5):
        start = rng.randrange(len(words) - 20)
        excerpt = words[start:start + 15]
        lines.append(" ".join(w if rng.random() < 0.8 else "zebra" for w in excerpt))
    for prediction in ("\n".join(lines), lines[0] + "\n" + "zebra"):
        for args in ((target, prediction), (prediction, target)):
            ours = rouge_scorer.RougeScorer(["rouge1", "rougeL", "rougeLsum"]).score(*args)
            assert ours == rs.RougeScorer(["rouge1", "rougeL", "rougeLsum"]).score(*args)


def test_bootstrap_aggregator_matches_reference():
    np = pytest.importorskip("numpy")
    ours, theirs = scoring.BootstrapAggregator(), rs_scoring.BootstrapAggregator()
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"])
    rng = random.Random(2)
    for _ in range(50):
        s = scorer.score(_doc(rng), _doc(rng))
        ours.add_scores(s)
        theirs.add_scores(s)
    np.random.seed(123)
    a = ours.aggregate()
    np.random.seed(123)
    b = theirs.aggregate()
    assert {k: tuple(map(tuple, v)) for k, v in a.items()} == {
        k: tuple(map(tuple, v)) for k, v in b.items()
    }


# --------------------------------------------------------------------------- #
# threads (free-threaded builds run these without the GIL)
# --------------------------------------------------------------------------- #
FREE_THREADED = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
THREADS = 8


def _run_in_threads(work, n=THREADS):
    """Run ``work(k)`` for each k in ``range(n)``, in n threads that start together."""
    barrier = threading.Barrier(n)
    results, errors = [None] * n, []

    def run(k):
        try:
            barrier.wait()
            results[k] = work(k)
        except BaseException as exc:  # collect it here, fail the test below
            errors.append(exc)

    old_interval = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)  # with the GIL: switch threads as often as possible
    try:
        threads = [threading.Thread(target=run, args=(k,)) for k in range(n)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    finally:
        sys.setswitchinterval(old_interval)
    assert not errors, errors
    return results


@pytest.mark.skipif(not FREE_THREADED, reason="needs a free-threaded (no-GIL) build")
def test_free_threaded_build_runs_without_gil():
    # An extension module that does not support free threading turns the GIL
    # back on when it is imported. Then the thread tests below stop testing
    # free threading, so fail here instead.
    assert not sys._is_gil_enabled()


def _thread_docs(seed, count):
    # Shared words (threads read the same memo entries) plus words that are
    # new to the memo (threads add entries at the same time).
    rng = random.Random(seed)
    docs = []
    for i in range(count):
        new_words = " ".join(f"word{seed}a{i}b{j}ing" for j in range(rng.randint(0, 4)))
        docs.append(_doc(rng) + "\n" + new_words)
    return docs


@pytest.mark.parametrize("use_stemmer", [False, True])
def test_threads_share_one_scorer(use_stemmer):
    types = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
    work = [list(zip(_thread_docs(2 * k, 100), _thread_docs(2 * k + 1, 100)))
            for k in range(THREADS)]
    theirs = rs.RougeScorer(types, use_stemmer=use_stemmer)
    expected = [[theirs.score(t, p) for t, p in pairs] for pairs in work]

    ours = rouge_scorer.RougeScorer(types, use_stemmer=use_stemmer)
    assert _run_in_threads(lambda k: [ours.score(t, p) for t, p in work[k]]) == expected


def test_threads_share_one_stem_memo_past_its_limit(monkeypatch, porter):
    # A small memo makes the threads fill it, overflow it and replace it at the
    # same time. Some tokens are too long for the memo.
    limit = 40
    monkeypatch.setattr(tokenizers, "_STEM_CACHE_MAX", limit)
    stems = ["run", "jump", "walk", "talk", "sing", "play", "read", "cook"]
    pool = [s + mid + end for s in stems for mid in ("", "er", "li")
            for end in ("ing", "ed", "s", "ies", "ness")]
    pool.append("z" * (tokenizers._STEM_CACHE_MAX_LEN + 1) + "ing")
    rng = random.Random(11)
    texts = [[" ".join(rng.choices(pool, k=rng.randint(1, 30))) for _ in range(200)]
             for _ in range(THREADS)]
    expected = [[rs_tokenize.tokenize(text, porter) for text in batch] for batch in texts]

    tok = tokenizers.DefaultTokenizer(use_stemmer=True)
    sizes = []

    def work(k):
        out = []
        for text in texts[k]:
            out.append(tok.tokenize(text))
            sizes.append(len(tok._stem_memo[1]))
        return out

    assert _run_in_threads(work) == expected
    # Threads can all pass the size check before any of them adds its stems,
    # so n threads can fill one memo to at most n times the limit.
    assert max(sizes) <= THREADS * limit
