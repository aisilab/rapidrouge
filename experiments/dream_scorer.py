"""All dreams wired into one scorer, to measure what they are worth end to end.

``DreamScorer`` subclasses the shipped ``RougeScorer`` and only takes its own
path when that is provably equivalent (default tokenizer, ``str`` inputs,
``str`` rouge type names, no ``split_summaries``); everything else falls back
to the parent.

1. Tokenize ONCE. A newline can never be inside a token, so the tokens of the
   whole text are the concatenation of the tokens of its lines. One
   ``bytes.translate`` pass keeps "\n" and turns other separators into spaces.
   (Today rougeLsum re-tokenizes both texts.)
2. Regex-free tokenizer and C-level stem memo (see 02_tokenize.py).
3. rougeLsum == rougeL when each side has at most one non-empty line: reuse it.
4. Lane-packed rougeLsum (see lanes.py).
5. rouge1 counts tokens directly instead of 1-tuples.

Measured vs the shipped scorer, all four rouge types (05_end_to_end.py;
identical to rouge_score on 42k random document pairs): 1.4x at 64 tokens,
2.2x at 256, 4.8x at 1024, 8.5x at 4096; 2.1x on 64-token text without newlines.
"""
from __future__ import annotations

import collections
import importlib
from itertools import chain

import lanes

from rapidrouge import scoring, tokenize, tokenizers
from rapidrouge.rouge_scorer import RougeScorer, _create_ngrams, _score_lcs, _score_ngrams

_tok = importlib.import_module("02_tokenize")

# Lowercase + separators -> space, but keep "\n" so lines survive the pass.
_TABLE_NL = bytes(10 if b == 10 else c for b, c in enumerate(_tok._TABLE))
_ZERO = scoring.Score(precision=0, recall=0, fmeasure=0)


def _score_unigrams(target_tokens, prediction_tokens):
    target = collections.Counter(target_tokens)
    prediction = collections.Counter(prediction_tokens)
    fewer, more = (target, prediction) if len(target) <= len(prediction) else (prediction, target)
    lookup = more.get
    hits = 0
    for token, count in fewer.items():
        other = lookup(token)
        if other:
            hits += count if count < other else other
    precision = hits / max(len(prediction_tokens), 1)
    recall = hits / max(len(target_tokens), 1)
    return scoring.Score(precision, recall, scoring.fmeasure(precision, recall))


class DreamScorer(RougeScorer):
    def __init__(self, rouge_types, use_stemmer=False, split_summaries=False, tokenizer=None):
        super().__init__(rouge_types, use_stemmer, split_summaries, tokenizer)
        self._fast = type(self._tokenizer) is tokenizers.DefaultTokenizer and not split_summaries
        stemmer = getattr(self._tokenizer, "_stemmer", None)
        self._memo = _tok.StemMemo(stemmer.stem) if stemmer else None
        for rouge_type in rouge_types:
            # The fast path only knows plain-str names. Anything else (bytes
            # names, invalid names) is the parent's to score or to reject.
            if not isinstance(rouge_type, str) or (
                    rouge_type not in ("rougeL", "rougeLsum")
                    and not tokenize.re.match(r"rouge[1-9]$", rouge_type)):
                self._fast = False

    def _lines(self, text):
        """Token lists of the non-empty lines of ``text``."""
        if text.isascii():
            raw = text.encode()
        elif "\u212a" in text or "\u0130" in text:  # Kelvin sign, dotted capital I
            return [t for t in map(self._tokenizer.tokenize, text.split("\n")) if t]
        else:
            raw = text.encode("ascii", "replace")
        lines = [t for t in map(str.split, raw.translate(_TABLE_NL).decode("ascii").split("\n"))
                 if t]
        memo = self._memo
        if memo is not None:
            lines = [t for t in (_tok.stem_map(line, memo) for line in lines) if t]
        return lines

    def score(self, target, prediction):
        if not self._fast or type(target) is not str or type(prediction) is not str:
            return super().score(target, prediction)
        target_lines = self._lines(target)
        prediction_lines = self._lines(prediction)
        if len(target_lines) == 1:
            target_tokens = target_lines[0]
        else:
            target_tokens = list(chain.from_iterable(target_lines))
        if len(prediction_lines) == 1:
            prediction_tokens = prediction_lines[0]
        else:
            prediction_tokens = list(chain.from_iterable(prediction_lines))

        result = {}
        lcs_score = None
        for rouge_type in self.rouge_types:
            if rouge_type == "rougeL":
                if lcs_score is None:
                    lcs_score = _score_lcs(target_tokens, prediction_tokens)
                scores = lcs_score
            elif rouge_type == "rougeLsum":
                if len(target_lines) <= 1 and len(prediction_lines) <= 1:
                    if lcs_score is None:
                        lcs_score = _score_lcs(target_tokens, prediction_tokens)
                    scores = lcs_score
                else:
                    scores = lanes.summary_level_lcs(target_lines, prediction_lines)
            elif rouge_type == "rouge1":
                scores = _score_unigrams(target_tokens, prediction_tokens)
            else:
                n = int(rouge_type[5:])
                scores = _score_ngrams(_create_ngrams(target_tokens, n),
                                       _create_ngrams(prediction_tokens, n))
            result[rouge_type] = scores
        return result
