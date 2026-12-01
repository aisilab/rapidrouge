"""Baseline: split end-to-end score() time into tokenization and kernel time."""
from __future__ import annotations

from _common import best_of, pairs_for

from rapidrouge import rouge_scorer
from rapidrouge.rouge_scorer import _create_ngrams, _score_lcs, _score_ngrams, _summary_level_lcs

for n in (64, 256, 1024, 4096):
    pairs = pairs_for(n)
    k = len(pairs)
    tok = rouge_scorer.RougeScorer(["rouge1"])._tokenizer.tokenize
    toks = [(tok(t), tok(p)) for t, p in pairs]
    sents = [([tok(s) for s in t.split("\n") if s], [tok(s) for s in p.split("\n") if s])
             for t, p in pairs]
    us = lambda s: s / k * 1e6  # noqa: E731
    t_tok = us(best_of(lambda: [(tok(t), tok(p)) for t, p in pairs]))
    t_tok_s = us(best_of(lambda: [([tok(s) for s in t.split("\n") if s],
                                   [tok(s) for s in p.split("\n") if s]) for t, p in pairs]))
    t_r1 = us(best_of(lambda: [_score_ngrams(_create_ngrams(a, 1), _create_ngrams(b, 1))
                               for a, b in toks]))
    t_r2 = us(best_of(lambda: [_score_ngrams(_create_ngrams(a, 2), _create_ngrams(b, 2))
                               for a, b in toks]))
    t_l = us(best_of(lambda: [_score_lcs(a, b) for a, b in toks]))
    t_ls = us(best_of(lambda: [_summary_level_lcs(a, b) for a, b in sents]))
    full = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL", "rougeLsum"])
    t_all = us(best_of(lambda: [full.score(t, p) for t, p in pairs]))
    n_sent = sum(len(a) for a, _ in sents) / k
    print(f"n={n:5} ({n_sent:5.1f} ref sents)  all4={t_all:9.1f}us | tokenize={t_tok:8.1f} "
          f"tokenize-by-line={t_tok_s:8.1f} | r1={t_r1:7.1f} r2={t_r2:7.1f} "
          f"L={t_l:8.1f} Lsum={t_ls:10.1f}")
